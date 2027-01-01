// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// Clean-room Apache-2.0 Qwen3-TTS-12Hz-1.7B GGUF v3 Packer & Causal AR KLD Evaluator CLI.
//
// Composes `kps/keel/biweave_tts_fitq2_pack.hpp` and `kps/keel/dory2_fitq2_codec.hpp`
// with zero PyTorch / Python dependencies and Apple Accelerate BLAS on macOS.

#include "kps/keel/biweave_tts_fitq2_pack.hpp"

#include <cstdlib>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

namespace bt = kps::keel::biweave_tts_pack;

namespace {

void print_usage(const char* prog) {
  std::cerr
      << "Usage: " << prog << " --model <Qwen3-TTS-12Hz-1.7B-dir|model.safetensors> [options]\n"
      << "\nOptions:\n"
      << "  --model <path>       Model directory (with config.json + model.safetensors) or safetensors file\n"
      << "  --targets <csv>      Comma-separated targets (default: q8_0,t5p5; supports bf16,q8_0,t1p5..t5p5)\n"
      << "  --out-dir <dir>      Write verified qwen3_tts_1b7_<target>.gguf per target into directory\n"
      << "  --out <path.gguf>    Write verified GGUF v3 to explicit path (single target)\n"
      << "  --beam <N>           FITQ2 tail-biting Viterbi beam width (default: 64)\n"
      << "  --threads <N>        Worker threads (default: hardware_concurrency)\n"
      << "  --eval-seqs <N>      Number of deterministic causal AR eval sequences (default: 4)\n"
      << "  --eval-len <N>       Token length per causal AR eval sequence (default: 16)\n"
      << "  --no-verify          Skip post-write GGUF round-trip verification\n"
      << "  --csv                Also print raw CSV metrics table\n"
      << "  -h, --help           Show this help\n";
}

std::vector<std::string> split_csv(const std::string& s) {
  std::vector<std::string> out;
  std::stringstream ss(s);
  std::string item;
  while (std::getline(ss, item, ',')) {
    while (!item.empty() && (item.front() == ' ' || item.front() == '\t')) item.erase(item.begin());
    while (!item.empty() && (item.back() == ' ' || item.back() == '\t')) item.pop_back();
    if (!item.empty()) out.push_back(std::move(item));
  }
  return out;
}

}  // namespace

int main(int argc, char** argv) {
  bt::Qwen3TtsPackOptions opts{};
  bool model_set = false;

  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    auto need_val = [&](const char* flag) -> const char* {
      if (i + 1 >= argc) {
        std::cerr << "error: missing value for " << flag << "\n";
        std::exit(2);
      }
      return argv[++i];
    };

    if (arg == "-h" || arg == "--help") {
      print_usage(argv[0]);
      return 0;
    } else if (arg == "--model") {
      opts.model_path = need_val("--model");
      model_set = true;
    } else if (arg == "--targets") {
      opts.targets = split_csv(need_val("--targets"));
    } else if (arg == "--out-dir") {
      opts.out_dir = need_val("--out-dir");
    } else if (arg == "--out") {
      opts.out_gguf = need_val("--out");
    } else if (arg == "--beam") {
      opts.beam_width = static_cast<uint32_t>(std::stoul(need_val("--beam")));
    } else if (arg == "--threads") {
      opts.num_threads = std::stoi(need_val("--threads"));
    } else if (arg == "--eval-seqs") {
      opts.eval_seqs = std::stoi(need_val("--eval-seqs"));
    } else if (arg == "--eval-len") {
      opts.eval_len = std::stoi(need_val("--eval-len"));
    } else if (arg == "--no-verify") {
      opts.verify_gguf = false;
    } else if (arg == "--csv") {
      opts.emit_csv = true;
    } else {
      std::cerr << "error: unknown argument: " << arg << "\n";
      print_usage(argv[0]);
      return 2;
    }
  }

  if (!model_set) {
    std::cerr << "error: --model is required\n";
    print_usage(argv[0]);
    return 2;
  }

  bt::Qwen3TtsPackReport report{};
  std::string err;
  if (!bt::run_qwen3_tts_fitq2_pack(opts, report, err)) {
    std::cerr << "error: " << err << "\n";
    return 1;
  }

  std::cout << "Biweave Qwen3-TTS-12Hz Packer & Causal AR Evaluator"
            << " — talker_layers=" << report.cfg.talker_num_hidden_layers
            << " H=" << report.cfg.talker_hidden_size
            << " F=" << report.cfg.talker_intermediate_size
            << " cp_layers=" << report.cfg.cp_num_hidden_layers
            << " tensors=" << report.total_tensors
            << " params=" << report.total_params << "\n\n";
  std::cout << bt::format_qwen3_tts_report_markdown(report);
  if (opts.emit_csv) {
    std::cout << "\n" << bt::format_qwen3_tts_report_csv(report);
  }
  for (const auto& r : report.rows) {
    if (!r.written_gguf.empty()) {
      std::cout << "Wrote verified GGUF (" << r.target << "): " << r.written_gguf.string() << "\n";
    }
  }
  return 0;
}
