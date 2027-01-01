// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// Clean-room Apache-2.0 Biweave FITQ2 Packer & Multi-BPW Sweep CLI.
//
// Supports `--arch qwen4_vit | qwen3_aut | ast`, real activation Hessians,
// Cut-1 end-to-end sensitivity probing, 1D CA iso-budget bank relaxation,
// sequential Layer 0 -> L-1 SC student-activation drift healing, multi-BPW
// holdout sweep tables (Markdown / CSV), JSON sensitivity bank dump, and
// canonical GGUF v3 streaming output.

#include "kps/keel/biweave_fitq2_pack.hpp"

#include <cstdlib>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

namespace bf = kps::keel::biweave_fitq2;
namespace df = kps::keel::dory2_fitq2;

namespace {

void print_usage(const char* prog) {
  std::cerr
      << "Usage: " << prog << " --arch <qwen4_vit|qwen3_aut|ast> --model <path> [options]\n"
      << "\nOptions:\n"
      << "  --arch <name>             Encoder architecture: qwen4_vit | qwen3_aut | ast\n"
      << "  --model <path>            Safetensors file or model directory\n"
      << "  --calib-dir <dir>         Optional calibration PNG/PPM (ViT) or WAV (AuT/AST) dir\n"
      << "  --calib-clips <N>         Number of calibration clips (default: auto)\n"
      << "  --holdout-clips <N>       Number of unseen holdout clips (default: auto)\n"
      << "  --calib-max-pixels <N>    Max pixels per calibration image for qwen4_vit (default: 65536)\n"
      << "  --sweep                   Run multi-BPW sweep (default: q8_0,t5p5,4.25,3.50,3.03)\n"
      << "  --targets <csv>           Comma-separated targets (e.g. q8_0,t5p5,4.25,3.50,3.03)\n"
      << "  --out <path.gguf>         Write single GGUF v3 (for last/only target)\n"
      << "  --out-dir <dir>           Write one GGUF v3 per target into directory\n"
      << "  --dump-bank <path.json>   Export Cut-1 sensitivity bank & sweep table as JSON\n"
      << "  --beam <N>                FITQ2 Viterbi beam width (default: 64)\n"
      << "  --damps <csv>             LDLQ Cholesky damping candidates (default: 1e-3,1e-2,5e-2)\n"
      << "  --sc-damp <f>             SC drift healing relative ridge damping (default: 0.02)\n"
      << "  --no-sc-heal              Disable sequential SC student-activation drift healing\n"
      << "  --no-ca-relax             Disable 1D CA iso-budget valley relaxation\n"
      << "  --min-tier <tier>         Global min FITQ2 tier: t2|t2p5|t3|t3p5|t5p5|q8_0 (default: t2)\n"
      << "  --conv-out-floor <tier>   qwen3_aut conv_out floor: t5p5 | q8_0 (default: t5p5)\n"
      << "  --include-native-proj     qwen3_aut: include native proj1/proj2 (default: false, 393-tensor trunk)\n"
      << "  --threads <N>             Worker threads (default: hardware_concurrency)\n"
      << "  --csv                     Also print raw CSV comparison table\n"
      << "  --no-verify               Skip post-write GGUF round-trip verification\n"
      << "  -h, --help                Show this help\n";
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
  bf::BiweavePackOptions opts;
  bool arch_set = false;
  bool model_set = false;
  bool targets_set = false;
  bool sweep_flag = false;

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
    } else if (arg == "--arch") {
      const char* v = need_val("--arch");
      auto a = bf::biweave_arch_from_name(v);
      if (!a) {
        std::cerr << "error: unknown --arch '" << v << "' (expected qwen4_vit|qwen3_aut|ast)\n";
        return 2;
      }
      opts.arch = *a;
      arch_set = true;
    } else if (arg == "--model") {
      opts.model_path = need_val("--model");
      model_set = true;
    } else if (arg == "--calib-dir") {
      opts.calib_dir = need_val("--calib-dir");
    } else if (arg == "--calib-clips") {
      opts.calib_clips = std::stoi(need_val("--calib-clips"));
    } else if (arg == "--holdout-clips") {
      opts.holdout_clips = std::stoi(need_val("--holdout-clips"));
    } else if (arg == "--calib-max-pixels") {
      opts.calib_max_pixels = std::stoll(need_val("--calib-max-pixels"));
    } else if (arg == "--sweep") {
      sweep_flag = true;
    } else if (arg == "--targets") {
      opts.targets = split_csv(need_val("--targets"));
      targets_set = true;
    } else if (arg == "--out") {
      opts.out_gguf = need_val("--out");
    } else if (arg == "--out-dir") {
      opts.out_dir = need_val("--out-dir");
    } else if (arg == "--dump-bank") {
      opts.dump_bank_json = need_val("--dump-bank");
    } else if (arg == "--beam") {
      opts.beam_width = static_cast<std::uint32_t>(std::stoul(need_val("--beam")));
    } else if (arg == "--damps") {
      opts.damp_candidates.clear();
      for (const auto& ds : split_csv(need_val("--damps"))) {
        opts.damp_candidates.push_back(std::stod(ds));
      }
    } else if (arg == "--sc-damp") {
      opts.sc_damp = std::stod(need_val("--sc-damp"));
    } else if (arg == "--no-sc-heal") {
      opts.enable_sc_heal = false;
    } else if (arg == "--no-ca-relax") {
      opts.enable_ca_relax = false;
    } else if (arg == "--min-tier") {
      const char* v = need_val("--min-tier");
      auto fmt = df::dory2_format_from_name(v);
      if (!fmt) {
        std::cerr << "error: unknown --min-tier '" << v << "' (expected t2|t2p5|t3|t3p5|t5p5|q8_0)\n";
        return 2;
      }
      opts.min_tier = *fmt;
    } else if (arg == "--include-native-proj") {
      opts.include_native_proj = true;
    } else if (arg == "--conv-out-floor") {
      const std::string v = need_val("--conv-out-floor");
      if (v == "q8_0" || v == "Q8_0") {
        opts.conv_out_floor = df::Dory2MatFormat::Q8_0;
      } else if (v == "t5p5" || v == "T5P5") {
        opts.conv_out_floor = df::Dory2MatFormat::Fitq2T5p5;
      } else {
        std::cerr << "error: --conv-out-floor must be t5p5 or q8_0 (never T2..T3p5)\n";
        return 2;
      }
    } else if (arg == "--threads") {
      opts.num_threads = std::stoi(need_val("--threads"));
    } else if (arg == "--csv") {
      opts.emit_csv = true;
    } else if (arg == "--no-verify") {
      opts.verify_gguf = false;
    } else {
      std::cerr << "error: unknown argument: " << arg << "\n";
      print_usage(argv[0]);
      return 2;
    }
  }

  if (!arch_set || !model_set) {
    std::cerr << "error: --arch and --model are required\n";
    print_usage(argv[0]);
    return 2;
  }
  if (!targets_set && !sweep_flag && !opts.out_gguf.empty()) {
    opts.targets = {"3.50"};
  }

  bf::SweepReport report;
  std::string err;
  if (!bf::run_biweave_fitq2_sweep_and_pack(opts, report, err)) {
    std::cerr << "error: " << err << "\n";
    return 1;
  }

  std::cout << "Biweave FITQ2 Sweep — arch=" << bf::biweave_arch_name(report.arch)
            << " layers=" << report.num_layers
            << " hidden=" << report.hidden_size
            << " ffn=" << report.intermediate_size;
  if (report.intermediate_size_padded != report.intermediate_size) {
    std::cout << " (padded=" << report.intermediate_size_padded << ")";
  }
  std::cout << " matrices=" << report.bank.size() << "\n\n";
  std::cout << bf::detail::format_sweep_table_markdown(report);
  if (opts.emit_csv) {
    std::cout << "\n" << bf::detail::format_sweep_table_csv(report);
  }
  if (!opts.dump_bank_json.empty()) {
    std::cout << "\nWrote sensitivity bank JSON: " << opts.dump_bank_json.string() << "\n";
  }
  for (const auto& r : report.rows) {
    if (!r.written_gguf.empty()) {
      std::cout << "Wrote verified GGUF (" << r.target << "): " << r.written_gguf.string() << "\n";
    }
  }
  return 0;
}
