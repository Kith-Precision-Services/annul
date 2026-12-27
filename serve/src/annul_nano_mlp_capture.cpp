// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// Offline MLP calibration capture. Drives a bundle through /v1/decide request
// bodies or raw text and records paired pre-FFN / post-GeGLU activations for
// every decoder layer. No request text, tokens, or logits are stored.

#include "kps/keel/gemma4_engine.hpp"
#include "kps/keel/gemma4_loader.hpp"
#include "kps/keel/tokenizer.hpp"
#include "kps/serve/http_edge.hpp"
#include "kps/serve/nano_mm_server.hpp"

#include <charconv>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace {

constexpr size_t kWindowWords = 480;
constexpr size_t kWindowsPerCall = 8;
constexpr uint32_t kMinRows = 256;

bool parse_u32(std::string_view s, uint32_t& out) {
  uint32_t value = 0;
  const auto result = std::from_chars(s.data(), s.data() + s.size(), value);
  if (result.ec != std::errc{} || result.ptr != s.data() + s.size()) return false;
  out = value;
  return true;
}

bool read_file(const std::filesystem::path& path, std::string& out) {
  std::ifstream in(path, std::ios::binary);
  if (!in) return false;
  out.assign(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
  return true;
}

std::string layer_name(int32_t layer) {
  const std::string num = std::to_string(layer);
  return "layer_" + (num.size() < 2 ? std::string("0") + num : num);
}

std::optional<uint32_t> manifest_rows(const std::filesystem::path& manifest) {
  std::string text;
  if (!read_file(manifest, text)) return std::nullopt;
  const std::string key = "\"rows\": ";
  const size_t at = text.find(key);
  if (at == std::string::npos) return std::nullopt;
  uint32_t rows = 0;
  const auto result = std::from_chars(text.data() + at + key.size(), text.data() + text.size(), rows);
  if (result.ec != std::errc{}) return std::nullopt;
  return rows;
}

int report_layers(const std::filesystem::path& out_dir, int32_t num_layers) {
  bool ok = true;
  for (int32_t i = 0; i < num_layers; ++i) {
    const auto rows = manifest_rows(out_dir / layer_name(i) / "manifest.json");
    if (!rows || *rows < kMinRows) {
      std::cerr << "layer " << layer_name(i) << ": " << (rows ? std::to_string(*rows) : std::string("missing"))
                << " rows (need >= " << kMinRows << ")\n";
      ok = false;
    } else {
      std::cout << "layer " << layer_name(i) << ": " << *rows << " rows\n";
    }
  }
  return ok ? 0 : 1;
}

void print_usage(const char* argv0) {
  std::cerr << "Usage: " << argv0
            << " --bundle DIR --out DIR --rows N [--rows-per-stretch K] (--requests FILE.jsonl | --text FILE)\n"
            << "  --bundle           Gemma-4 bundle (safetensors dir or GGUF)\n"
            << "  --out              Fresh output directory; layer_{i:02}/{gate_up.f32,down.f32,manifest.json}\n"
            << "  --rows             Rows to keep per decoder layer, 1..16384\n"
            << "  --rows-per-stretch Rows kept from one stretch, evenly spaced (default 64)\n"
            << "  --requests         JSONL of /v1/decide bodies, answered one after another\n"
            << "  --text             Raw text, cut into windows of 480 words and scored\n";
}


int run_text(const kps::keel::gemma4::Gemma4ModelArchive& archive, const std::filesystem::path& out_dir,
             uint32_t rows, uint32_t rows_per_stretch, const std::filesystem::path& text_file) {
  std::string text;
  if (!read_file(text_file, text)) {
    std::cerr << "cannot read text file: " << text_file << '\n';
    return 1;
  }
  const auto ids64 = kps::keel::encode_text(archive.tokenizer(), text);
  if (ids64.empty()) {
    std::cerr << "text did not yield native tokens\n";
    return 1;
  }
  kps::keel::gemma4::Gemma4EngineOptions opts;
  opts.backend = kps::keel::gemma4::Gemma4BackendKind::Vulkan;
  opts.max_slots = 8;
  opts.max_full_ctx = 4096;
  opts.prefill_chunk_size = 512;
  opts.packed_pass_words = 4096;
  opts.mlp_capture = {out_dir, -1, rows, rows_per_stretch};
  kps::keel::gemma4::Gemma4Engine engine;
  std::string err;
  if (!engine.init(archive, opts, err)) {
    std::cerr << "engine init failed: " << err << '\n';
    return 1;
  }
  std::vector<std::pair<size_t, size_t>> windows;  // begin, length
  for (size_t begin = 0; begin < ids64.size(); begin += kWindowWords) {
    const size_t len = std::min(kWindowWords, ids64.size() - begin);
    if (len >= 2) windows.push_back({begin, len});
  }
  for (size_t w = 0; w < windows.size(); w += kWindowsPerCall) {
    const size_t batch = std::min(kWindowsPerCall, windows.size() - w);
    std::vector<kps::keel::gemma4::Gemma4ForwardResult> outs(batch);
    std::vector<kps::keel::gemma4::Gemma4ChoiceSpan> spans(batch);
    std::vector<kps::keel::gemma4::Gemma4RowRequest> reqs(batch);
    for (size_t i = 0; i < batch; ++i) {
      const auto [begin, len] = windows[w + i];
      // One option span starting at word 1: the upper layers run the whole window, not only its last word.
      spans[i] = {1u, static_cast<uint32_t>(len)};
      reqs[i].token_ids = reinterpret_cast<const uint32_t*>(ids64.data() + begin);
      reqs[i].n_tokens = len;
      reqs[i].choice_spans = &spans[i];
      reqs[i].n_choice_spans = 1;
      reqs[i].compute_logits = false;
      reqs[i].compute_choice = true;
      reqs[i].out = &outs[i];
    }
    if (!engine.eval_rows(reqs, err)) {
      std::cerr << "window scoring failed: " << err << '\n';
      return 1;
    }
  }
  engine.shutdown();  // Closes the capture and publishes the manifests.
  return report_layers(out_dir, archive.arch().num_hidden_layers);
}

}  // namespace

int main(int argc, char** argv) {
  std::filesystem::path bundle, out_dir, requests_file, text_file;
  uint32_t rows = 0, rows_per_stretch = 64;
  for (int i = 1; i < argc; ++i) {
    const std::string_view arg(argv[i]);
    auto need_value = [&]() -> std::optional<std::string_view> {
      if (i + 1 >= argc) return std::nullopt;
      return argv[++i];
    };
    if (arg == "--bundle") {
      if (const auto v = need_value()) bundle = std::string(*v);
    } else if (arg == "--out") {
      if (const auto v = need_value()) out_dir = std::string(*v);
    } else if (arg == "--rows") {
      if (const auto v = need_value()) parse_u32(*v, rows);
    } else if (arg == "--rows-per-stretch") {
      if (const auto v = need_value()) parse_u32(*v, rows_per_stretch);
    } else if (arg == "--requests") {
      if (const auto v = need_value()) requests_file = std::string(*v);
    } else if (arg == "--text") {
      if (const auto v = need_value()) text_file = std::string(*v);
    } else if (arg == "--help" || arg == "-h") {
      print_usage(argv[0]);
      return 0;
    } else {
      std::cerr << "unknown argument: " << arg << '\n';
      print_usage(argv[0]);
      return 2;
    }
  }
  if (bundle.empty() || out_dir.empty() || rows == 0 || rows > kps::keel::gemma4::Gemma4MlpCapture::kMaxRows ||
      rows_per_stretch == 0 || (requests_file.empty() == text_file.empty())) {
    print_usage(argv[0]);
    return 2;
  }
  kps::keel::gemma4::Gemma4ModelArchive archive;
  std::string err;
  if (!archive.open(bundle.string(), err) || !archive.has_tokenizer()) {
    std::cerr << "cannot open the bundle or its tokenizer: " << err << '\n';
    return 1;
  }
  if (!requests_file.empty()) {
    // Answer the requests through the server, then report its layers.
    const int32_t num_layers = archive.arch().num_hidden_layers;
    kps::serve::nano_mm::NanoMmServerConfig cfg;
    cfg.model_path = bundle.string();
    cfg.device = kps::serve::nano_mm::RequestedDevice::Vulkan;
    cfg.max_slots = 8;
    cfg.mlp_capture = {out_dir, -1, rows, rows_per_stretch};
    std::string content;
    if (!read_file(requests_file, content)) {
      std::cerr << "cannot read requests file: " << requests_file << '\n';
      return 1;
    }
    bool failed = false;
    {
      kps::serve::nano_mm::NanoMmServer server(cfg);
      if (!server.init(err)) {
        std::cerr << "server init failed: " << err << '\n';
        return 1;
      }
      size_t line_no = 0;
      size_t pos = 0;
      while (pos <= content.size()) {
        const size_t end = content.find('\n', pos);
        const std::string_view line(content.data() + pos, (end == std::string::npos ? content.size() : end) - pos);
        pos = end == std::string::npos ? content.size() + 1 : end + 1;
        ++line_no;
        if (line.empty()) continue;
        kps::serve::HttpRequest req;
        req.method = "POST";
        req.target = "/v1/decide";
        req.body = std::string(line);
        req.ok = true;
        const auto result = server.handle_decide_request(std::move(req));
        if (result.is_error || result.http_status >= 400) {
          std::cerr << "request " << line_no << " refused with status " << result.http_status << '\n';
          failed = true;
        }
      }
    }  // Server destruction closes the capture and publishes the manifests.
    if (failed) return 1;
    return report_layers(out_dir, num_layers);
  }
  return run_text(archive, out_dir, rows, rows_per_stretch, text_file);
}
