// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// Clean-room Apache-2.0 Standalone Shared Biweave Full GPU Service (`annul_biweave_serve`).
// Runs frozen Qwen4 ViT Q8_0 vision trunk, Qwen3-ASR 12.5 Hz AuT Q8_0 audio trunk,
// Apache-2.0 CED-Tiny 527-class audio event tagger, Pass-2/3 VisualGeometry + AcousticProsody
// determinists, and optional loopback Track-3 Qwen3-TTS sidecar proxy on GPU across all four
// Catalyst backends (AQL, CUDA, Metal, Level-Zero) with zero silent CPU fallback.

#include "kps/keel/annul_commit.hpp"
#include "kps/keel/biweave_gpu_engine.hpp"
#include "kps/keel/biweave_media_ingest.hpp"
#include "kps/keel/biweave_tts_sidecar.hpp"
#include "kps/keel/biweave_voice_gpu_engine.hpp"
#include "kps/keel/gemma4_media_ingest.hpp"
#include "kps/keel/muse_vision_engine.hpp"
#include "kps/keel/native_json_wire.hpp"
#include "kps/keel/pixtral_vision_config.hpp"
#include "kps/serve/biweave_house_cli.hpp"
#include "kps/serve/dory2_voice_http.hpp"
#include "kps/serve/http_edge.hpp"
#include "kps/serve/tetractys_media_determinists.hpp"

#if defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL
#include "kps/keel/catalyst_aql_runtime.hpp"
#endif

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

namespace {

std::atomic<bool> g_stop{false};
kps::serve::HttpEdge* g_edge_ptr{nullptr};

void handle_signal(int) {
  g_stop.store(true, std::memory_order_release);
  if (g_edge_ptr != nullptr) g_edge_ptr->stop();
}

struct BiweaveServeOptions {
  std::string host{"0.0.0.0"};
  uint16_t port{8195};
  std::string alias{"biweave-full"};
  std::string vision_trunk_path;
  std::string audio_trunk_path;
  std::string ast_model_dir;
  bool disable_ast_auto_discover{false};
  std::string tts_url;
  std::string voice_talker_path;
  std::string voice_codec_path;
  std::string voice_vocab_dir;
  std::string voice_shelf_dir;
  std::string voice_module_path;
  kps::keel::biweave_tts::BiweaveTtsBackend tts_backend{
      kps::keel::biweave_tts::BiweaveTtsBackend::Qwen3Tts12Hz};
  int32_t tts_timeout_ms{30000};
  int32_t vision_max_tokens{1024};
  std::string device{"auto"};
  int32_t device_ordinal{0};
  std::string module_path;
  std::string ze_pci_bdf;
  bool allow_cpu{false};
  bool enable_graphs{true};
  bool voice_enable_graphs{true};
  int32_t slots{4};
  bool self_test{false};
};

void print_usage() {
  std::cerr
      << "Usage: annul_biweave_serve [options]\n"
      << "  --host <ip>                    Bind address (default: 0.0.0.0)\n"
      << "  --port <port>                  Bind port (default: 8195)\n"
      << "  --alias <name>                 Model alias in /v1/models and /health (default: biweave-full)\n"
      << "  --biweave-vision-trunk <path>  Qwen4 ViT Q8_0 GGUF/safetensors trunk\n"
      << "  --biweave-audio-trunk <path>   Qwen3-ASR 12.5 Hz AuT Q8_0 GGUF/safetensors trunk\n"
      << "  --ast-model <dir>              Apache-2.0 CED-Tiny audio event tagger dir (auto-discovered if sibling)\n"
      << "  --no-ast-model                 Disable CED-Tiny auto-discovery\n"
      << "  --biweave-tts-url <url>        Loopback Track-3 TTS sidecar URL (fallback when native GPU voice unset)\n"
      << "  --biweave-voice-talker <path>  Native GPU Qwen3-TTS 1.7B Q8_0 GGUF\n"
      << "  --biweave-voice-codec <path>   Native GPU Qwen3-TTS 12Hz F32 Codec GGUF\n"
      << "  --biweave-voice-vocab <dir>    Directory holding Qwen2 vocab.json and merges.txt\n"
      << "  --voice-shelf <dir>            Directory holding shelf.rs *.voice safetensors files\n"
      << "  --voice-cubin / --voice-hsaco <path>  Dedicated Biweave Voice GPU kernel module\n"
      << "  --biweave-tts-backend <name>   qwen3_tts_12hz | voxcpm2 (default: qwen3_tts_12hz)\n"
      << "  --biweave-tts-timeout-ms <N>   TTS HTTP timeout in ms (default: 30000)\n"
      << "  --vision-max-tokens <N>        Max merged vision tokens per image (64..4096, default: 1024)\n"
      << "  --device <backend>             auto | aql | cuda | metal | ze | cpu (default: auto)\n"
      << "  --device-ordinal <N>           GPU ordinal for CUDA (default: 0)\n"
      << "  --hsaco / --cubin / --zebin / --metal-dir <path>  GPU kernel module / shader directory\n"
      << "  --ze-pci-bdf <bdf>             Intel Xe2 PCI BDF\n"
      << "  --allow-cpu                    Allow CPU fallback (default: fail closed if GPU unavailable)\n"
      << "  --no-graphs                    Disable GPU execution graph capture/replay\n"
      << "  --slots <N>                    Concurrent gateway-visible service slots (1..64, default: 4)\n"
      << "  --self-test                    Print commit + compiled backends and exit 0\n";
}

bool parse_args(int argc, char** argv, BiweaveServeOptions& opts, std::string& err) {
  auto need_val = [&](int& i, std::string_view flag) -> std::string_view {
    if (i + 1 >= argc) {
      err = "missing value for " + std::string(flag);
      return {};
    }
    return std::string_view(argv[++i]);
  };
  for (int i = 1; i < argc; ++i) {
    const std::string_view arg(argv[i]);
    if (arg == "--help" || arg == "-h") {
      print_usage();
      std::exit(0);
    } else if (arg == "--self-test") {
      opts.self_test = true;
    } else if (arg == "--host") {
      opts.host = std::string(need_val(i, arg));
    } else if (arg == "--port") {
      const auto v = need_val(i, arg);
      if (!err.empty()) return false;
      const long p = std::strtol(std::string(v).c_str(), nullptr, 10);
      if (p < 1 || p > 65535) { err = "invalid --port"; return false; }
      opts.port = static_cast<uint16_t>(p);
    } else if (arg == "--alias") {
      opts.alias = std::string(need_val(i, arg));
    } else if (arg == "--biweave-vision-trunk" || arg == "--vision-trunk") {
      opts.vision_trunk_path = std::string(need_val(i, arg));
    } else if (arg == "--biweave-audio-trunk" || arg == "--audio-trunk") {
      opts.audio_trunk_path = std::string(need_val(i, arg));
    } else if (arg == "--ast-model") {
      opts.ast_model_dir = std::string(need_val(i, arg));
      opts.disable_ast_auto_discover = false;
    } else if (arg == "--no-ast-model") {
      opts.ast_model_dir.clear();
      opts.disable_ast_auto_discover = true;
    } else if (arg == "--biweave-tts-url") {
      opts.tts_url = std::string(need_val(i, arg));
    } else if (arg == "--biweave-voice-talker" || arg == "--voice-talker") {
      opts.voice_talker_path = std::string(need_val(i, arg));
    } else if (arg == "--biweave-voice-codec" || arg == "--voice-codec") {
      opts.voice_codec_path = std::string(need_val(i, arg));
    } else if (arg == "--biweave-voice-vocab" || arg == "--voice-vocab") {
      opts.voice_vocab_dir = std::string(need_val(i, arg));
    } else if (arg == "--voice-shelf" || arg == "--biweave-voice-shelf") {
      opts.voice_shelf_dir = std::string(need_val(i, arg));
    } else if (arg == "--voice-cubin" || arg == "--voice-hsaco" || arg == "--voice-module") {
      opts.voice_module_path = std::string(need_val(i, arg));
    } else if (arg == "--biweave-tts-backend") {
      const auto v = need_val(i, arg);
      if (!err.empty()) return false;
      if (!kps::keel::biweave_tts::parse_biweave_tts_backend(v, opts.tts_backend)) {
        err = "invalid --biweave-tts-backend";
        return false;
      }
    } else if (arg == "--biweave-tts-timeout-ms") {
      const auto v = need_val(i, arg);
      if (!err.empty()) return false;
      opts.tts_timeout_ms = std::clamp<int32_t>(std::atoi(std::string(v).c_str()), 500, 600000);
    } else if (arg == "--vision-max-tokens") {
      const auto v = need_val(i, arg);
      if (!err.empty()) return false;
      opts.vision_max_tokens = std::clamp<int32_t>(std::atoi(std::string(v).c_str()), 64, 4096);
    } else if (arg == "--device") {
      opts.device = std::string(need_val(i, arg));
    } else if (arg == "--device-ordinal") {
      const auto v = need_val(i, arg);
      if (!err.empty()) return false;
      opts.device_ordinal = std::max<int32_t>(0, std::atoi(std::string(v).c_str()));
    } else if (arg == "--hsaco" || arg == "--cubin" || arg == "--zebin" ||
               arg == "--metal-dir" || arg == "--module") {
      opts.module_path = std::string(need_val(i, arg));
    } else if (arg == "--ze-pci-bdf") {
      opts.ze_pci_bdf = std::string(need_val(i, arg));
    } else if (arg == "--allow-cpu") {
      opts.allow_cpu = true;
    } else if (arg == "--no-graphs") {
      opts.enable_graphs = false;
    } else if (arg == "--no-voice-graphs") {
      opts.voice_enable_graphs = false;
    } else if (arg == "--slots") {
      const auto v = need_val(i, arg);
      if (!err.empty()) return false;
      opts.slots = std::clamp<int32_t>(std::atoi(std::string(v).c_str()), 1, 64);
    } else {
      err = "unknown option: " + std::string(arg);
      return false;
    }
    if (!err.empty()) return false;
  }
  if (opts.ast_model_dir.empty() && !opts.disable_ast_auto_discover &&
      !opts.audio_trunk_path.empty()) {
    opts.ast_model_dir = kps::serve::discover_sibling_ced_tiny(opts.audio_trunk_path);
  }
  return true;
}

std::string json_esc(std::string_view s) {
  return kps::serve::biweave_http_detail::json_escape(s);
}

std::string_view trim_ws(std::string_view s) noexcept {
  return kps::serve::biweave_http_detail::trim_ws(s);
}

double vec_l2_rms(std::span<const float> v) noexcept {
  if (v.empty()) return 0.0;
  double acc = 0.0;
  for (float x : v) acc += static_cast<double>(x) * static_cast<double>(x);
  return std::sqrt(acc / static_cast<double>(v.size()));
}

}  // namespace

int main(int argc, char** argv) {
  BiweaveServeOptions opts{};
  std::string err;
  if (!parse_args(argc, argv, opts, err)) {
    std::cerr << "[annul_biweave_serve] " << err << "\n";
    return 1;
  }

  if (opts.self_test) {
    std::cout << "annul_biweave_serve commit=" << kps::keel::annul_commit()
              << " default_gpu_backend="
              << kps::keel::biweave_gpu::biweave_gpu_backend_name(
                     kps::keel::biweave_gpu::default_compiled_biweave_gpu_backend())
              << "\n";
    return 0;
  }

  if (opts.vision_trunk_path.empty() && opts.audio_trunk_path.empty() &&
      opts.ast_model_dir.empty() && opts.tts_url.empty() && opts.voice_talker_path.empty()) {
    std::cerr << "[annul_biweave_serve] at least one of --biweave-vision-trunk, "
                 "--biweave-audio-trunk, --ast-model, --biweave-voice-talker, or --biweave-tts-url is required\n";
    return 1;
  }

  kps::keel::biweave_gpu::BiweaveGpuOptions gpu_opts{};
  if (!kps::keel::biweave_gpu::parse_biweave_gpu_backend(opts.device, gpu_opts.backend)) {
    std::cerr << "[annul_biweave_serve] invalid --device: " << opts.device << "\n";
    return 1;
  }
  gpu_opts.device_ordinal = opts.device_ordinal;
  gpu_opts.module_path = opts.module_path;
  gpu_opts.ze_pci_bdf = opts.ze_pci_bdf;
  gpu_opts.enable_graphs = opts.enable_graphs;
  gpu_opts.require_gpu = !opts.allow_cpu && (gpu_opts.backend != kps::keel::biweave_gpu::BiweaveGpuBackend::Cpu);

#if defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL
  std::unique_ptr<kps::keel::catalyst::KfdRuntime> shared_kfd;
  const bool want_aql =
      gpu_opts.backend == kps::keel::biweave_gpu::BiweaveGpuBackend::Aql ||
      (gpu_opts.backend == kps::keel::biweave_gpu::BiweaveGpuBackend::Auto &&
       kps::keel::biweave_gpu::default_compiled_biweave_gpu_backend() ==
           kps::keel::biweave_gpu::BiweaveGpuBackend::Aql);
  if (want_aql) {
    kps::keel::catalyst::KfdRuntimeConfig rcfg{};
    rcfg.prefer_noncoherent_apu = true;
    shared_kfd = std::make_unique<kps::keel::catalyst::KfdRuntime>(rcfg);
    if (!shared_kfd->init(err)) {
      std::cerr << "[annul_biweave_serve] shared KfdRuntime init failed: " << err << "\n";
      return 1;
    }
    gpu_opts.external_aql_runtime = shared_kfd.get();
  }
#endif

  kps::keel::biweave_gpu::BiweaveGpuVisionExtractor vis_eng{};
  kps::keel::biweave_gpu::BiweaveGpuAudioExtractor aud_eng{};
  kps::keel::biweave_gpu::BiweaveGpuAstTagger ast_eng{};
  kps::keel::biweave_tts::BiweaveTtsSidecarClient tts_client{};
#if defined(ANNUL_HAS_CATALYST_CUDA) || defined(ANNUL_HAS_CATALYST_AQL) || defined(ANNUL_HAS_CATALYST_ZE)
  kps::keel::biweave_voice::BiweaveVoiceGpuEngine voice_eng{};
#endif
  std::mutex gpu_mu;

  if (!opts.vision_trunk_path.empty()) {
    const auto vcfg = kps::keel::biweave_vision::BiweaveQwen4VisionConfig{};
    if (!vis_eng.load(opts.vision_trunk_path, vcfg, gpu_opts, err)) {
      std::cerr << "[annul_biweave_serve] vision trunk load failed: " << err << "\n";
      return 1;
    }
    std::cerr << "[annul_biweave_serve] vision loaded: backend="
              << vis_eng.active_backend_name() << " device=" << vis_eng.device_name()
              << " graphs=" << (gpu_opts.enable_graphs ? "on" : "off") << "\n";
  }

  if (!opts.audio_trunk_path.empty()) {
    const auto acfg = kps::keel::biweave_audio::BiweaveQwen3AudioConfig{};
    if (!aud_eng.load(opts.audio_trunk_path, acfg, gpu_opts, err)) {
      std::cerr << "[annul_biweave_serve] audio trunk load failed: " << err << "\n";
      return 1;
    }
    std::cerr << "[annul_biweave_serve] audio loaded: backend="
              << aud_eng.active_backend_name() << " device=" << aud_eng.device_name()
              << " graphs=" << (gpu_opts.enable_graphs ? "on" : "off") << "\n";
  }

  if (!opts.ast_model_dir.empty()) {
    if (!ast_eng.load(opts.ast_model_dir, err, gpu_opts)) {
      std::cerr << "[annul_biweave_serve] audio event tagger load failed: " << err << "\n";
      return 1;
    }
    std::cerr << "[annul_biweave_serve] audio event tagger loaded: model="
              << ast_eng.model_name() << " gpu=" << (ast_eng.gpu_active() ? "true" : "false")
              << "\n";
  }

  if (!opts.tts_url.empty()) {
    if (!tts_client.configure(
            opts.tts_url, opts.tts_backend, static_cast<uint32_t>(opts.tts_timeout_ms), err)) {
      std::cerr << "[annul_biweave_serve] TTS sidecar config failed: " << err << "\n";
      return 1;
    }
    std::cerr << "[annul_biweave_serve] TTS sidecar configured: url=" << opts.tts_url
              << " backend=" << kps::keel::biweave_tts::biweave_tts_backend_name(opts.tts_backend)
              << "\n";
  }

#if defined(ANNUL_HAS_CATALYST_CUDA) || defined(ANNUL_HAS_CATALYST_AQL) || defined(ANNUL_HAS_CATALYST_ZE)
  if (!opts.voice_talker_path.empty()) {
    kps::keel::biweave_voice::BiweaveVoiceOptions vopts{};
    vopts.talker_gguf_path = opts.voice_talker_path;
    vopts.codec_gguf_path = opts.voice_codec_path;
    vopts.vocab_dir = opts.voice_vocab_dir;
    vopts.voice_shelf_dir = opts.voice_shelf_dir;
    vopts.voice_module_path = opts.voice_module_path;
    vopts.gpu = gpu_opts;
    vopts.gpu.enable_graphs = opts.voice_enable_graphs;
    if (!voice_eng.load(vopts, err)) {
      std::cerr << "[annul_biweave_serve] native GPU voice load failed: " << err << "\n";
      return 1;
    }
    std::cerr << "[annul_biweave_serve] native GPU voice loaded: backend="
              << voice_eng.active_backend_name() << " device=" << voice_eng.device_name()
              << " voices=" << voice_eng.shelf().size()
              << " graphs=" << (voice_eng.graphs_enabled() ? "on" : "off") << "\n";
  }
#endif

  std::atomic<uint64_t> vision_reqs{0};
  std::atomic<uint64_t> audio_reqs{0};
  std::atomic<uint64_t> voice_reqs{0};
  std::array<std::atomic<bool>, 64> slot_busy{};
  for (auto& b : slot_busy) b.store(false, std::memory_order_relaxed);
  const int32_t num_slots = std::clamp<int32_t>(opts.slots, 1, 64);

  struct SlotGuard {
    std::array<std::atomic<bool>, 64>* slots_arr{nullptr};
    int32_t id{-1};
    SlotGuard(std::array<std::atomic<bool>, 64>& arr, int32_t cap) : slots_arr(&arr) {
      for (int32_t i = 0; i < cap; ++i) {
        bool expected = false;
        if (arr[static_cast<size_t>(i)].compare_exchange_strong(
                expected, true, std::memory_order_acq_rel)) {
          id = i;
          return;
        }
      }
    }
    ~SlotGuard() {
      if (slots_arr != nullptr && id >= 0) {
        (*slots_arr)[static_cast<size_t>(id)].store(false, std::memory_order_release);
      }
    }
    SlotGuard(const SlotGuard&) = delete;
    SlotGuard& operator=(const SlotGuard&) = delete;
  };

  auto count_busy_slots = [&]() -> int32_t {
    int32_t busy = 0;
    for (int32_t i = 0; i < num_slots; ++i) {
      if (slot_busy[static_cast<size_t>(i)].load(std::memory_order_acquire)) ++busy;
    }
    return busy;
  };

  auto slots_json = [&]() -> std::string {
    std::ostringstream oss;
    oss << "[";
    for (int32_t i = 0; i < num_slots; ++i) {
      if (i > 0) oss << ",";
      const bool busy = slot_busy[static_cast<size_t>(i)].load(std::memory_order_acquire);
      oss << "{\"id\":" << i
          << ",\"is_processing\":" << (busy ? "true" : "false")
          << ",\"in_use\":" << (busy ? "true" : "false")
          << ",\"state\":\"" << (busy ? "processing" : "idle") << "\"}";
    }
    oss << "]";
    return oss.str();
  };

  auto health_json = [&]() -> std::string {
    const int32_t busy = count_busy_slots();
    std::ostringstream oss;
    oss << "{\"status\":\"ok\",\"service\":\"annul_biweave_serve\""
        << ",\"model\":\"" << json_esc(opts.alias) << "\""
        << ",\"commit\":\"" << kps::keel::annul_commit() << "\""
        << ",\"total_slots\":" << num_slots
        << ",\"slots_total\":" << num_slots
        << ",\"slots_processing\":" << busy
        << ",\"slots_idle\":" << (num_slots - busy)
        << ",\"biweave_vision_ready\":" << (vis_eng.loaded() ? "true" : "false")
        << ",\"biweave_vision_backend\":\"" << (vis_eng.loaded() ? vis_eng.active_backend_name() : "none") << "\""
        << ",\"biweave_vision_gpu_active\":" << (vis_eng.gpu_active() ? "true" : "false")
        << ",\"biweave_vision_graph_captures\":" << vis_eng.graph_captures()
        << ",\"biweave_vision_graph_hits\":" << vis_eng.graph_hits()
        << ",\"biweave_audio_ready\":" << (aud_eng.loaded() ? "true" : "false")
        << ",\"biweave_audio_backend\":\"" << (aud_eng.loaded() ? aud_eng.active_backend_name() : "none") << "\""
        << ",\"biweave_audio_gpu_active\":" << (aud_eng.gpu_active() ? "true" : "false")
        << ",\"biweave_audio_graph_captures\":" << aud_eng.graph_captures()
        << ",\"biweave_audio_graph_hits\":" << aud_eng.graph_hits()
        << ",\"ast_audio_tagger_ready\":" << (ast_eng.loaded() ? "true" : "false")
        << ",\"ast_gpu_active\":" << (ast_eng.gpu_active() ? "true" : "false")
        << ",\"audio_event_model\":\"" << json_esc(ast_eng.loaded() ? ast_eng.model_name() : std::string{}) << "\""
        << ",\"biweave_tts_ready\":"
#if defined(ANNUL_HAS_CATALYST_CUDA) || defined(ANNUL_HAS_CATALYST_AQL) || defined(ANNUL_HAS_CATALYST_ZE)
        << ((voice_eng.loaded() || tts_client.is_configured()) ? "true" : "false")
        << ",\"biweave_voice_native_gpu\":" << (voice_eng.gpu_active() ? "true" : "false")
        << ",\"biweave_voice_backend\":\"" << (voice_eng.loaded() ? voice_eng.active_backend_name() : "none") << "\""
        << ",\"biweave_voice_graphs\":" << (voice_eng.graphs_enabled() ? "true" : "false")
        << ",\"biweave_voice_voices\":" << voice_eng.shelf().size()
        << ",\"voice_requests\":" << voice_reqs.load(std::memory_order_relaxed)
#else
        << (tts_client.is_configured() ? "true" : "false")
        << ",\"biweave_voice_native_gpu\":false"
#endif
        << ",\"biweave_tts_backend\":\""
        << kps::keel::biweave_tts::biweave_tts_backend_name(opts.tts_backend) << "\""
        << ",\"vision_requests\":" << vision_reqs.load(std::memory_order_relaxed)
        << ",\"audio_requests\":" << audio_reqs.load(std::memory_order_relaxed)
        << "}";
    return oss.str();
  };

  auto run_audio_chunks = [&](
      const std::vector<kps::keel::biweave_vision::BiweaveAudioChunkRecord>& chunks,
      std::vector<std::string>& grounded_blocks,
      std::ostringstream& metrics,
      bool& first_metric,
      bool return_embeddings,
      std::vector<float>& first_embed_vec,
      double& total_duration_s) {
    if (!aud_eng.loaded()) throw std::runtime_error("Biweave audio trunk is not loaded");
    if (chunks.empty()) throw std::runtime_error("input_audio produced zero chunks");
    const uint32_t total_ch = static_cast<uint32_t>(chunks.size());
    for (size_t ci = 0; ci < chunks.size(); ++ci) {
      const auto& ch = chunks[ci];
      const double sr = (ch.sample_rate > 0u) ? static_cast<double>(ch.sample_rate) : 16000.0;
      total_duration_s += static_cast<double>(ch.mono_f32.size()) / sr;
      const auto sha = kps::keel::gemma4::compute_pcm_f32_content_sha256(
          ch.mono_f32, kps::keel::gemma4::kAudioSampleRate);
      kps::keel::ast::AstTagResult ast_res;
      const kps::keel::ast::AstTagResult* ast_ptr = nullptr;
      std::vector<float> aud_1024;
      int32_t n_toks = 0;
      std::string derr;
      const auto t0 = std::chrono::steady_clock::now();
      {
        std::lock_guard<std::mutex> lk(gpu_mu);
        if (!aud_eng.encode_pcm_16khz(ch.mono_f32, aud_1024, n_toks, derr)) {
          throw std::runtime_error("Biweave GPU audio encode failed: " + derr);
        }
        if (ast_eng.loaded()) {
          std::string ast_err;
          if (ast_eng.tag_waveform(
                  ch.mono_f32, kps::keel::gemma4::kAudioSampleRate, ast_res, ast_err)) {
            ast_ptr = &ast_res;
          }
        }
      }
      const double ms = std::chrono::duration<double, std::milli>(
                            std::chrono::steady_clock::now() - t0)
                            .count();
      audio_reqs.fetch_add(1u, std::memory_order_relaxed);
      const auto afacts = kps::serve::tetractys::AcousticProsodyDeterminist::analyze(
          ch.mono_f32, static_cast<int32_t>(kps::keel::gemma4::kAudioSampleRate),
          n_toks, sha, ast_ptr);
      grounded_blocks.push_back(
          kps::serve::tetractys::AcousticProsodyDeterminist::format_grounded_audio_header(
              static_cast<uint32_t>(ci + 1u), total_ch, ch.start_ms, ch.end_ms, afacts));
      if (return_embeddings && first_embed_vec.empty()) first_embed_vec = std::move(aud_1024);
      if (!first_metric) metrics << ",";
      first_metric = false;
      metrics << std::fixed << std::setprecision(3)
              << "{\"kind\":\"audio\",\"backend\":\"" << aud_eng.active_backend_name()
              << "\",\"tokens\":" << n_toks << ",\"dim\":1024"
              << ",\"encode_ms\":" << ms
              << ",\"rms\":" << vec_l2_rms(return_embeddings ? std::span<const float>(first_embed_vec) : std::span<const float>(aud_1024))
              << ",\"ced_tagged\":" << (ast_ptr != nullptr ? "true" : "false")
              << ",\"graph_captures\":" << aud_eng.graph_captures()
              << ",\"graph_hits\":" << aud_eng.graph_hits() << "}";
    }
  };

  auto handle_chat_or_embed = [&](kps::serve::HttpRequest&& req, bool is_embed) -> kps::serve::ChatPathResult {
    namespace jw = kps::keel::native_json_wire;
    SlotGuard slot_guard(slot_busy, num_slots);
    kps::serve::ChatPathResult res{};
    try {
      const auto root = jw::object(trim_ws(req.body_view()));
      bool return_embeddings = is_embed;
      if (auto it = root.find("return_embeddings"); it != root.end() && trim_ws(it->second) == "true") {
        return_embeddings = true;
      }

      std::vector<std::string> grounded_blocks;
      std::ostringstream metrics;
      metrics << "[";
      bool first_metric = true;
      std::vector<float> first_embed_vec;

      auto process_image_url = [&](std::string_view url) {
        if (!vis_eng.loaded()) throw std::runtime_error("Biweave vision trunk is not loaded");
        std::vector<uint8_t> raw_bytes;
        std::string derr;
        if (!kps::keel::pixtral_vision::parse_pixtral_data_uri(url, raw_bytes, derr)) {
          throw std::runtime_error(derr);
        }
        kps::keel::gemma4::ImageBuffer img;
        if (!kps::keel::muse_vision::decode_image_bytes_muse(raw_bytes, img, derr)) {
          throw std::runtime_error("failed to decode image: " + derr);
        }
        const auto vcfg = kps::keel::biweave_vision::BiweaveQwen4VisionConfig{};
        const int64_t max_px = static_cast<int64_t>(std::max<int32_t>(1, opts.vision_max_tokens)) *
                               static_cast<int64_t>(vcfg.spatial_unit_px()) *
                               static_cast<int64_t>(vcfg.spatial_unit_px());
        const auto clip = kps::keel::biweave_vision::preprocess_biweave_image(img, vcfg, max_px);
        const std::array<uint8_t, 32> zero_sha{};
        const auto vfacts = kps::serve::tetractys::VisualGeometryDeterminist::analyze(
            img, clip, 1u, 1u, zero_sha, vcfg.patch_size,
            static_cast<uint32_t>(std::max<int32_t>(64, opts.vision_max_tokens)));
        grounded_blocks.push_back(
            kps::serve::tetractys::VisualGeometryDeterminist::format_grounded_header(vfacts));

        std::vector<float> merged_4608;
        int32_t n_toks = 0;
        const auto t0 = std::chrono::steady_clock::now();
        {
          std::lock_guard<std::mutex> lk(gpu_mu);
          if (!vis_eng.encode_image_rgb(img, merged_4608, n_toks, derr, max_px)) {
            throw std::runtime_error("Biweave GPU vision encode failed: " + derr);
          }
        }
        const double ms = std::chrono::duration<double, std::milli>(
                              std::chrono::steady_clock::now() - t0)
                              .count();
        vision_reqs.fetch_add(1u, std::memory_order_relaxed);
        if (return_embeddings && first_embed_vec.empty()) first_embed_vec = std::move(merged_4608);
        if (!first_metric) metrics << ",";
        first_metric = false;
        metrics << std::fixed << std::setprecision(3)
                << "{\"kind\":\"vision\",\"backend\":\"" << vis_eng.active_backend_name()
                << "\",\"tokens\":" << n_toks << ",\"dim\":4608"
                << ",\"encode_ms\":" << ms
                << ",\"rms\":" << vec_l2_rms(return_embeddings ? std::span<const float>(first_embed_vec) : std::span<const float>(merged_4608))
                << ",\"graph_captures\":" << vis_eng.graph_captures()
                << ",\"graph_hits\":" << vis_eng.graph_hits() << "}";
      };

      auto process_audio_b64 = [&](std::string_view b64_data) {
        if (!aud_eng.loaded()) throw std::runtime_error("Biweave audio trunk is not loaded");
        std::vector<uint8_t> wav_bytes;
        std::string derr;
        if (!kps::keel::gemma4::decode_base64(b64_data, wav_bytes, derr)) {
          throw std::runtime_error("failed to decode input_audio base64: " + derr);
        }
        kps::keel::gemma4::AudioBuffer wav{};
        int wav_status = 400;
        if (!kps::keel::gemma4::decode_wav(wav_bytes, wav, wav_status, derr)) {
          throw std::runtime_error("failed to decode input_audio WAV: " + derr);
        }
        const std::vector<float> pcm_16k =
            (wav.sample_rate == kps::keel::gemma4::kAudioSampleRate)
                ? std::move(wav.mono_f32)
                : kps::keel::gemma4::detail::resample_lanczos3(
                      wav.mono_f32, wav.sample_rate, kps::keel::gemma4::kAudioSampleRate);
        const auto chunks = kps::keel::biweave_vision::rechunk_biweave_audio_pcm_8s(
            pcm_16k, 0, 8.0);
        double dur_s = 0.0;
        run_audio_chunks(chunks, grounded_blocks, metrics, first_metric,
                         return_embeddings, first_embed_vec, dur_s);
      };

      if (auto mit = root.find("messages"); mit != root.end() && trim_ws(mit->second).starts_with('[')) {
        for (const auto mv : jw::array(trim_ws(mit->second))) {
          const auto mo = jw::object(trim_ws(mv));
          auto cit = mo.find("content");
          if (cit == mo.end() || !trim_ws(cit->second).starts_with('[')) continue;
          for (const auto pv : jw::array(trim_ws(cit->second))) {
            const auto po = jw::object(trim_ws(pv));
            const std::string ptype =
                (po.count("type") && trim_ws(po.at("type")) != "null")
                    ? jw::string(trim_ws(po.at("type")))
                    : "";
            if (ptype == "image_url" || ptype == "input_image" || ptype == "image") {
              std::string url;
              if (auto it = po.find("image_url"); it != po.end()) {
                const auto uv = trim_ws(it->second);
                url = uv.starts_with('"') ? jw::string(uv) : jw::string(trim_ws(jw::object(uv).at("url")));
              } else if (auto it = po.find("url"); it != po.end()) {
                url = jw::string(trim_ws(it->second));
              }
              process_image_url(url);
            } else if (ptype == "input_audio" || ptype == "audio") {
              std::string b64;
              if (auto it = po.find("input_audio"); it != po.end()) {
                const auto ao = jw::object(trim_ws(it->second));
                b64 = jw::string(trim_ws(ao.at("data")));
              } else if (auto it = po.find("data"); it != po.end()) {
                b64 = jw::string(trim_ws(it->second));
              }
              process_audio_b64(b64);
            }
          }
        }
      } else if (auto iit = root.find("image_url"); iit != root.end()) {
        process_image_url(jw::string(trim_ws(iit->second)));
      } else if (auto ait = root.find("input_audio"); ait != root.end()) {
        const auto av = trim_ws(ait->second);
        process_audio_b64(av.starts_with('{') ? jw::string(trim_ws(jw::object(av).at("data"))) : jw::string(av));
      }
      metrics << "]";

      std::string combined;
      for (size_t i = 0; i < grounded_blocks.size(); ++i) {
        if (i > 0) combined += "\n";
        combined += grounded_blocks[i];
      }

      std::ostringstream resp;
      if (is_embed) {
        resp << "{\"object\":\"list\",\"model\":\"" << json_esc(opts.alias)
             << "\",\"biweave_metrics\":" << metrics.str()
             << ",\"grounded_facts\":\"" << json_esc(combined) << "\""
             << ",\"data\":[{\"object\":\"embedding\",\"index\":0,\"dim\":"
             << first_embed_vec.size() << "}]}";
      } else {
        resp << "{\"id\":\"biweave-" << req.request_id
             << "\",\"object\":\"chat.completion\",\"model\":\"" << json_esc(opts.alias)
             << "\",\"biweave_metrics\":" << metrics.str()
             << ",\"choices\":[{\"index\":0,\"finish_reason\":\"stop\",\"message\":{"
             << "\"role\":\"assistant\",\"content\":\"" << json_esc(combined) << "\"}}]}";
      }
      res.http_status = 200;
      res.body = resp.str();
      return res;
    } catch (const std::exception& ex) {
      res.http_status = 400;
      res.is_error = true;
      res.body = "{\"error\":{\"message\":\"" + json_esc(ex.what()) + "\"}}";
      return res;
    }
  };

  auto handle_audio_transcriptions = [&](kps::serve::HttpRequest&& req) -> kps::serve::HttpRouteResponse {
    namespace jw = kps::keel::native_json_wire;
    SlotGuard slot_guard(slot_busy, num_slots);
    try {
      if (!aud_eng.loaded()) {
        return {503, "{\"error\":{\"message\":\"Biweave audio trunk is not loaded\"}}", "application/json"};
      }
      const std::string ct_low = kps::serve::biweave_http_detail::ascii_lower(req.content_type);
      std::vector<uint8_t> raw_bytes;
      std::string fmt = "auto";
      auto resp_fmt = kps::serve::dory2::TranscriptionResponseFormat::Json;

      if (ct_low.find("multipart/form-data") != std::string::npos) {
        std::string boundary;
        std::string merr;
        if (!kps::serve::dory2::extract_multipart_boundary(req.content_type, boundary, merr)) {
          return {400, "{\"error\":{\"message\":\"" + json_esc(merr) + "\"}}", "application/json"};
        }
        std::vector<kps::serve::dory2::MultipartFormPart> parts;
        if (!kps::serve::dory2::parse_multipart_form_data(req.body_view(), boundary, parts, merr)) {
          return {400, "{\"error\":{\"message\":\"" + json_esc(merr) + "\"}}", "application/json"};
        }
        bool found_file = false;
        for (const auto& p : parts) {
          if (p.name == "file") {
            raw_bytes.assign(
                reinterpret_cast<const uint8_t*>(p.data.data()),
                reinterpret_cast<const uint8_t*>(p.data.data()) + p.data.size());
            if (!p.filename.empty()) {
              const auto dot = p.filename.rfind('.');
              if (dot != std::string::npos && dot + 1u < p.filename.size()) {
                fmt = kps::serve::biweave_http_detail::ascii_lower(p.filename.substr(dot + 1u));
              }
            }
            if (fmt == "auto" && !p.content_type.empty()) {
              fmt = kps::serve::biweave_http_detail::ascii_lower(p.content_type);
            }
            found_file = true;
          } else if (p.name == "response_format") {
            if (!kps::serve::dory2::parse_transcription_response_format(p.data, resp_fmt)) {
              return {400, "{\"error\":{\"message\":\"unsupported response_format (expected json, text, verbose_json)\"}}", "application/json"};
            }
          }
        }
        if (!found_file || raw_bytes.empty()) {
          return {400, "{\"error\":{\"message\":\"multipart/form-data missing non-empty 'file' part\"}}", "application/json"};
        }
      } else {
        const auto root = jw::object(trim_ws(req.body_view()));
        std::string b64;
        if (auto it = root.find("input_audio"); it != root.end()) {
          const auto av = trim_ws(it->second);
          b64 = av.starts_with('{') ? jw::string(trim_ws(jw::object(av).at("data"))) : jw::string(av);
        } else if (auto it = root.find("audio"); it != root.end()) {
          const auto av = trim_ws(it->second);
          b64 = av.starts_with('{') ? jw::string(trim_ws(jw::object(av).at("data"))) : jw::string(av);
        } else if (auto it = root.find("data"); it != root.end()) {
          b64 = jw::string(trim_ws(it->second));
        } else if (auto it = root.find("file"); it != root.end()) {
          b64 = jw::string(trim_ws(it->second));
        }
        if (auto it = root.find("format"); it != root.end() && trim_ws(it->second) != "null") {
          fmt = kps::serve::biweave_http_detail::ascii_lower(jw::string(trim_ws(it->second)));
        }
        if (auto it = root.find("response_format"); it != root.end() && trim_ws(it->second) != "null") {
          if (!kps::serve::dory2::parse_transcription_response_format(jw::string(trim_ws(it->second)), resp_fmt)) {
            return {400, "{\"error\":{\"message\":\"unsupported response_format (expected json, text, verbose_json)\"}}", "application/json"};
          }
        }
        if (b64.empty()) {
          return {400, "{\"error\":{\"message\":\"POST /v1/audio/transcriptions requires multipart/form-data 'file' or JSON base64 'file'/'data'/'input_audio'\"}}", "application/json"};
        }
        std::string mime, derr;
        kps::keel::gemma4::IngestStatus ist{};
        if (!kps::keel::gemma4::decode_ingest_data_uri_or_base64(b64, mime, raw_bytes, ist, 50ull << 20)) {
          return {400, "{\"error\":{\"message\":\"invalid audio base64: " + json_esc(ist.message) + "\"}}", "application/json"};
        }
        if (fmt == "auto" && !mime.empty()) fmt = mime;
      }

      const auto policy = kps::keel::biweave_vision::BiweaveIngestPolicy::ForDory2();
      const auto tools = kps::keel::gemma4::IngestToolRegistry::discover();
      std::vector<kps::keel::biweave_vision::BiweaveAudioChunkRecord> chunks;
      kps::keel::gemma4::IngestStatus ist{};
      if (!kps::keel::biweave_vision::ingest_biweave_audio_bytes(
              raw_bytes, fmt, policy, tools, chunks, ist, kps::keel::gemma4::kAudioSampleRate)) {
        return {400, "{\"error\":{\"message\":\"failed to decode audio: " + json_esc(ist.message) + "\"}}", "application/json"};
      }

      std::vector<std::string> grounded_blocks;
      std::ostringstream metrics;
      metrics << "[";
      bool first_metric = true;
      std::vector<float> unused_emb;
      double duration_s = 0.0;
      run_audio_chunks(chunks, grounded_blocks, metrics, first_metric,
                       /*return_embeddings=*/false, unused_emb, duration_s);
      metrics << "]";

      std::string text;
      for (size_t i = 0; i < grounded_blocks.size(); ++i) {
        if (i > 0) text += "\n";
        text += grounded_blocks[i];
      }

      if (resp_fmt == kps::serve::dory2::TranscriptionResponseFormat::Text) {
        return {200, std::move(text), "text/plain; charset=utf-8"};
      }
      std::ostringstream resp;
      resp << std::fixed << std::setprecision(3)
           << "{\"text\":\"" << json_esc(text) << "\""
           << ",\"duration\":" << duration_s
           << ",\"model\":\"" << json_esc(opts.alias) << "\""
           << ",\"biweave_metrics\":" << metrics.str() << "}";
      return {200, resp.str(), "application/json"};
    } catch (const std::exception& ex) {
      return {400, "{\"error\":{\"message\":\"" + json_esc(ex.what()) + "\"}}", "application/json"};
    }
  };

  kps::serve::HttpEdgeConfig ecfg{};
  ecfg.host = opts.host;
  ecfg.port = opts.port;
  ecfg.workers = static_cast<std::uint64_t>(std::max<int32_t>(16, num_slots * 4));
  ecfg.max_body_bytes = 64ull << 20;
  kps::serve::HttpEdge edge(ecfg);
  g_edge_ptr = &edge;

  edge.set_health_handler(health_json);
  edge.set_props_handler(health_json);
  edge.set_slots_handler(slots_json);
  edge.set_models_handler([&]() {
    return "{\"object\":\"list\",\"data\":[{\"id\":\"" + json_esc(opts.alias) +
           "\",\"object\":\"model\",\"owned_by\":\"kps-biweave\"}]}";
  });
  edge.set_chat_request_handler([&](kps::serve::HttpRequest&& req) {
    return handle_chat_or_embed(std::move(req), /*is_embed=*/false);
  });
  edge.set_embeddings_request_handler([&](kps::serve::HttpRequest&& req) {
    return handle_chat_or_embed(std::move(req), /*is_embed=*/true);
  });
  edge.set_audio_voices_handler([&]() -> std::string {
    std::ostringstream oss;
    oss << "{\"voices\":[";
#if defined(ANNUL_HAS_CATALYST_CUDA) || defined(ANNUL_HAS_CATALYST_AQL) || defined(ANNUL_HAS_CATALYST_ZE)
    if (voice_eng.loaded()) {
      const auto ns = voice_eng.shelf().names();
      for (size_t i = 0u; i < ns.size(); ++i) {
        if (i > 0u) oss << ",";
        oss << "\"" << json_esc(ns[i]) << "\"";
      }
    }
#endif
    oss << "]}";
    return oss.str();
  });
  edge.set_audio_speech_handler([&](kps::serve::HttpRequest&& req) -> kps::serve::HttpRouteResponse {
    SlotGuard slot_guard(slot_busy, num_slots);
#if defined(ANNUL_HAS_CATALYST_CUDA) || defined(ANNUL_HAS_CATALYST_AQL) || defined(ANNUL_HAS_CATALYST_ZE)
    if (voice_eng.loaded()) {
      kps::keel::biweave_tts::BiweaveSpeechRequest sreq{};
      std::string perr;
      if (!kps::keel::biweave_tts::parse_and_validate_speech_request(
              req.body_view(), sreq, perr, 32768u, "anna")) {
        return {400, "{\"error\":{\"message\":\"" + json_esc(perr) + "\"}}", "application/json"};
      }
      kps::keel::biweave_voice::VoiceSynthesizeRequest vreq{};
      vreq.input = sreq.sanitized_input;
      vreq.voice = sreq.voice;
      try {
        const auto obj = kps::keel::native_json_wire::object(trim_ws(req.body_view()));
        if (auto it = obj.find("language"); it != obj.end() && trim_ws(it->second) != "null") {
          vreq.language = kps::keel::native_json_wire::string(trim_ws(it->second));
        }
        if (auto it = obj.find("seed"); it != obj.end() && trim_ws(it->second) != "null") {
          vreq.manner.seed = kps::keel::native_json_wire::unsigned_integer(trim_ws(it->second), "seed");
        }
        if (auto it = obj.find("without"); it != obj.end() && trim_ws(it->second) != "null") {
          for (const auto rv : kps::keel::native_json_wire::array(trim_ws(it->second))) {
            std::string rerr;
            if (!vreq.reading.disable_rule(kps::keel::native_json_wire::string(trim_ws(rv)), rerr)) {
              return {400, "{\"error\":{\"message\":\"" + json_esc(rerr) + "\"}}", "application/json"};
            }
          }
        }
      } catch (...) {
      }
      kps::keel::biweave_voice::VoiceSynthesizeResult vres{};
      std::string serr;
      bool ok = false;
      {
        std::lock_guard<std::mutex> lk(gpu_mu);
        ok = voice_eng.synthesize(vreq, vres, serr);
      }
      if (!ok) {
        const int code = (serr.find("no voice named") != std::string::npos ||
                          serr.find("nothing to say") != std::string::npos ||
                          serr.find("unknown language") != std::string::npos)
                             ? 400
                             : 500;
        return {code, "{\"error\":{\"message\":\"" + json_esc(serr) + "\"}}", "application/json"};
      }
      voice_reqs.fetch_add(1u, std::memory_order_relaxed);
      const auto pcm_bytes = kps::keel::biweave_tts::float_pcm_to_pcm16_le(vres.pcm_f32);
      if (sreq.response_format == "pcm") {
        std::string body(reinterpret_cast<const char*>(pcm_bytes.data()), pcm_bytes.size());
        return {200, std::move(body), "audio/pcm"};
      }
      std::vector<uint8_t> wav_bytes;
      std::string werr;
      if (!kps::keel::biweave_tts::wrap_pcm16_as_wav(
              pcm_bytes, kps::keel::biweave_voice::kVoiceSampleRate, 1u, wav_bytes, werr)) {
        return {500, "{\"error\":{\"message\":\"" + json_esc(werr) + "\"}}", "application/json"};
      }
      std::string body(reinterpret_cast<const char*>(wav_bytes.data()), wav_bytes.size());
      return {200, std::move(body), "audio/wav"};
    }
#endif
    return kps::serve::handle_biweave_audio_speech_request(
        tts_client.is_configured() ? &tts_client : nullptr, req.body_view());
  });
  edge.set_audio_transcriptions_handler(handle_audio_transcriptions);

  std::signal(SIGINT, handle_signal);
  std::signal(SIGTERM, handle_signal);
  if (!edge.start(&err)) {
    std::cerr << "[annul_biweave_serve] bind failed on " << opts.host << ":" << opts.port
              << ": " << err << "\n";
    return 1;
  }
  std::cerr << "[annul_biweave_serve] listening on http://" << opts.host << ":"
            << edge.bound_port() << " alias=" << opts.alias << "\n";
  edge.serve_forever();
  g_edge_ptr = nullptr;
  return 0;
}
