// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// Clean-room Apache-2.0 Unified Bidirectional Encoder Serving Binary.
// Serves OpenAI-compatible /v1/embeddings (dense CLS/mean + L2 or SPLADE MLM)
// and Jina/TEI-compatible /v1/rerank (/rerank) over HttpEdge using
// Catalyst-AQL (gfx1151), Catalyst-CUDA (sm_86+) or exact FP32 CPU reference.
// One --model begins a new service; each service gets its own HttpEdge on its
// own thread. On CUDA all services share one CudaRuntime and one loaded cubin.

#include "kps/keel/annul_commit.hpp"
#include "kps/keel/encoder_cli.hpp"
#include "kps/keel/encoder_engine.hpp"
#include "kps/keel/encoder_http_wire.hpp"
#include "kps/serve/encoder_service.hpp"
#include "kps/serve/http_edge.hpp"

#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <string>
#include <thread>
#include <vector>

namespace {

std::vector<kps::serve::HttpEdge*> g_active_edges;
std::atomic<bool> g_device_lost{false};

void stop_all_edges() noexcept {
  for (auto* edge : g_active_edges) edge->stop();
}

void handle_signal(int) noexcept { stop_all_edges(); }

void print_usage(const char* argv0) {
  std::cerr
      << "Usage: " << argv0 << " --model <path-to-gguf> [options]\n"
      << "  --model <path>                Served model (repeat to serve several)\n"
      << "  --host <ip>                   Listen IPv4 for all services (default: 127.0.0.1)\n"
      << "  --port <port>                 Listen port for the service in hand (default: 8322)\n"
      << "  --alias <name>                Served model ID for the service in hand\n"
      << "  --hsaco <path>                Compiled encoder_gfx1151.hsaco for Catalyst-AQL\n"
      << "  --cubin <path>                Compiled encoder_sm86.cubin for Catalyst-CUDA\n"
      << "  --device <auto|cpu|aql|cuda>  Execution backend (default: auto)\n"
      << "  --device-ordinal <N>          GPU ordinal (default: 0)\n"
      << "  --cuda-device <ord|pci-bdf>   CUDA device by ordinal or PCIe bus id\n"
      << "  --max-seq <N>                 Max sequence tokens for the service in hand\n"
      << "  --pooling <auto|cls|mean|splade|rank>\n"
      << "  --normalize <auto|on|off>     L2-normalize dense embeddings\n"
      << "  --gelu <erf|tanh>             Override GELU approximation\n"
      << "  --version                     Say which commit this is, and stop\n"
      << "  -h, --help                    Show help\n";
}

}  // namespace

int main(int argc, char** argv) {
  if (kps::keel::said_version(argc, argv, "annul_encoder_serve")) return 0;
  kps::keel::encoder::EncoderCli cli;
  std::string err;
  if (!kps::keel::encoder::parse_encoder_cli(argc, argv, cli, err)) {
    std::cerr << "annul_encoder_serve: " << err << "\n";
    print_usage(argv[0]);
    return 2;
  }
  if (cli.show_help) {
    print_usage(argv[0]);
    return 0;
  }
  if (cli.services.empty()) {
    std::cerr << "annul_encoder_serve: --model <path> is required\n";
    print_usage(argv[0]);
    return 2;
  }

#if defined(ANNUL_HAS_CATALYST_CUDA) && ANNUL_HAS_CATALYST_CUDA
  const bool use_cuda = (cli.device == kps::keel::encoder::EncoderDeviceMode::Cuda ||
                         (cli.device == kps::keel::encoder::EncoderDeviceMode::Auto &&
                          !cli.cubin_path.empty()));
  // On CUDA all services share one CudaRuntime (one context, one loaded
  // cubin), made once here and handed to every engine. Each engine frees only
  // its own buffers. The runtime's single stream serializes work across
  // engines, each engine's own mutex keeps one forward per engine at a time,
  // and the launcher makes the context current on the launching thread, so a
  // request to one model cannot corrupt another's, and a failed launch in one
  // engine returns an error to that caller only.
  std::shared_ptr<kps::keel::catalyst_cuda::CudaRuntime> shared_rt;
  kps::keel::catalyst_cuda::CudaModule shared_cubin;
  bool have_shared_cubin = false;
  kps::keel::encoder::SharedCuda shared;
  if (use_cuda) {
    shared_rt = std::make_shared<kps::keel::catalyst_cuda::CudaRuntime>();
    if (!shared_rt->init(cli.device_ordinal, err,
                         kps::keel::encoder::EncoderEngine::cuda_selector(
                             cli.device_ordinal, cli.cuda_device_spec))) {
      std::cerr << "annul_encoder_serve: CUDA runtime init failed: " << err << "\n";
      return 1;
    }
    if (!shared_rt->load_cubin_file(cli.cubin_path, shared_cubin, err)) {
      std::cerr << "annul_encoder_serve: CUDA cubin load failed: " << err << "\n";
      shared_rt->shutdown();
      return 1;
    }
    shared.rt = shared_rt;
    shared.cubin = &shared_cubin;
    have_shared_cubin = true;
  }
#else
  kps::keel::encoder::SharedCuda shared;
#endif

  // Load models one after another; any failure names the model and ends the
  // process non-zero before any service starts answering. Handlers capture
  // the Service pointer (stable in its unique_ptr), never loop locals.
  std::vector<std::unique_ptr<kps::serve::EncoderService>> services;
  services.reserve(cli.services.size());
  for (const auto& svc_cli : cli.services) {
    auto svc = std::make_unique<kps::serve::EncoderService>();
    if (!kps::serve::build_encoder_service(
            svc_cli, cli, *svc, err, shared, []() {
              if (g_device_lost.exchange(true, std::memory_order_acq_rel)) return;
              kps::serve::end_process_after(std::chrono::seconds(3), 3);
              stop_all_edges();
            })) {
      std::cerr << "annul_encoder_serve: load/bind failed for model '" << svc_cli.model_path
                << "' on port " << svc_cli.port << ": " << err << "\n";
      return 1;
    }
    g_active_edges.push_back(svc->edge.get());
    services.push_back(std::move(svc));
  }

  std::signal(SIGINT, handle_signal);
  std::signal(SIGTERM, handle_signal);

  for (const auto& svc : services) {
    std::cerr << "annul_encoder_serve: listening on http://" << cli.host << ":" << svc->edge->bound_port()
              << " model=" << svc->cli.model_path << " arch=" << svc->engine.config().arch_name
              << " pooling=" << kps::keel::encoder::EncoderEngine::pooling_name(
                                     svc->engine.config().pooling)
              << " device=" << svc->engine.device_name()
              << " max_seq=" << svc->engine.max_seq() << "\n";
  }

  // Each service serves on its own thread. If one serve_forever returns by
  // itself, the process must not live on half dead: the first to return
  // stops all the others.
  std::vector<std::thread> threads;
  threads.reserve(services.size());
  for (auto& svc : services) {
    threads.emplace_back([&svc]() {
      svc->edge->serve_forever();
      stop_all_edges();
    });
  }
  for (auto& t : threads) t.join();

  // A CUDA forward failed: end with exit code 3 so a supervisor restarts.
  // Nothing is given back first: driver calls to a card that is gone may
  // never return, and the process's end frees the rest.
  if (g_device_lost.load(std::memory_order_acquire)) {
    std::cerr << "annul_encoder_serve: the card is lost, ending with exit code 3\n";
    std::_Exit(3);
  }

  g_active_edges.clear();
  for (auto& svc : services) svc->engine.shutdown();
#if defined(ANNUL_HAS_CATALYST_CUDA) && ANNUL_HAS_CATALYST_CUDA
  if (have_shared_cubin) shared_rt->unload_module(shared_cubin);
  if (shared_rt) shared_rt->shutdown();
#endif
  return 0;
}
