// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// KPS Keel — one encoder service: an engine plus its HttpEdge with handlers
// bound. The handlers capture the Service pointer (stable in its owning
// unique_ptr) and read everything through it, never loop locals.
#pragma once

#include "kps/keel/encoder_cli.hpp"
#include "kps/keel/encoder_engine.hpp"
#include "kps/keel/encoder_http_wire.hpp"
#include "kps/serve/http_edge.hpp"

#include <atomic>
#include <chrono>
#include <cstdlib>
#include <functional>
#include <iostream>
#include <memory>
#include <string>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

namespace kps::serve {

struct EncoderService {
  kps::keel::encoder::EncoderServiceCli cli;
  kps::keel::encoder::EncoderEngine engine;
  std::unique_ptr<kps::serve::HttpEdge> edge;
  std::string model_id;
};

inline kps::serve::ChatPathResult encoder_service_to_chat(
    kps::keel::encoder::wire::WireResponse&& wr) {
  kps::serve::ChatPathResult r;
  r.http_status = wr.http_status;
  r.body = std::move(wr.body);
  return r;
}

// The card is lost: end the process with `code` after `grace`, whatever its
// other threads wait for. One of them may sit in a driver call that never
// returns, or on a client that is slow to send.
inline void end_process_after(std::chrono::milliseconds grace, int code) {
  try {
    std::thread([grace, code]() {
      std::this_thread::sleep_for(grace);
      std::_Exit(code);
    }).detach();
  } catch (const std::system_error&) {
    std::_Exit(code);
  }
}

// Build one service: load the engine (sharing the owner's CUDA runtime and
// cubin when given) and bind health/models/embeddings/rerank handlers on a
// fresh HttpEdge. Returns false and sets err on load or bind failure; the
// caller names the model. Handlers capture the Service pointer, so they stay
// valid after the caller's loop moves on. When a CUDA forward fails the
// engine remembers it (device_failed): the handler then reports the error
// and invokes on_device_lost (the serve stops every edge and exits 3).
inline bool build_encoder_service(
    const kps::keel::encoder::EncoderServiceCli& svc_cli, const kps::keel::encoder::EncoderCli& cli,
    EncoderService& svc, std::string& err, const kps::keel::encoder::SharedCuda& shared = kps::keel::encoder::SharedCuda{},
    std::function<void()> on_device_lost = {}) {
  (void)shared;
  svc.cli = svc_cli;
  svc.model_id = svc_cli.alias.empty() ? svc_cli.model_path : svc_cli.alias;
  kps::keel::encoder::EncoderEngineOptions eng;
  eng.device = cli.device;
  eng.device_ordinal = cli.device_ordinal;
  eng.cuda_device_spec = cli.cuda_device_spec;
  eng.hsaco_path = cli.hsaco_path;
  eng.cubin_path = cli.cubin_path;
  eng.max_seq = svc_cli.max_seq;
  eng.pooling_override = svc_cli.pooling_override;
  eng.l2_norm_override = svc_cli.l2_norm_override;
  eng.gelu_tanh_override = svc_cli.gelu_tanh_override;
#if defined(ANNUL_HAS_CATALYST_CUDA) && ANNUL_HAS_CATALYST_CUDA
  const bool shared_cuda = shared.rt != nullptr;
  const bool loaded = shared_cuda
                          ? svc.engine.load_with_shared_cuda(svc_cli.model_path, eng, err,
                                                             shared.rt, shared.cubin)
                          : svc.engine.load(svc_cli.model_path, eng, err);
#else
  const bool loaded = svc.engine.load(svc_cli.model_path, eng, err);
#endif
  if (!loaded) return false;

  kps::serve::HttpEdgeConfig edge_cfg;
  edge_cfg.host = cli.host;
  edge_cfg.port = svc_cli.port;
  edge_cfg.workers = 8;
  edge_cfg.max_body_bytes = 32ull << 20;
  edge_cfg.backlog = 64;
  edge_cfg.keep_alive_idle_ms = 30000;
  svc.edge = std::make_unique<kps::serve::HttpEdge>(edge_cfg);
  if (!svc.edge->start(&err)) return false;

  EncoderService* self = &svc;
  svc.edge->set_health_handler([self]() {
    const auto& cfg = self->engine.config();
    const std::string status = self->engine.device_failed() ? "device_lost" : "ok";
    std::string health = std::string("{\"status\":\"") + status + "\",\"arch\":\"" +
                         kps::keel::encoder::wire::json_esc(cfg.arch_name) +
                         "\",\"pooling\":\"" +
                         kps::keel::encoder::EncoderEngine::pooling_name(cfg.pooling) +
                         "\",\"device\":\"" + self->engine.device_name() +
                         "\",\"max_seq\":" + std::to_string(self->engine.max_seq()) +
                         ",\"output_dim\":" + std::to_string(cfg.output_dim());
#if defined(ANNUL_HAS_CATALYST_CUDA) && ANNUL_HAS_CATALYST_CUDA
    if (self->engine.using_cuda()) {
      health += ",\"device_bytes\":" + std::to_string(self->engine.cuda_device_bytes());
    }
#endif
    health += "}";
    return health;
  });
  svc.edge->set_models_handler([self]() {
    return std::string("{\"object\":\"list\",\"data\":[{\"id\":\"") +
           kps::keel::encoder::wire::json_esc(self->model_id) +
           "\",\"object\":\"model\",\"owned_by\":\"annul\"}]}";
  });
  svc.edge->set_embeddings_request_handler(
      [self, on_device_lost](kps::serve::HttpRequest&& req) {
        auto result = encoder_service_to_chat(
            kps::keel::encoder::wire::handle_embeddings_json(self->engine, self->model_id, req.body_view()));
        if (self->engine.device_failed() && on_device_lost) on_device_lost();
        return result;
      });
  svc.edge->set_rerank_request_handler(
      [self, on_device_lost](kps::serve::HttpRequest&& req) {
        auto result = encoder_service_to_chat(
            kps::keel::encoder::wire::handle_rerank_json(self->engine, self->model_id, req.body_view()));
        if (self->engine.device_failed() && on_device_lost) on_device_lost();
        return result;
      });
  return true;
}

// Serve every service on its own thread until all have ended. `asked` is set by
// whoever wants the end (a signal, a lost card) before the edges are stopped. A
// listener that ends unasked stops the others, is named, and makes this return 1:
// the process must not live on half dead, nor pass for one that was told to stop.
inline int serve_all(std::vector<std::unique_ptr<EncoderService>>& services, const std::atomic<bool>& asked) {
  std::atomic<bool> stopping{false};
  std::atomic<int> code{0};
  std::vector<std::thread> threads;
  threads.reserve(services.size());
  for (auto& svc : services) {
    threads.emplace_back([&, self = svc.get()]() {
      self->edge->serve_forever();
      if (!asked.load() && !stopping.exchange(true)) {
        std::cerr << "annul_encoder_serve: the listener on port " << self->edge->bound_port() << " for model '"
                  << self->cli.model_path << "' ended by itself, stopping\n";
        code = 1;
      }
      for (auto& other : services) other->edge->stop();
    });
  }
  for (auto& t : threads) t.join();
  return code;
}

}  // namespace kps::serve
