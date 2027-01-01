// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 KPS Authors
// KPS Serve — THE LISTENING EDGE. Zero llama, zero external HTTP dependency.
//
// WHY THIS DID NOT EXIST. Serve had her whole voice already -- OpenAI parse and format, admission
// policy, a 409 that lands before any backend is constructed, slots, continuous batching, a step
// scheduler and a native reply path -- and `kpsserve/tools/` was EMPTY. She had no main() and nothing
// bound a port. So there was no serving at all, only probes, and Gate 3 could not even be ATTEMPTED
// because Saks is real HTTP load.
//
// WHAT THIS IS AND IS NOT. It is the smallest honest HTTP/1.1 edge that lets her existing voice be
// reached: accept, frame a request, route it, hand it to the path she already has, frame the response.
// It is NOT a general web server and it does not pretend to be one -- and, per the release shape, every
// thing it does not do is enumerated in its own REFUSAL, never in a doc:
//   no TLS · no compression · no HTTP/2
//   no pipelining · no multipart · bodies bounded by max_body_bytes
// Native SSE is available only through an explicitly armed request-owned
// producer; there is no fake completed-response stream. Single chunked request
// bodies and Content-Length requests are both bounded;
// either may use Expect: 100-continue. Unsupported codings/expectations are refused.
// A request that needs any of those gets a refusal that NAMES the missing feature.
#pragma once
#include "kps/serve/openai_types.hpp"
#include "kps/serve/ingress_backing.hpp"

#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <string_view>

namespace kps::serve {

struct HttpEdgeConfig {
  std::string host{"127.0.0.1"};   // loopback by default; a dark side-port is not a public service
  std::uint16_t port{8140};
  std::uint64_t workers{4};
  std::uint64_t max_body_bytes{32ull << 20};
  int backlog{64};
  // Read timeout in ms. A client that opens a socket and never speaks must not hold a slot forever;
  // that is a denial of service we would have written ourselves.
  int read_timeout_ms{30000};
  // Absent leaves the single-listener body unchanged. An explicit zero is useful
  // only to tests which ask the kernel for an ephemeral private control port.
  std::optional<std::uint16_t> control_port;
  std::uint64_t max_wire_heap_bytes{0}; // Framing and admitted wire payload heap per listener; 0 disables.
  int keep_alive_idle_ms{0}; // Opt-in HTTP/1.1 idle custody; no worker is held while idle.
};

// One parsed request. Deliberately tiny: method, target, body, and the framing facts the refusals need.
struct HttpRequest {
  std::string method;
  std::string target;
  std::string content_type;
  std::string body;
  std::uint64_t request_id{0}; // edge-issued lifecycle identity, scoped by the serve generation
  std::string caller_request_id; // optional correlation only; never an owner/lease identity
  std::string vellum_hop_envelope; // unverified; never log or forward; empty on duplicate/oversized
  std::string adapter_header; // optional X-Annul-Adapter dynamic LoRA selector
  bool ok{false};
  std::string refusal;        // non-empty => reject with refusal_status
  int refusal_status{400};
  bool freeform_raw{false}; // only the validated x-kps-freeform header, never an ambient mode
  std::shared_ptr<const IngressPayload> payload;
  std::function<bool()> transport_cancelled; // peer reset or close/EOF; scoped independently of the descriptor number
  std::string_view body_view() const noexcept { return payload ? std::string_view(payload->bytes) : std::string_view(body); }
  void replace_body(std::string_view replacement) {
    if (!payload) { body.assign(replacement); return; }
    auto updated = std::make_shared<IngressPayload>(payload->backing);
    updated->bytes.assign(replacement);
    payload = std::move(updated);
  }
};

// The handler the edge routes to. It may return a request-owned SSE producer;
// the edge frames bytes and never decides admission or owns GPU work.
using ChatHandler = std::function<ChatPathResult(const std::string& json_body)>;
using ChatRequestHandler = std::function<ChatPathResult(HttpRequest&& request)>;
using TextHandler = std::function<std::string()>;
struct HttpRouteResponse {
  int status{200};
  std::string body;
  std::string content_type{"application/json"};
};
using ModelUtilityHandler = std::function<HttpRouteResponse(HttpRequest&& request)>;
struct QualificationHandlers {
  std::function<HttpRouteResponse()> runtime;
  std::function<HttpRouteResponse()> requests;
  std::function<HttpRouteResponse(const HttpRequest&)> cancel;
};

class HttpEdge {
 public:
  explicit HttpEdge(HttpEdgeConfig cfg);
  ~HttpEdge();

  HttpEdge(const HttpEdge&) = delete;
  HttpEdge& operator=(const HttpEdge&) = delete;

  void set_chat_handler(ChatHandler h) { chat_ = std::move(h); chat_request_ = {}; }
  void set_chat_request_handler(ChatRequestHandler h) { chat_request_ = std::move(h); chat_ = {}; }
  void set_completion_request_handler(ChatRequestHandler h) { completion_request_ = std::move(h); }
  void set_decide_request_handler(ChatRequestHandler h) { decide_request_ = std::move(h); }
  void set_advise_request_handler(ChatRequestHandler h) { advise_request_ = std::move(h); }
  void set_systemone_request_handler(ChatRequestHandler h) { systemone_request_ = std::move(h); }
  void set_decisions_request_handler(ChatRequestHandler h) { decisions_request_ = std::move(h); }
  void set_embeddings_request_handler(ChatRequestHandler h) { embeddings_request_ = std::move(h); }
  void set_rerank_request_handler(ChatRequestHandler h) { rerank_request_ = std::move(h); }
  void set_model_utility_handler(ModelUtilityHandler h) { model_utility_ = std::move(h); }
  void set_dory_request_handler(ModelUtilityHandler h) { dory_request_ = std::move(h); }
  void set_audio_speech_handler(ModelUtilityHandler h) { audio_speech_ = std::move(h); }
  void set_audio_transcriptions_handler(ModelUtilityHandler h) { audio_transcriptions_ = std::move(h); }
  // Read-only runtime sight for the existing Interweave organ. The edge
  // frames it but never constructs or edits the snapshot.
  void set_interweave_handler(TextHandler h) { interweave_ = std::move(h); }
  void set_slots_handler(TextHandler h) { slots_ = std::move(h); }
  void set_props_handler(TextHandler h) { props_ = std::move(h); }
  void set_models_handler(TextHandler h) { models_ = std::move(h); }
  void set_lora_adapters_handler(TextHandler h) { lora_adapters_ = std::move(h); }
  void set_health_handler(TextHandler h) { health_ = std::move(h); }
  // These diagnostic control routes are wired only by the isolated borrowed
  // qualification profile; the edge itself owns no model/lease policy.
  void set_qualification_handlers(QualificationHandlers h) { qualification_ = std::move(h); }
  // Extra text reported by /health, e.g. the declared envelope. The edge does not invent it.
  void set_health_note(std::string s) { health_note_ = std::move(s); }

  bool start(std::string* err);   // bind + listen; does not block
  void serve_forever();           // accept loop until stop()
  void stop();
  bool stop_requested() const noexcept {
    return stop_.load(std::memory_order_acquire) ||
        (parent_stop_ && parent_stop_->load(std::memory_order_acquire));
  }
  std::uint16_t bound_port() const { return bound_port_; }
  std::uint16_t control_bound_port() const { return control_ ? control_->bound_port() : 0; }
  std::uint64_t wire_bytes_held() const noexcept { return ingress_ ? ingress_->held() : 0; }
  // Active edge requests, including work on its way to native cohort admission.
  // Parked keep-alive sockets hold neither an active count nor a worker.
  std::uint64_t inflight_connections() const {
    return inflight_connections_.load(std::memory_order_acquire);
  }

 private:
  void handle_conn(int fd, bool may_reuse, bool& reusable);
  std::uint64_t allocate_request_id() noexcept;

  HttpEdgeConfig cfg_;
  ChatHandler chat_;
  ChatRequestHandler chat_request_;
  ChatRequestHandler completion_request_;
  ChatRequestHandler decide_request_;
  ChatRequestHandler advise_request_;
  ChatRequestHandler systemone_request_;
  ChatRequestHandler decisions_request_;
  ChatRequestHandler embeddings_request_;
  ChatRequestHandler rerank_request_;
  ModelUtilityHandler model_utility_;
  ModelUtilityHandler dory_request_;
  ModelUtilityHandler audio_speech_;
  ModelUtilityHandler audio_transcriptions_;
  TextHandler interweave_;
  TextHandler slots_;
  TextHandler props_;
  TextHandler models_;
  TextHandler lora_adapters_;
  TextHandler health_;
  QualificationHandlers qualification_;
  std::string health_note_;
  int listen_fd_{-1};
  std::uint16_t bound_port_{0};
  std::atomic<bool> stop_{false};
  std::atomic<std::uint64_t> inflight_connections_{0};
  std::shared_ptr<IngressBacking> ingress_;
  std::atomic<std::uint64_t> next_request_id_{1};
  bool control_only_{false};
  const std::atomic<bool>* parent_stop_{nullptr};
  std::unique_ptr<HttpEdge> control_;
};

// Exposed for tests: framing must be testable without a socket, because a parser that can only be
// exercised through a live port is a parser nobody tests.
HttpRequest parse_http_request(std::string_view raw, std::uint64_t max_body_bytes);
std::string format_http_response(int status, const std::string& body,
                                 const std::string& content_type = "application/json",
                                 const ResponseHeaders& headers = {}, bool keep_alive = false);

}  // namespace kps::serve
