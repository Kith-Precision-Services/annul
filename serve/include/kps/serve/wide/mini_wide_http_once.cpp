// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 KPS Authors
//
// The HTTP side of annul_vellum_peer: OpenAI-style requests in, one turn each on a lane of the executor.
//
// A body is read by the parser annul_vellum_serve uses, and whose kept page a call may continue is page_owner.hpp's
// rule, as on every other server here. What this one cannot do, it refuses by name.
#include "mini_wide_http_once.hpp"

#include "kps/keel/native_tool_schema.hpp"
#include "kps/serve/http_edge.hpp"
#include "kps/serve/page_owner.hpp"
#include "kps/serve/vellum_server.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <csignal>
#include <cstdio>
#include <deque>
#include <iostream>
#include <map>
#include <mutex>
#include <thread>
#include <utility>

namespace kps::serve::borrowed {
namespace {
using vellum_json::quote;

ChatPathResult refusal(int status, std::string_view message) {
    const char* type = status == 503 ? "service_unavailable" : status < 500 ? "invalid_request_error" : "server_error";
    return {status, "{\"error\":{\"message\":" + quote(message) + ",\"type\":" + quote(type) + ",\"code\":" +
                        std::to_string(status) + "}}", true, nullptr, {}};
}

uint64_t now_seconds() {
    const auto since = std::chrono::system_clock::now().time_since_epoch();
    return static_cast<uint64_t>(std::max<int64_t>(0, std::chrono::duration_cast<std::chrono::seconds>(since).count()));
}

const char* unsupported(const VellumChatRequest& req) {
    if (!req.stop.empty()) return "stop";
    if (req.dry.enabled()) return "dry_multiplier";
    if (req.id_slot >= 0) return "id_slot";
    for (const auto& m : req.prompt_input.messages) {
        for (const auto& part : m.content_parts) {
            if (part.type.find("image") != std::string::npos) return "image content";
        }
    }
    return nullptr;
}

MiniWideToolInput turn_input(VellumChatRequest& req, int draw_budget) {
    MiniWideToolInput in;
    in.temperature = req.temperature;
    in.top_p = req.top_p;
    in.top_k = req.top_k;
    in.min_p = req.min_p;
    if (req.seeded) in.seed = static_cast<std::uint32_t>(req.seed);
    in.draw_limit = req.max_tokens > 0 ? std::min(req.max_tokens, draw_budget) : draw_budget;
    if (req.raw_completion) return in;

    in.messages_json = std::move(req.messages_json);
    in.tools_json = req.tools_json.empty() ? "[]" : std::move(req.tools_json);
    in.model_identity = req.prompt_input.options.model_identity;
    in.reasoning_effort = req.prompt_input.options.reasoning_effort;
    in.numeric_reasoning_effort = req.prompt_input.options.numeric_reasoning_effort;
    if (in.reasoning_effort.empty() && in.numeric_reasoning_effort == 0.0) in.reasoning_effort = "none";
    using Mode = VellumToolChoiceMode;
    const auto mode = req.prompt_input.tools.empty() ? Mode::None : req.tool_choice.mode;
    in.tool_choice = mode == Mode::None       ? MiniWideToolChoice::none
                     : mode == Mode::Required ? MiniWideToolChoice::required
                     : mode == Mode::Named    ? MiniWideToolChoice::named
                                              : MiniWideToolChoice::automatic;
    in.named_tool = req.tool_choice.named_function;
    std::map<std::string, std::shared_ptr<const kps::keel::NativeToolSchema>> schemas;
    for (const auto& tool : req.prompt_input.tools) {
        schemas.emplace(tool.name, kps::keel::native_compile_tool_schema(tool.parameters_json));
    }
    in.accepts_arguments = [schemas = std::move(schemas)](const std::string& name, const std::string& arguments) {
        const auto it = schemas.find(name);
        return it != schemas.end() && kps::keel::native_tool_schema_accepts(*it->second, arguments);
    };
    return in;
}

// The text a lane's page is known by. What makes it this talk and no other is its first message past the system opening:
// callers with the same tools and the same long instructions are not one talk.
WidePrefixFingerprint page_text(const VellumChatRequest& req, const MiniWideToolInput& in) {
    if (req.raw_completion) return WidePrefixFingerprint::from_parts({}, req.raw_prompt);
    auto text = WidePrefixFingerprint::from_parts(in.tools_json, in.messages_json);
    for (const auto message : kps::keel::native_json_wire::array(in.messages_json)) {
        const auto role = kps::keel::native_json_wire::string(kps::keel::native_json_wire::object(message).at("role"));
        if (role == "system" || role == "developer") continue;
        const auto end = in.tools_json.size() + 1 + static_cast<std::size_t>(message.data() + message.size() - in.messages_json.data());
        if (end <= text.text.size()) text.first_message_end = static_cast<int32_t>(end);
        break;
    }
    return text;
}

std::string_view whole_characters(std::string_view text) {
    return text.substr(0, kps::keel::native_json_wire::utf8_complete_prefix(text));
}

// One answer: its name and how its parts are written, whole or as events.
struct Answer {
    uint64_t id{0};
    std::string model;
    bool raw{false};
    uint64_t created{now_seconds()};
    bool role_sent{false};

    std::string head(const char* chat_object) const {
        return "{\"id\":\"" + std::string(raw ? "cmpl-" : "chatcmpl-") + std::to_string(id) + "\",\"object\":\"" +
               (raw ? "text_completion" : chat_object) + "\",\"created\":" + std::to_string(created) +
               ",\"model\":" + quote(model) + ",\"choices\":[{\"index\":0,";
    }
    std::string event(const std::string& choice, const std::string& finish, const std::string& tail = {}) const {
        return "data: " + head("chat.completion.chunk") + choice + ",\"finish_reason\":" + finish + "}]" + tail + "}\n\n";
    }
    std::string delta(const std::string& fields) {
        const bool first = !std::exchange(role_sent, true);
        return event("\"delta\":{" + std::string(first ? "\"role\":\"assistant\"," : "") + fields + "}", "null");
    }
    std::string text(const char* key, std::string_view words) {
        return raw ? event("\"text\":" + quote(words), "null") : delta("\"" + std::string(key) + "\":" + quote(words));
    }
    std::string call(const MiniWideToolResult& r, const char* index) const {
        return "\"tool_calls\":[{" + std::string(index) + "\"id\":\"call_" + std::to_string(id) +
               "\",\"type\":\"function\",\"function\":{\"name\":" + quote(r.tool_name) + ",\"arguments\":" +
               quote(r.arguments) + "}}]";
    }
    std::string end(const MiniWideToolResult& r, const std::string& counts) const {
        return event(raw ? "\"text\":\"\"" : "\"delta\":{}", quote(r.finish_reason), counts) + "data: [DONE]\n\n";
    }
    std::string whole(const MiniWideToolResult& r, const std::string& reasoning, const std::string& counts) const {
        const std::string words = quote(whole_characters(r.text));
        const bool called = r.finish_reason == "tool_calls";
        const std::string body =
            raw ? "\"text\":" + words
                : "\"message\":{\"role\":\"assistant\",\"content\":" + (called && r.text.empty() ? "null" : words) +
                      (reasoning.empty() ? "" : ",\"reasoning_content\":" + quote(whole_characters(reasoning))) +
                      (called ? "," + call(r, "") : "") + "}";
        return head("chat.completion") + body + ",\"finish_reason\":" + quote(r.finish_reason) + "}]" + counts + "}";
    }
};

std::string counts(const MiniWideToolResult& r, const WideTurnExtras& extras, bool speculative) {
    const auto fresh = r.prompt_tokens - std::min(r.cached_tokens, r.prompt_tokens);
    const double read_s = r.prefill_seconds;
    const double wrote_s = extras.decode_seconds > 0 ? extras.decode_seconds : std::max(0.0, r.tool_seconds - read_s);
    char times[256];
    std::snprintf(times, sizeof(times),
                  "\"prompt_ms\":%.3f,\"prompt_per_second\":%.3f,\"predicted_ms\":%.3f,\"predicted_per_second\":%.3f",
                  read_s * 1000, read_s > 0 ? double(fresh) / read_s : 0.0, wrote_s * 1000,
                  wrote_s > 0 ? r.sampled_tokens / wrote_s : 0.0);
    std::string out = ",\"usage\":{\"prompt_tokens\":" + std::to_string(r.prompt_tokens) + ",\"completion_tokens\":" +
                      std::to_string(r.sampled_tokens) + ",\"total_tokens\":" +
                      std::to_string(r.prompt_tokens + static_cast<std::size_t>(r.sampled_tokens)) +
                      ",\"prompt_tokens_details\":{\"cached_tokens\":" + std::to_string(r.cached_tokens) +
                      "}},\"timings\":{\"cache_n\":" + std::to_string(r.cached_tokens) + ",\"prompt_n\":" +
                      std::to_string(fresh) + ",\"predicted_n\":" + std::to_string(r.sampled_tokens) + "," + times;
    if (extras.draft_n || speculative) {
        out += ",\"draft_n\":" + std::to_string(extras.draft_n) + ",\"draft_n_accepted\":" +
               std::to_string(extras.draft_n_accepted);
    }
    return out + "}";
}

// A lane, held for one turn. What it read is kept only if the turn came to its end.
struct Lane {
    WideNamespaceLruAdmission& book;
    WideNamespaceLruAdmission::Lease lease;
    bool whole{false};
    ~Lane() { (void)book.release(whole, lease); }
};

// The turn runs on a thread of its own and never waits for whoever reads: a slow reader holds up nobody's lane.
class TurnStream final : public ChatPathResult::Stream {
public:
    ~TurnStream() override {
        cancel();
        if (turn_.joinable()) turn_.join();
    }
    void run(std::function<void(TurnStream&)> turn) {
        turn_ = std::thread([this, turn = std::move(turn)]() mutable {
            turn(*this);
            turn = {};
            std::lock_guard lock(mu_);
            done_ = true;
            changed_.notify_all();
        });
    }
    void push(std::string event) {
        std::lock_guard lock(mu_);
        events_.push_back(std::move(event));
        changed_.notify_all();
    }
    bool stopped() const noexcept { return stopped_; }
    void cancel() override {
        std::lock_guard lock(mu_);
        stopped_ = true;
        changed_.notify_all();
    }
    bool next(std::string* event) override {
        std::unique_lock lock(mu_);
        changed_.wait(lock, [this] { return stopped_ || done_ || !events_.empty(); });
        if (stopped_ || events_.empty()) return false;
        *event = std::move(events_.front());
        events_.pop_front();
        return true;
    }

private:
    std::mutex mu_;
    std::condition_variable changed_;
    std::deque<std::string> events_;
    std::atomic<bool> stopped_{false};
    bool done_{false};
    std::thread turn_;
};

std::atomic<HttpEdge*> running_edge{};
static_assert(std::atomic<HttpEdge*>::is_always_lock_free);
void stop_running_edge(int) {
    if (auto* edge = running_edge.load()) edge->stop();
}
struct StopsOnSignal {
    explicit StopsOnSignal(HttpEdge& edge) {
        running_edge = &edge;
        on_int = std::signal(SIGINT, stop_running_edge);
        on_term = std::signal(SIGTERM, stop_running_edge);
    }
    ~StopsOnSignal() {
        std::signal(SIGINT, on_int);
        std::signal(SIGTERM, on_term);
        running_edge = nullptr;
    }
    void (*on_int)(int);
    void (*on_term)(int);
};
}  // namespace

int serve_mini_wide_http(unsigned port, unsigned lanes, MiniWideToolRun run,
                         std::shared_ptr<VellumHopVerifier> signed_scope, std::string_view model, int draw_budget,
                         WideSeatProps props, std::string_view bind_host) {
    HttpEdgeConfig config;
    config.host = bind_host;
    config.port = static_cast<uint16_t>(port);
    config.workers = std::max(64u, 2 * lanes);  // an answer nobody reads holds its worker, not its lane
    config.keep_alive_idle_ms = 5000;
    WideNamespaceLruAdmission book(lanes, 0);
    HttpEdge edge(config);
    const std::string n_ctx = std::to_string(props.n_ctx);

    edge.set_health_note("vellum-peer:" + std::string(model));
    edge.set_slots_handler([&] {
        std::string rows;
        for (const auto& s : book.snapshot()) {
            rows += std::string(rows.empty() ? "" : ",") + "{\"id\":" + std::to_string(s.id) + ",\"is_processing\":" +
                    (s.request_id ? "true" : "false") + ",\"request_id\":" + std::to_string(s.request_id) +
                    ",\"n_ctx\":" + n_ctx + "}";
        }
        return "[" + rows + "]";
    });
    edge.set_props_handler([&] {
        return "{\"total_slots\":" + std::to_string(lanes) + ",\"model_alias\":" + quote(model) + ",\"model_path\":" +
               quote(props.model_path) + ",\"speculative\":" + (props.speculative ? "true" : "false") +
               ",\"default_generation_settings\":{\"n_ctx\":" + n_ctx + ",\"params\":{\"n_predict\":" +
               std::to_string(draw_budget) + "}},\"chat_template\":" + quote(props.chat_template) +
               ",\"chat_template_sha256\":" + quote(props.chat_template_sha256) + "}";
    });
    edge.set_models_handler([&] {
        return "{\"object\":\"list\",\"data\":[{\"id\":" + quote(model) + ",\"object\":\"model\"}]}";
    });
    edge.set_model_utility_handler([&](HttpRequest&& http) -> HttpRouteResponse {
        if (http.target != "/tokenize") return {404, refusal(404, "not served here").body};
        try {
            const auto body = vellum_json::trim_ws(http.body_view());
            if (!vellum_json::validate_json_object(body)) throw std::invalid_argument("a JSON object is required");
            const auto fields = kps::keel::native_json_wire::object(body);
            if (!fields.count("content")) throw std::invalid_argument("'content' is required");
            const bool special =
                fields.count("add_special") && vellum_json::parse_bool(fields.at("add_special"), "add_special");
            std::string ids;
            for (const auto id : props.tokenize(vellum_json::parse_string(fields.at("content"), "content"), special)) {
                ids += (ids.empty() ? "" : ",") + std::to_string(id);
            }
            return {200, "{\"tokens\":[" + ids + "]}"};
        } catch (const std::exception& e) {
            return {400, refusal(400, e.what()).body};
        }
    });

    const auto answer = [&](HttpRequest&& http, VellumChatRequest req) -> ChatPathResult {
        if (!req.ok) return refusal(400, req.error);
        if (const char* what = unsupported(req)) return refusal(400, std::string(what) + " is not supported by this server");
        MiniWideToolInput input;
        WidePrefixFingerprint prompt;
        try {  // whatever is wrong with the request is said before it takes a lane, and with it somebody's page
            if (!req.raw_completion) (void)render_vellum_prompt(req.prompt_input);
            input = turn_input(req, draw_budget);
            prompt = page_text(req, input);
        } catch (const std::exception& e) {
            return refusal(400, e.what());
        }

        const auto busy = [lanes] { return refusal(503, "all " + std::to_string(lanes) + " lanes are busy, try again"); };
        if (book.active_count() >= lanes) return busy();  // before the seal is looked at: it holds only once
        std::optional<WideNamespaceKey> owner;
        if (req.cache_prompt) owner = page_owner(http, signed_scope, req.scope_key, now_seconds());
        WideNamespaceLruAdmission::Lease lease;
        if (book.admit_signed(owner, http.request_id, lease, prompt, req.cache_ttl_s) != WideNamespaceLruAdmission::Result::admitted) {
            return busy();
        }
        const auto lane = std::shared_ptr<Lane>(new Lane{book, lease});
        const uint64_t id = http.request_id;
        Answer form{id, std::string(model), req.raw_completion};
        WideTurnExtras extras;
        extras.ignore_eos = req.ignore_eos;
        extras.raw_completion = req.raw_completion;
        extras.raw_prompt = std::move(req.raw_prompt);

        const auto turn = [&run, &book, id](Lane& held, MiniWideToolInput in, WideTurnExtras& ext,
                                            const std::function<bool()>& gone) {
            wide_turn_extras() = std::move(ext);
            auto result = run(std::move(in), id, held.lease.placement, gone, [&book] { return book.solo(); });
            held.whole = true;
            ext = std::exchange(wide_turn_extras(), {});
            return result;
        };
        // Only the request's number reaches the log: the words of an error can hold the caller's.
        const auto failed = [id](int status) { std::cerr << "WIDE_HTTP_FAIL request_id=" << id << " status=" << status << '\n'; };

        if (!req.stream) {
            try {
                const auto result = turn(*lane, std::move(input), extras, http.transport_cancelled);
                return {200, form.whole(result, extras.reasoning_content, counts(result, extras, props.speculative)), false, nullptr, {}};
            } catch (const WideHttpStatusError& e) {
                failed(e.http_status);
                return refusal(e.http_status, e.what());
            } catch (const std::exception&) {
                failed(500);
                return refusal(500, "the turn did not come to its end");
            }
        }

        auto stream = std::make_shared<TurnStream>();
        stream->run([=, &props, lane = lane, gone = std::move(http.transport_cancelled)](TurnStream& out) mutable {
            const std::function<bool()> lost = [&] { return out.stopped() || (gone && gone()); };
            std::string held;  // the start of a character whose end has not come yet
            const auto say = [&](const char* key, std::string_view words) {
                held += words;
                const auto n = kps::keel::native_json_wire::utf8_complete_prefix(held);
                if (n) out.push(form.text(key, std::string_view(held).substr(0, n)));
                held.erase(0, n);
                return !out.stopped();
            };
            bool thought = false, spoke = false;
            input.emit_text = [&](std::string_view words) {
                spoke = true;
                return say("content", words);
            };
            extras.emit_reasoning = [&](std::string_view words) {
                thought = true;
                return say("reasoning_content", words);
            };
            const auto error = [&](int status, std::string_view message) {
                failed(status);
                out.push("data: " + refusal(status, message).body + "\n\n");
            };
            try {
                const auto result = turn(*lane, std::move(input), extras, lost);
                lane.reset();
                if (!thought && !extras.reasoning_content.empty()) out.push(form.text("reasoning_content", whole_characters(extras.reasoning_content)));
                if (!spoke && !result.text.empty()) out.push(form.text("content", whole_characters(result.text)));
                if (result.finish_reason == "tool_calls") out.push(form.delta(form.call(result, "\"index\":0,")));
                out.push(form.end(result, counts(result, extras, props.speculative)));
            } catch (const WideHttpStatusError& e) {
                error(e.http_status, e.what());
            } catch (const std::exception&) {
                error(500, "the turn did not come to its end");
            }
        });
        ChatPathResult out;
        out.stream = std::move(stream);
        return out;
    };
    edge.set_chat_request_handler([&](HttpRequest&& http) {
        auto req = parse_vellum_chat_request(http.body_view(), {}, 0, /*ink_house=*/true);
        return answer(std::move(http), std::move(req));
    });
    edge.set_completion_request_handler([&](HttpRequest&& http) {
        auto req = parse_vellum_completion_request(http.body_view(), 0, /*ink_house=*/true);
        return answer(std::move(http), std::move(req));
    });

    StopsOnSignal signals(edge);
    std::string error;
    if (!edge.start(&error)) throw std::runtime_error("cannot listen: " + error);
    std::cerr << "WIDE_HTTP_LISTEN port=" << edge.bound_port() << '\n';
    edge.serve_forever();
    return 0;
}
}  // namespace kps::serve::borrowed
