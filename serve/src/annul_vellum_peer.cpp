// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// Clean-room Apache-2.0 Vellum (Inkling 2) serving frontend peer.
// Wires Keel native GGUF BPE v2, Serve deterministic prompt renderer & O(N)
// streaming parser, Keel native Inkling tool-call constraint FSM, and Keel
// clean-room CPU sampler / Leviathan speculative verifier directly onto
// Serve's HttpEdge, VellumHopVerifier, and multi-lane binary IPC tape.
// Zero llama.cpp, zero ggml, zero Vulkan, zero Jinja dependencies.

#include "kps/keel/annul_commit.hpp"
#include "kps/keel/native_inkling_tool.hpp"
#include "kps/keel/native_json_wire.hpp"
#include "kps/keel/native_tool_grammar.hpp"
#include "kps/keel/native_tool_schema.hpp"
#include "kps/keel/native_vellum_sampler.hpp"
#include "kps/keel/tokenizer.hpp"
#include "kps/serve/vellum_parser.hpp"
#include "kps/serve/vellum_prompt.hpp"

#include "mini_wide_decode_pair.hpp"
#include "mini_wide_draft_geometry.hpp"
#include "mini_wide_http_once.hpp"
#include "mini_wide_mapped_verify.hpp"
#include "mini_wide_tool_tape.hpp"
#include "vellum_loom_attention_plan.hpp"

#ifdef ANNUL_WIDE_SIGNED_SCOPE
#include "kps/serve/vellum_hop_identity.hpp"
#include <openssl/crypto.h>
#include <openssl/evp.h>
#include <poll.h>
#endif

#ifdef ANNUL_WIDE_HTTP_LAB
#include <iomanip>
#include <sstream>
namespace kps::serve::borrowed {
struct WideSeatProps {
  int32_t n_ctx{0};
  int32_t n_vocab{0};
  std::string model_path;
  std::string chat_template;
  std::string chat_template_sha256;
  bool speculative{false};
  std::function<std::vector<int32_t>(std::string_view, bool)> tokenize;
};
void set_wide_seat_props(WideSeatProps props);
struct WideTurnExtras {
  bool ignore_eos{false};
  bool raw_completion{false};
  std::string raw_prompt;
  std::string reasoning_content;
  std::function<bool(std::string_view)> emit_reasoning{};
  uint64_t draft_n{0};
  uint64_t draft_n_accepted{0};
  double decode_seconds{0.0};
};
const WideTurnExtras& current_wide_turn_extras() noexcept;
void record_wide_turn_timings(uint64_t draft_n, uint64_t draft_n_accepted,
                              double decode_seconds,
                              std::string_view reasoning_content = {});
}  // namespace kps::serve::borrowed
#endif

#include <stdexcept>
namespace kps::serve::borrowed {
struct WideHttpStatusError : std::runtime_error {
  int http_status;
  WideHttpStatusError(int status, const std::string& msg)
      : std::runtime_error(msg), http_status(status) {}
};
}  // namespace kps::serve::borrowed

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <iostream>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_set>
#include <utility>
#include <vector>

namespace kps::serve::vellum_peer {

using namespace kps::serve::borrowed::tool_tape;
using kps::serve::borrowed::MiniWideToolChoice;
using kps::serve::borrowed::MiniWideToolInput;
using kps::serve::borrowed::MiniWideToolResult;
using kps::serve::borrowed::MultiPrefixSpan;
using kps::serve::borrowed::WideCachePlacement;
using kps::serve::borrowed::WideDecodeCohort;
using kps::serve::borrowed::WideDecodePair;
using kps::serve::borrowed::WidePrefixCohort;
using kps::serve::borrowed::WidePrefixPair;
using kps::serve::borrowed::WideReadyPrefix;
using kps::serve::borrowed::encode_multi_prefill;
using kps::serve::borrowed::encode_multi_prefill_last;
using kps::serve::borrowed::encode_multi_prefill_tail;

struct MultiDraftPacket {
  uint64_t request_id{};
  CohortToken wire{};
  std::vector<float>* rows_dst{nullptr};
};

struct MultiDraftReply {
  std::vector<int32_t> proposals;
  std::vector<std::vector<kps::keel::VellumProposalEntry>> proposal_q;
  std::vector<float> rows;
  unsigned cohort_size{1};
  int32_t error_status{0};
  std::string error_message;
};

using WideMultiDraftCohort = WideDecodeCohort<MultiDraftPacket, MultiDraftReply>;

// FIFO command custody so yielding prefills cannot cut ahead of waiting
// siblings or cancellations.
class FairTape {
 public:
  void lock() {
    std::unique_lock lock(mu_);
    const auto ticket = issued_++;
    ready_.wait(lock, [&] { return ticket == serving_; });
  }
  void unlock() {
    {
      std::lock_guard lock(mu_);
      ++serving_;
    }
    ready_.notify_all();
  }

 private:
  std::mutex mu_;
  std::condition_variable ready_;
  std::uint64_t issued_{}, serving_{};
};

// Coordinates decode progress between prefill chunks without holding the tape.
class MixedTurns {
 public:
  void decoded(bool returning) {
    {
      std::lock_guard lock(mu_);
      ++decode_steps_;
      if (returning) ++return_steps_;
    }
    cv_.notify_all();
  }
  void start_decode(bool returning) {
    {
      std::lock_guard lock(mu_);
      ++ready_;
      if (returning) ++warm_ready_;
    }
    cv_.notify_all();
  }
  bool together() {
    std::lock_guard lock(mu_);
    return ready_ >= 2;
  }
  bool has_decoder() {
    std::lock_guard lock(mu_);
    return ready_ != 0;
  }
  unsigned decoder_count() {
    std::lock_guard lock(mu_);
    return ready_;
  }
  void start_prefill() {
    {
      std::lock_guard lock(mu_);
      ++prefilling_;
    }
    cv_.notify_all();
  }
  void end_prefill() {
    {
      std::lock_guard lock(mu_);
      if (prefilling_) --prefilling_;
    }
    cv_.notify_all();
  }
  unsigned prefill_count() {
    std::lock_guard lock(mu_);
    return prefilling_;
  }
  void begin_prepare() {
    {
      std::lock_guard lock(mu_);
      ++preparing_;
    }
    cv_.notify_all();
  }
  void end_prepare() {
    {
      std::lock_guard lock(mu_);
      if (preparing_) --preparing_;
    }
    cv_.notify_all();
  }
  unsigned preparing_count() {
    std::lock_guard lock(mu_);
    return preparing_;
  }
  void wait_for_preparing_clear(std::chrono::milliseconds limit) {
    std::unique_lock lock(mu_);
    if (!preparing_) return;
    cv_.wait_for(lock, limit, [&] { return preparing_ == 0; });
  }
  void wait_for_decoder_change(std::chrono::milliseconds limit) {
    std::unique_lock lock(mu_);
    if (!ready_) return;
    const auto cur_steps = decode_steps_;
    const auto cur_ready = ready_;
    cv_.wait_for(lock, limit, [&] {
      return !ready_ || ready_ != cur_ready || decode_steps_ != cur_steps;
    });
  }
  void done(bool warm, bool ready) {
    {
      std::lock_guard lock(mu_);
      if (warm && ready) --warm_ready_;
      if (ready) --ready_;
    }
    cv_.notify_all();
  }
  void before_prefill_chunk(bool returning_append) {
    std::unique_lock lock(mu_);
    const auto ready = [&] { return returning_append ? ready_ : warm_ready_; };
    const auto steps = [&] { return returning_append ? decode_steps_ : return_steps_; };
    if (!ready()) return;
    const auto goal = steps() + (returning_append ? 4 : 24);
    const auto limit = std::chrono::milliseconds(returning_append ? 200 : 1600);
    cv_.wait_for(lock, limit, [&] { return !ready() || steps() >= goal; });
  }

 private:
  std::mutex mu_;
  std::condition_variable cv_;
  std::uint64_t decode_steps_{}, return_steps_{};
  unsigned warm_ready_{}, ready_{}, prefilling_{}, preparing_{};
};

// Stream-parameterized binary tape readers (identical wire format to
// mini_wide_tool_tape.hpp, allowing in-process pipe testing without stdin).
inline Header read_header_from(FILE* in, uint64_t expected_request = request) {
  Header h{};
  require(std::fread(&h, sizeof(h), 1, in) == 1, "tool tape short header");
  require(h.generation_id == generation && h.request_id &&
              (!expected_request || h.request_id == expected_request) &&
              h.count <= frame_limit(static_cast<Kind>(h.kind)),
          "tool tape foreign request");
  return h;
}

template <class T>
std::vector<T> read_frame_from(FILE* in, Header h, Kind expected, std::size_t limit) {
  require(h.kind == uint32_t(expected) && h.count <= limit, "tool tape unexpected frame");
  std::vector<T> out(h.count);
  require(out.empty() || std::fread(out.data(), sizeof(T), out.size(), in) == out.size(),
          "tool tape short frame");
  return out;
}

template <class T>
void read_frame_into(FILE* in, Header h, Kind expected, std::size_t limit, std::vector<T>& out) {
  require(h.kind == uint32_t(expected) && h.count <= limit, "tool tape unexpected frame");
  out.resize(h.count);
  require(out.empty() || std::fread(out.data(), sizeof(T), out.size(), in) == out.size(),
          "tool tape short frame");
}

inline constexpr uint32_t kTapeErrorKind = 31u;

struct WideTapeError : std::runtime_error {
  int32_t http_status;
  WideTapeError(int32_t status, const std::string& msg)
      : std::runtime_error(msg), http_status(status) {}
};

inline std::pair<int32_t, std::string> read_tape_error_payload(FILE* in, Header h) {
  std::vector<uint8_t> raw(h.count);
  require(raw.empty() || std::fread(raw.data(), 1, raw.size(), in) == raw.size(),
          "tool tape short error payload");
  int32_t status = 500;
  std::string msg = "executor request failed";
  if (raw.size() >= sizeof(int32_t)) {
    std::memcpy(&status, raw.data(), sizeof(status));
    if (raw.size() > sizeof(int32_t)) {
      msg.assign(reinterpret_cast<const char*>(raw.data() + sizeof(int32_t)),
                 raw.size() - sizeof(int32_t));
    }
  }
  return {status, std::move(msg)};
}

[[noreturn]] inline void throw_wide_status_error(int32_t status, const std::string& msg) {
#ifdef ANNUL_WIDE_HTTP_LAB
  throw kps::serve::borrowed::WideHttpStatusError(status, msg);
#else
  throw WideTapeError(status, msg);
#endif
}

template <class T>
std::vector<T> read_frame_or_error_from(FILE* in, Header h, Kind expected, std::size_t limit,
                                        bool& reply_due) {
  if (h.kind == kTapeErrorKind) {
    const auto [status, msg] = read_tape_error_payload(in, h);
    reply_due = false;
    throw_wide_status_error(status, msg);
  }
  return read_frame_from<T>(in, h, expected, limit);
}

inline std::vector<ProposalMass> read_proposal_support_from(FILE* in, uint64_t request_id) {
  auto q = read_frame_from<ProposalMass>(
      in, read_header_from(in, request_id), Kind::proposal_support, max_proposal_support);
  require(!q.empty(), "missing sampled proposal support");
  return q;
}

struct TurnContext {
  const kps::keel::TokenizerTable& tokenizer;
  std::shared_ptr<const kps::keel::NativeInklingVocabulary> ink_vocab;
  FILE* input{stdin};
  FILE* output{nullptr};
  FairTape& tape_mutex;
  MappedVerifyRows& mapped;
  MixedTurns& turns;
  WideDecodePair* cohort{nullptr};
  WidePrefixPair* prefix_cohort{nullptr};
  WideMultiDraftCohort* multi_cohort{nullptr};
  std::atomic_size_t* seed_cut{nullptr};
  std::size_t prompt_budget{0};
  std::size_t expected_vocab{kps::serve::borrowed::wide_mini_vocab};
  bool ready_prefix{false};
  bool mixed_gpu_frame{false};
  unsigned max_lanes{2};
  WidePrefixCohort* multi_prefix_cohort{nullptr};
  int32_t draw_budget{0};
  bool dynamic_prompt_budget{false};
  WideMultiDraftCohort* prefill_last_cohort{nullptr};
  std::shared_ptr<const kps::keel::NativeToolGrammarVocab> grammar_vocab{};
  kps::keel::NativeToolGrammarCache* grammar_cache{nullptr};
};

struct TurnExtras {
  bool ignore_eos{false};
  bool raw_completion{false};
  std::string raw_prompt;
  std::function<bool(std::string_view)> emit_reasoning{};
  std::string* reasoning_out{nullptr};
};

inline MiniWideToolResult generate_turn(
    TurnContext& ctx, MiniWideToolInput input, bool long_case, uint64_t request_id,
    const std::function<bool()>& cancelled, const std::function<bool()>& solo,
    CacheAddress placement = {}, bool park_cache = true, TurnExtras extras = {}) {
  const auto& tok = ctx.tokenizer;
  const std::size_t count = tok.tokens.size();
  require(tok.loaded && tok.encode_ready && count > 0, "native tokenizer is not ready");
  require(!ctx.expected_vocab || count == ctx.expected_vocab, "wrong vocabulary for Vellum");
  require(ctx.ink_vocab && ctx.ink_vocab->base.pieces.size() == count,
          "Inkling constraint vocabulary mismatch");

#ifdef ANNUL_WIDE_HTTP_LAB
  {
    const auto& http_extras = kps::serve::borrowed::current_wide_turn_extras();
    if (!extras.ignore_eos && !extras.raw_completion) {
      extras.ignore_eos = http_extras.ignore_eos;
      extras.raw_completion = http_extras.raw_completion;
      extras.raw_prompt = http_extras.raw_prompt;
    }
    if (!extras.emit_reasoning) extras.emit_reasoning = http_extras.emit_reasoning;
  }
#endif

  const bool raw_completion = extras.raw_completion;
  const bool ignore_eos = extras.ignore_eos;
  const bool tool_named = !raw_completion && input.tool_choice == MiniWideToolChoice::named;
  const bool tool_required =
      !raw_completion && (input.tool_choice == MiniWideToolChoice::required || tool_named);
  const bool automatic = !raw_completion && input.tool_choice == MiniWideToolChoice::automatic;
  const bool tools_allowed = tool_required || automatic;

  // 1. Render Vellum prompt deterministically (zero Jinja runtime).
  RenderedPrompt prompt;
  if (raw_completion) {
    require(!extras.raw_prompt.empty(), "raw completion requires non-empty prompt");
    prompt.tmpl(extras.raw_prompt);  // the caller renders it itself: its control tokens are real
  } else {
    VellumPromptOptions prompt_opts;
    prompt_opts.model_identity = input.model_identity;
    prompt_opts.reasoning_effort = input.reasoning_effort;
    prompt =
        render_vellum_oaicompat_prompt(input.messages_json, input.tools_json, prompt_opts);
  }

  // 2. Build shared Keel tool-call grammar owner (Inkling family) & allowed-tool set.
  std::unique_ptr<kps::keel::NativeToolGrammarOwner> constraint_owner;
  std::unordered_set<std::string> allowed_tools;
  const bool grammar_enabled = !raw_completion && kps::keel::tool_grammar_env_enabled();
  if (tools_allowed || grammar_enabled) {
    std::vector<kps::keel::ToolGrammarSpec> specs;
    if (tools_allowed) {
      const auto parsed_tools = parse_vellum_oaicompat_input({}, input.tools_json);
      require(!parsed_tools.tools.empty(), "tools_allowed requires at least one tool declaration");
      specs.reserve(parsed_tools.tools.size());
      for (const auto& t : parsed_tools.tools) {
        if (tool_named && !input.named_tool.empty() && t.name != input.named_tool) continue;
        kps::keel::ToolGrammarSpec spec;
        spec.name = t.name;
        spec.schema_json = t.parameters_json.empty() ? std::string("{}") : t.parameters_json;
        allowed_tools.insert(t.name);
        specs.push_back(std::move(spec));
      }
      require(!specs.empty(), "named tool_choice not found in offered tools");
    }
    if (grammar_enabled && (tools_allowed || input.tool_choice == MiniWideToolChoice::none)) {
      auto gv = ctx.grammar_vocab;
      if (!gv) {
        gv = kps::keel::NativeToolGrammarVocab::build(
            tok, kps::keel::ToolGrammarFamily::Inkling, count);
      }
      static kps::keel::NativeToolGrammarCache fallback_cache;
      auto* cache = ctx.grammar_cache ? ctx.grammar_cache : &fallback_cache;
      kps::keel::ToolChoicePolicy policy = kps::keel::ToolChoicePolicy::None;
      if (tool_named) policy = kps::keel::ToolChoicePolicy::Named;
      else if (tool_required) policy = kps::keel::ToolChoicePolicy::Required;
      else if (automatic) policy = kps::keel::ToolChoicePolicy::Auto;
      auto compiled = cache->get_or_compile(
          kps::keel::ToolGrammarFamily::Inkling, policy, input.named_tool, specs);
      constraint_owner = std::make_unique<kps::keel::NativeToolGrammarOwner>(
          std::move(gv), std::move(compiled));
    }
  }

  // 3. Configure clean-room Apache-2.0 CPU sampler + reasoning budget + speculative verifier.
  kps::keel::VellumSamplerParams sampler_params;
  sampler_params.temperature = input.temperature;
  sampler_params.top_p = input.top_p;
  sampler_params.top_k = input.top_k;
  sampler_params.min_p = input.min_p;
  sampler_params.seed = input.seed;
  sampler_params.grammar_first = true;
  sampler_params.min_p_before_temp = true;

  if (input.reasoning_effort == "none") {
    require(ctx.ink_vocab->content_thinking_id < count && ctx.ink_vocab->end_message_id < count,
            "missing Inkling thinking boundary tokens");
    sampler_params.reasoning_budget_tokens = 0;
    sampler_params.reasoning_single_use = true;
    sampler_params.reasoning_start_tokens = {ctx.ink_vocab->content_thinking_id};
    sampler_params.reasoning_end_tokens = {ctx.ink_vocab->end_message_id};
    sampler_params.reasoning_forced_tokens = {ctx.ink_vocab->end_message_id};
    if (!tools_allowed) {
      require(ctx.ink_vocab->content_text_id < count, "missing Inkling content_text token");
      sampler_params.reasoning_forced_tokens.push_back(ctx.ink_vocab->content_text_id);
    }
    sampler_params.forbid_thinking_reentry = automatic;
  }

  kps::keel::NativeVellumSampler sampler(
      count, sampler_params, constraint_owner.get());

  struct PrepareGuard {
    MixedTurns& t;
    bool active{false};
    PrepareGuard(MixedTurns& turns, bool on) : t(turns), active(on) {
      if (active) t.begin_prepare();
    }
    void release() {
      if (active) {
        active = false;
        t.end_prepare();
      }
    }
    ~PrepareGuard() { release(); }
  } prepare_guard{ctx.turns, ctx.dynamic_prompt_budget && ctx.multi_prefix_cohort &&
                                 ctx.mixed_gpu_frame && placement.scope != 0 && solo && !solo()};

  // 4. Native GGUF BPE v2 tokenization (ignore_merges=true for inkling2).
  const auto raw_ids = prompt.encode(tok, /*add_special=*/false);
  std::vector<int32_t> ids;
  ids.reserve(raw_ids.size());
  for (const auto id : raw_ids) {
    require(id < count, "tokenized ID out of vocabulary bounds");
    ids.push_back(static_cast<int32_t>(id));
  }
  std::size_t effective_prompt_budget = ctx.prompt_budget;
  if (ctx.dynamic_prompt_budget && ctx.prompt_budget > 0 && ctx.draw_budget > 0) {
    const std::size_t total_ctx = ctx.prompt_budget + static_cast<std::size_t>(ctx.draw_budget);
    if (static_cast<std::size_t>(input.draw_limit) >= total_ctx) {
      throw_wide_status_error(400, "max_tokens meets or exceeds admitted wide context");
    }
    effective_prompt_budget = total_ctx - static_cast<std::size_t>(input.draw_limit);
  }
  if (ids.size() <= 1) {
    throw_wide_status_error(400, "rendered prompt is too short");
  }
  if (effective_prompt_budget && ids.size() > effective_prompt_budget) {
    throw_wide_status_error(400, "rendered tool prompt exceeds the admitted wide context after decode reserve");
  }
  if (long_case) {
    require(ids.size() >= 32720, "rendered tool prompt missed the 32k benchmark floor");
  }
  for (const auto id : ids) {
    require(sampler.accept(static_cast<std::uint32_t>(id), /*apply_constraints=*/false),
            "sampler rejected prompt token");
  }
  require(!cancelled || !cancelled(), "peer closed before prefill");

  std::vector<int32_t> masked_eog_ids;
  if (ignore_eos && !tool_required) {
    for (std::size_t v = 0; v < count; ++v) {
      if (kps::keel::is_eog(tok, static_cast<std::uint64_t>(v)) &&
          tok.tokens[v] != "<|end_message|>") {
        masked_eog_ids.push_back(static_cast<int32_t>(v));
      }
    }
  }
  const auto is_masked_eog = [&](int32_t tok_id) -> bool {
    return std::find(masked_eog_ids.begin(), masked_eog_ids.end(), tok_id) != masked_eog_ids.end();
  };

  // 5. O(N) incremental streaming Inkling parser (skipped in raw /completion mode).
  VellumParseOptions parse_opts;
  parse_opts.extract_reasoning = true;
  parse_opts.tools_allowed = tools_allowed;
  parse_opts.tool_required = tool_required;
  parse_opts.parallel_tool_calls = false;
  parse_opts.allowed_tools = std::move(allowed_tools);
  VellumStreamParser parser(std::move(parse_opts));
  std::string raw_completion_text;

  using clock = std::chrono::steady_clock;
  const auto prompt_sent = clock::now();
  double prefill_s = 0.0;
  std::unique_lock wire(ctx.tape_mutex, std::defer_lock);

  bool reply_due = false;
  std::size_t cached = 0;
  const char* settle_flag = std::getenv("ANNUL_WIDE_SETTLE_AND_NEXT");
  const bool join_settle = settle_flag && std::string_view(settle_flag) == "on" && bool(solo);

  struct Progress {
    MixedTurns& turns;
    WideMultiDraftCohort* cohort{nullptr};
    bool warm{}, ready{};
    void finish_decode() {
      if (ready) {
        turns.done(warm, ready);
        ready = false;
        warm = false;
        if (cohort) cohort->notify_target_change();
      }
    }
    ~Progress() { finish_decode(); }
  } progress{ctx.turns, ctx.multi_cohort};

  bool peer_lost = false;
  std::size_t fenced_prefix = 0;
  const auto check_peer = [&](const char* phase) {
    if (cancelled && cancelled()) {
      peer_lost = true;
      throw std::runtime_error(phase);
    }
  };
  auto release = [&](bool park = false) {
    progress.finish_decode();
    if (!wire.owns_lock()) wire.lock();
    if (park) check_peer("peer closed before cache checkpoint publication");
    reply_due = false;
    empty(ctx.output, park ? Kind::park_request : Kind::done, request_id);
    (void)read_frame_from<uint8_t>(ctx.input, read_header_from(ctx.input, request_id),
                                   Kind::released, 0);
    wire.unlock();
  };

  std::vector<float> rows;
  rows.reserve(count);
  unsigned mprl_cohort_size = 0;

  try {
    wire.lock();
    check_peer("peer closed while waiting to begin prefill");
    const bool scoped_request = placement.scope != 0;
    const bool park_on_done = scoped_request && park_cache;
    if (scoped_request) {
      const auto address = encode_cache_address(placement);
      std::vector<int32_t> scoped(address.begin(), address.end());
      scoped.insert(scoped.end(), ids.begin(), ids.end());
      write(ctx.output, Kind::cache_prompt, scoped.data(), scoped.size(), request_id);
      const auto info = read_frame_or_error_from<int32_t>(
          ctx.input, read_header_from(ctx.input, request_id), Kind::cache_info, 1, reply_due);
      require(info.size() == 1 && info.front() >= 0 && std::size_t(info.front()) < ids.size(),
              "invalid private cache reuse report");
      cached = static_cast<std::size_t>(info.front());
      progress.warm = cached != 0;
    } else if (ctx.cohort) {
      const auto all = static_cast<int32_t>(ids.size());
      write(ctx.output, Kind::prefill_begin, &all, 1, request_id);
      (void)read_frame_or_error_from<uint8_t>(ctx.input, read_header_from(ctx.input, request_id),
                                              Kind::prefix_ready, 0, reply_due);
    }

    const auto read_step_reply = [&](uint64_t owner_id, bool allow_deferred_error,
                                     std::vector<float>* rows_dst = nullptr) {
      MultiDraftReply out{};
      std::vector<float>& dst = rows_dst ? *rows_dst : out.rows;
      const auto h = read_header_from(ctx.input, owner_id);
      if (h.kind == kTapeErrorKind) {
        const auto [status, msg] = read_tape_error_payload(ctx.input, h);
        if (!allow_deferred_error) {
          reply_due = false;
          throw_wide_status_error(status, msg);
        }
        out.error_status = status;
        out.error_message = msg;
        return out;
      }
      const bool sampled = h.kind == uint32_t(Kind::sampled_proposals);
      if (sampled || h.kind == uint32_t(Kind::proposals)) {
        out.proposals = read_frame_from<int32_t>(
            ctx.input, h, sampled ? Kind::sampled_proposals : Kind::proposals,
            kps::serve::borrowed::wide_max_proposals);
        require(!out.proposals.empty(), "empty verified proposal list");
        if (sampled) {
          out.proposal_q.resize(out.proposals.size());
          for (auto& q : out.proposal_q) {
            const auto wire_q = read_proposal_support_from(ctx.input, owner_id);
            q.reserve(wire_q.size());
            for (const auto& entry : wire_q) {
              require(entry.token >= 0 && std::size_t(entry.token) < count,
                      "proposal support token out of bounds");
              q.push_back(kps::keel::VellumProposalEntry{
                  static_cast<std::uint32_t>(entry.token), entry.probability});
            }
          }
        }
        const auto frame = read_header_from(ctx.input, owner_id);
        const auto extent = count * (out.proposals.size() + 1);
        if (frame.kind == uint32_t(Kind::mapped_verify_rows)) {
          require(sampled && ctx.mapped && (frame.count == 1 || frame.count == 2),
                  "unexpected mapped verify frame");
          const auto ref = read_frame_from<uint64_t>(ctx.input, frame, Kind::mapped_verify_rows, 2);
          const unsigned slot_idx = ref.size() == 2 ? static_cast<unsigned>(ref[1]) : 0u;
          const auto view = ctx.mapped.view_slot(slot_idx, owner_id, ref[0], extent);
          dst.resize(extent);
          std::memcpy(dst.data(), view.data(), view.size_bytes());
        } else {
          read_frame_into<float>(ctx.input, frame, Kind::verify_rows, extent, dst);
        }
      } else if (h.kind == uint32_t(Kind::mapped_verify_rows)) {
        require(ctx.mapped && (h.count == 1 || h.count == 2),
                "unexpected standalone mapped logits frame");
        const auto ref = read_frame_from<uint64_t>(ctx.input, h, Kind::mapped_verify_rows, 2);
        const unsigned slot_idx = ref.size() == 2 ? static_cast<unsigned>(ref[1]) : 0u;
        const auto view = ctx.mapped.view_slot(slot_idx, owner_id, ref[0], count);
        dst.resize(count);
        std::memcpy(dst.data(), view.data(), view.size_bytes());
      } else {
        read_frame_into<float>(ctx.input, h, Kind::logits, count, dst);
      }
      require(dst.size() == count * (out.proposals.size() + 1),
              "wrong verified logit row extent");
      return out;
    };

    if (scoped_request || ctx.cohort) {
      reply_due = true;
      const char* mode = std::getenv("ANNUL_WIDE_CACHE_GROWTH_WITNESS");
      const std::size_t anchor =
          park_on_done && mode && std::string_view(mode) == "1" && ids.size() > 64 &&
                  ids.size() - 64 >= cached
              ? ids.size() - 64
              : 0;
      const std::size_t compare_cut =
          park_on_done && !cached && anchor && ctx.seed_cut
              ? ctx.seed_cut->load(std::memory_order_relaxed)
              : 0;
      require(!compare_cut || compare_cut < ids.size() - 1,
              "seed cut is beyond the cold comparison prompt");

      static const bool align_return_prefill = [] {
        const auto* knob = std::getenv("ANNUL_WIDE_ALIGN_RETURN_PREFILL");
        return knob && std::string_view(knob) == "on";
      }();
      const bool large_return = scoped_request && cached && ids.size() - cached >= 2048;
      static const bool mixed_loom_batch = [] {
        const auto* knob = std::getenv("ANNUL_WIDE_MIXED_LOOM_BATCH");
        return knob && std::string_view(knob) == "on";
      }();
      static const bool paired_prefill = [] {
        const auto* knob = std::getenv("ANNUL_WIDE_PAIR_PREFILL");
        return knob && std::string_view(knob) == "on";
      }();
      static const bool pair_return_prefix = [] {
        const auto* knob = std::getenv("ANNUL_WIDE_RETURN_PAIR_PREFILL");
        return knob && std::string_view(knob) == "on";
      }();
      static const bool align_mixed_return = [] {
        const auto* knob = std::getenv("ANNUL_WIDE_ALIGN_MIXED_RETURN");
        return knob && std::string_view(knob) == "on";
      }();
      static const bool align_paired_return = [] {
        const auto* knob = std::getenv("ANNUL_WIDE_ALIGN_PAIRED_RETURN");
        return knob && std::string_view(knob) == "on";
      }();
      static const bool align_cold_tail = [] {
        const auto* knob = std::getenv("ANNUL_WIDE_ALIGN_COLD_32K_TAIL");
        return knob && std::string_view(knob) == "on";
      }();

      bool aligned_shared_seen = false;
      bool paired_prefill_seen = false;
      bool mixed_batch_seen = false;
      const bool cold_work =
          ctx.ready_prefix && scoped_request && paired_prefix_prompt(ids.size(), cached, false);
      {
      struct PrefillGuard {
        MixedTurns& t;
        WideMultiDraftCohort* last_cohort{nullptr};
        bool active;
        PrefillGuard(MixedTurns& turns, WideMultiDraftCohort* lc, bool on)
            : t(turns), last_cohort(lc), active(on) {
          if (active) t.start_prefill();
        }
        void release() {
          if (active) {
            active = false;
            t.end_prefill();
            if (last_cohort) last_cohort->notify_target_change();
          }
        }
        ~PrefillGuard() { release(); }
      } prefill_guard{ctx.turns, ctx.prefill_last_cohort, scoped_request && cached + 1 < ids.size()};
      prepare_guard.release();
      for (std::size_t offset = cached; offset + 1 < ids.size();) {
        wire.unlock();
        std::this_thread::yield();
        if (ctx.dynamic_prompt_budget && ctx.multi_prefix_cohort && ctx.mixed_gpu_frame &&
            scoped_request && solo && !solo() && ctx.turns.preparing_count() > 0 &&
            (ids.size() - offset) > 1) {
          ctx.turns.wait_for_preparing_clear(std::chrono::milliseconds(15));
        }
        if (scoped_request && !cold_work && !ctx.mixed_gpu_frame && (!cached || large_return)) {
          ctx.turns.before_prefill_chunk(large_return);
        }
        check_peer("peer closed between wide prefill chunks");
        wire.lock();
        check_peer("peer closed while waiting for a wide prefill chunk");

        using namespace kps::serve::borrowed::vellum_loom;
        const bool shared = scoped_request && solo && !solo();
        const auto band_end =
            offset < full_visit_high_begin ? full_visit_high_begin : full_visit_end;
        const bool wider_mixed = mixed_loom_batch && align_return_prefill && shared &&
                                 large_return && offset >= full_visit_low_begin &&
                                 offset % full_visit_alignment == 0 && band_end >= offset + 2048 &&
                                 ids.size() - offset > 2048 && ctx.turns.has_decoder();
        const bool prefill_pair =
            paired_prefill && shared &&
            (!ctx.turns.has_decoder() ||
             (ctx.mixed_gpu_frame && (cached || ids.size() - offset <= 4096)));
        const std::size_t chunk = shared ? ((prefill_pair || wider_mixed) ? 2048 : 1024)
                                         : (scoped_request && ctx.cohort && !offset ? 2048 : 8192);
        if (anchor && offset == anchor) {
          empty(ctx.output, Kind::prefill_seal, request_id);
          (void)read_frame_or_error_from<uint8_t>(
              ctx.input, read_header_from(ctx.input, request_id), Kind::prefix_ready, 0, reply_due);
          if (ctx.seed_cut) {
            std::size_t unset = 0;
            ctx.seed_cut->compare_exchange_strong(unset, offset, std::memory_order_relaxed);
          }
        }
        auto edge = anchor > offset ? anchor : ids.size() - 1;
        if (compare_cut > offset) edge = std::min(edge, compare_cut);

        // In mixed_gpu_frame mode, snap any unaligned return offset (e.g. 33046 -> 33152) onto
        // a 128-row boundary with one tiny prefill chunk so both multi-prefill and mixed frames
        // can coalesce immediately on warm and cold turns alike.
        if (ctx.mixed_gpu_frame && scoped_request && shared &&
            (offset % WideReadyPrefix::mixed_align) != 0 && (edge - offset) >= 256) {
          const auto align_n = std::min(
              edge - offset, static_cast<std::size_t>(WideReadyPrefix::mixed_align -
                                                      (offset % WideReadyPrefix::mixed_align)));
          write(ctx.output, Kind::prefill_more, ids.data() + offset, align_n, request_id);
          (void)read_frame_or_error_from<uint8_t>(
              ctx.input, read_header_from(ctx.input, request_id), Kind::prefix_ready, 0, reply_due);
          offset += align_n;
          fenced_prefix = offset;
          continue;
        }

        // Mixed GPU frame offer for BOTH cold and warm returning prefillers whenever a sibling
        // decoder is active, with a bounded stall guard so zero-budget configs never livelock.
        // For Inkwell when >=2 prefillers are simultaneously active, prefer packed multi-prefill
        // below instead of spinning in mixed-frame polling.
        const bool prefer_packed_multi_prefill =
            ctx.dynamic_prompt_budget && ctx.multi_prefix_cohort && ctx.mixed_gpu_frame &&
            scoped_request && shared && ctx.turns.prefill_count() >= 2 &&
            (offset % WideReadyPrefix::mixed_align) == 0 &&
            (edge - offset) >= WideReadyPrefix::mixed_align;
        if (!prefer_packed_multi_prefill && ctx.mixed_gpu_frame && scoped_request && shared &&
            (offset % WideReadyPrefix::mixed_align) == 0 && (edge - offset) >= 1024 &&
            ctx.turns.has_decoder()) {
          const auto raw_end = std::min(edge, offset + WideReadyPrefix::mixed_window);
          const auto aligned_end =
              (raw_end / WideReadyPrefix::mixed_align) * WideReadyPrefix::mixed_align;
          if (aligned_end > offset) {
            bool open_offer = false;
            bool stalled = false;
            auto last_move = std::chrono::steady_clock::now();
            while (offset < aligned_end && ctx.turns.has_decoder()) {
              const std::array<uint32_t, 2> offer{static_cast<uint32_t>(offset),
                                                  static_cast<uint32_t>(aligned_end)};
              write(ctx.output, Kind::ready_prefix_pull, offer.data(), offer.size(), request_id);
              const auto receipt = read_frame_or_error_from<uint32_t>(
                  ctx.input, read_header_from(ctx.input, request_id), Kind::ready_prefix_cursor, 1,
                  reply_due);
              require(receipt.size() == 1 && receipt[0] >= offset && receipt[0] <= aligned_end,
                      "invalid mixed ready prefix receipt");
              const bool moved = receipt[0] > offset;
              offset = fenced_prefix = receipt[0];
              open_offer = (offset < aligned_end);
              check_peer("peer closed after mixed ready prefix poll");
              if (!open_offer) break;
              if (moved) {
                last_move = std::chrono::steady_clock::now();
              } else if (std::chrono::steady_clock::now() - last_move >
                         std::chrono::milliseconds(2500)) {
                stalled = true;
                break;
              }
              wire.unlock();
              if (!moved) ctx.turns.wait_for_decoder_change(std::chrono::milliseconds(5));
              check_peer("peer closed while waiting for mixed GPU frame");
              wire.lock();
              check_peer("peer closed before mixed ready prefix poll");
            }
            if (open_offer) {
              const std::array<uint32_t, 2> close_req{static_cast<uint32_t>(offset),
                                                      static_cast<uint32_t>(offset)};
              write(ctx.output, Kind::ready_prefix_pull, close_req.data(), close_req.size(),
                    request_id);
              const auto receipt = read_frame_or_error_from<uint32_t>(
                  ctx.input, read_header_from(ctx.input, request_id), Kind::ready_prefix_cursor, 1,
                  reply_due);
              require(receipt.size() == 1 && receipt[0] >= offset && receipt[0] <= aligned_end,
                      "invalid mixed ready prefix close receipt");
              offset = fenced_prefix = receipt[0];
              check_peer("peer closed after mixed ready prefix close");
            }
            if (!stalled) continue;
          }
        }

        // Pure multi-prefill coalescing (K_p in 2..4, 2048 rows/owner up to B <= 8192 for Vellum;
        // K_p * chunk <= 2048 packed subframes such as 4x512 / 3x640 / 2x1024 AND arbitrary
        // unaligned short tails < 128 for Inkwell so simultaneous prompts never serialize!).
        const bool can_aligned_mp =
            (offset % WideReadyPrefix::mixed_align) == 0 &&
            (edge - offset) >= WideReadyPrefix::mixed_align;
        const bool can_tail_mp = ctx.dynamic_prompt_budget && (edge > offset);
        if (ctx.multi_prefix_cohort && ctx.mixed_gpu_frame && scoped_request && shared &&
            (ctx.dynamic_prompt_budget || !ctx.turns.has_decoder()) &&
            (can_aligned_mp || can_tail_mp)) {
          const unsigned active_prefillers = ctx.turns.prefill_count();
          if (active_prefillers >= 2) {
            const unsigned k_pack = std::clamp(active_prefillers, 2u, std::min(ctx.max_lanes, 4u));
            const std::size_t target_chunk =
                ctx.dynamic_prompt_budget
                    ? std::max<std::size_t>(
                          WideReadyPrefix::mixed_align,
                          ((2048u / k_pack) / WideReadyPrefix::mixed_align) *
                              WideReadyPrefix::mixed_align)
                    : 2048u;
            const std::size_t max_batch_rows = ctx.dynamic_prompt_budget ? 2048u : 8192u;
            const std::size_t mp_n =
                can_aligned_mp
                    ? std::min(target_chunk,
                               ((edge - offset) / WideReadyPrefix::mixed_align) *
                                   WideReadyPrefix::mixed_align)
                    : std::min(target_chunk, edge - offset);
            if (mp_n >= 1u) {
              check_peer("peer closed before multi-prefill rendezvous");
              const MultiPrefixSpan part{request_id, static_cast<uint32_t>(offset),
                                         static_cast<uint32_t>(mp_n)};
              wire.unlock();
              const bool joined = ctx.multi_prefix_cohort->submit_coalesced(
                  part, k_pack, std::min(ctx.max_lanes, 16u), static_cast<uint32_t>(max_batch_rows),
                  ctx.tape_mutex,
                  [&](const std::vector<MultiPrefixSpan>& spans) {
                    const bool all_aligned = std::all_of(
                        spans.begin(), spans.end(), [](const MultiPrefixSpan& s) {
                          return s.rows >= WideReadyPrefix::mixed_align &&
                                 (s.rows % WideReadyPrefix::mixed_align) == 0u &&
                                 (s.position % WideReadyPrefix::mixed_align) == 0u;
                        });
                    const auto encoded = all_aligned ? encode_multi_prefill(spans)
                                                     : encode_multi_prefill_tail(spans);
                    require(bool(encoded), "invalid multi-prefill envelope");
                    write(ctx.output, Kind::paired_prefix, encoded->data(), encoded->size(),
                          spans[0].request_id);
                    int32_t err_status = 0;
                    std::string err_msg;
                    for (const auto& s : spans) {
                      const auto hdr = read_header_from(ctx.input, s.request_id);
                      if (hdr.kind == kTapeErrorKind) {
                        auto [st, msg] = read_tape_error_payload(ctx.input, hdr);
                        if (err_status == 0) {
                          err_status = st;
                          err_msg = std::move(msg);
                        }
                      } else {
                        (void)read_frame_from<uint8_t>(ctx.input, hdr, Kind::prefix_ready, 0);
                      }
                    }
                    if (err_status != 0) throw_wide_status_error(err_status, err_msg);
                  },
                  std::chrono::milliseconds(can_aligned_mp ? 12 : 6));
              wire.lock();
              if (joined) {
                offset += mp_n;
                fenced_prefix = offset;
                check_peer("peer closed after fenced multi-prefill");
                continue;
              }
              check_peer("peer closed before ordinary prefix fallback");
              if (ctx.turns.has_decoder() && (edge - offset) >= 1024) {
                continue;
              }
            }
          }
        }

        if (cold_work && shared && ctx.turns.has_decoder()) {
          const auto end = std::min(edge, offset + WideReadyPrefix::window);
          do {
            const std::array<uint32_t, 2> offer{static_cast<uint32_t>(offset),
                                                static_cast<uint32_t>(end)};
            write(ctx.output, Kind::ready_prefix_pull, offer.data(), offer.size(), request_id);
            const auto receipt = read_frame_or_error_from<uint32_t>(
                ctx.input, read_header_from(ctx.input, request_id), Kind::ready_prefix_cursor, 1,
                reply_due);
            require(receipt.size() == 1 && receipt[0] > offset && receipt[0] <= end &&
                        receipt[0] - offset <= WideReadyPrefix::quantum,
                    "invalid ready prefix receipt");
            offset = fenced_prefix = receipt[0];
            check_peer("peer closed after fenced ready prefix");
            if (offset < end) {
              wire.unlock();
              wire.lock();
              check_peer("peer closed before ready prefix pull");
            }
          } while (offset < end);
          continue;
        }

        const bool aligned_mixed = align_return_prefill && align_mixed_return && large_return &&
                                   shared && chunk == 1024 && ctx.turns.has_decoder();
        const bool aligned_pair =
            align_return_prefill && align_paired_return && large_return && prefill_pair;
        const bool aligned_cold = align_cold_tail && scoped_request && !cached && solo && !shared &&
                                  chunk == 8192 && ids.size() >= 32768 && ids.size() <= 40960;
        const auto n =
            (aligned_mixed || aligned_pair)
                ? returned_full_prefill_rows(offset, edge, chunk, chunk)
                : (aligned_cold ||
                   (align_return_prefill && scoped_request && cached && solo && chunk == 8192))
                      ? kps::serve::borrowed::vellum_loom::returned_full_prefill_rows(offset, edge,
                                                                                      chunk)
                      : std::min(chunk, edge - offset);
        if (aligned_cold && n != std::min(chunk, edge - offset)) {
          std::cerr << "WIDE_ALIGN_COLD_TAIL request_id=" << request_id << " offset=" << offset
                    << " rows=" << n << '\n';
        }
        if ((aligned_mixed || aligned_pair) && n != std::min(chunk, edge - offset) &&
            !aligned_shared_seen) {
          aligned_shared_seen = true;
          std::cerr << (aligned_pair ? "WIDE_ALIGN_PAIRED_RETURN" : "WIDE_ALIGN_MIXED_RETURN")
                    << " request_id=" << request_id << " offset=" << offset << " rows=" << n
                    << '\n';
        }
        if (wider_mixed && n == 2048 && !mixed_batch_seen) {
          mixed_batch_seen = true;
          std::cerr << "WIDE_MIXED_LOOM_BATCH request_id=" << request_id << " rows=" << n << '\n';
        }
        if (prefill_pair && n == 2048 && !paired_prefill_seen) {
          paired_prefill_seen = true;
          std::cerr << "WIDE_PAIR_PREFILL request_id=" << request_id << " rows=" << n << '\n';
        }

        if (ctx.prefix_cohort && prefill_pair && n == paired_prefix_rows &&
            offset >= paired_prefix_rows && offset % full_visit_alignment == 0 &&
            paired_prefix_prompt(ids.size(), cached, pair_return_prefix)) {
          check_peer("peer closed before paired prefix rendezvous");
          const PairedPrefixSpan part{request_id, static_cast<uint32_t>(offset),
                                      std::span<const int32_t>(ids).subspan(offset, n)};
          wire.unlock();
          const auto joined = ctx.prefix_cohort->submit_coalesced(
              part, ctx.tape_mutex,
              [&](const auto& parts) {
                const auto encoded = encode_paired_prefix(parts);
                require(bool(encoded), "invalid paired prefix envelope");
                write(ctx.output, Kind::paired_prefix, encoded->data(), encoded->size(),
                      parts[0].request_id);
                int32_t err_status = 0;
                std::string err_msg;
                for (const auto& span : parts) {
                  const auto hdr = read_header_from(ctx.input, span.request_id);
                  if (hdr.kind == kTapeErrorKind) {
                    auto [st, msg] = read_tape_error_payload(ctx.input, hdr);
                    if (err_status == 0) {
                      err_status = st;
                      err_msg = std::move(msg);
                    }
                  } else {
                    (void)read_frame_from<uint8_t>(ctx.input, hdr, Kind::prefix_ready, 0);
                  }
                }
                if (err_status != 0) throw_wide_status_error(err_status, err_msg);
                return std::array<bool, 2>{true, true};
              },
              std::chrono::milliseconds(ctx.max_lanes > 2 ? 12 : 4));
          wire.lock();
          if (joined && *joined) {
            offset += n;
            fenced_prefix = offset;
            check_peer("peer closed after fenced paired prefix");
            continue;
          }
          check_peer("peer closed before ordinary prefix fallback");
          if (ctx.mixed_gpu_frame && !cached && (ids.size() - offset > 4096) &&
              ctx.turns.has_decoder()) {
            continue;
          }
        }

        write(ctx.output, Kind::prefill_more, ids.data() + offset, n, request_id);
        (void)read_frame_or_error_from<uint8_t>(ctx.input, read_header_from(ctx.input, request_id),
                                                Kind::prefix_ready, 0, reply_due);
        offset += n;
        fenced_prefix = offset;
      }
      check_peer("peer closed before final prefill row");
      const bool coalesce_last =
          ctx.prefill_last_cohort && ctx.dynamic_prompt_budget && ctx.mixed_gpu_frame &&
          scoped_request && solo && !solo() && ctx.turns.prefill_count() >= 2;
      if (coalesce_last) {
        reply_due = false;
        wire.unlock();
        auto reply = ctx.prefill_last_cohort->submit_coalesced_live(
            MultiDraftPacket{request_id,
                             CohortToken{request_id, ids.back(),
                                         static_cast<uint32_t>(ids.size() - 1)},
                             &rows},
            [&] { return ctx.turns.prefill_count(); }, ctx.max_lanes, ctx.tape_mutex,
            [&](const std::vector<MultiDraftPacket>& packets) {
              std::vector<MultiDraftReply> batch_out;
              batch_out.reserve(packets.size());
              if (packets.size() >= 2) {
                std::vector<MultiPrefixSpan> spans;
                spans.reserve(packets.size());
                for (const auto& p : packets) {
                  spans.push_back(MultiPrefixSpan{p.request_id, p.wire.reserved, 1u});
                }
                const auto encoded = encode_multi_prefill_last(spans);
                require(bool(encoded), "invalid multi-prefill-last envelope");
                write(ctx.output, Kind::paired_prefix, encoded->data(), encoded->size(),
                      packets.front().request_id);
                for (const auto& p : packets) {
                  auto r = read_step_reply(p.request_id, /*allow_deferred_error=*/true, p.rows_dst);
                  r.cohort_size = static_cast<unsigned>(packets.size());
                  batch_out.push_back(std::move(r));
                }
              } else {
                write(ctx.output, Kind::prefill_last, &packets[0].wire.token, 1,
                      packets[0].request_id);
                auto r = read_step_reply(packets[0].request_id, /*allow_deferred_error=*/true,
                                         packets[0].rows_dst);
                r.cohort_size = 1u;
                batch_out.push_back(std::move(r));
              }
              return batch_out;
            },
            std::chrono::milliseconds(6), std::chrono::milliseconds(3));
        prefill_guard.release();
        if (reply.error_status != 0) {
          reply_due = false;
          throw_wide_status_error(reply.error_status, reply.error_message);
        }
        mprl_cohort_size = reply.cohort_size;
        reply_due = true;
      } else {
        prefill_guard.release();
        reply_due = false;
        write(ctx.output, Kind::prefill_last, &ids.back(), 1, request_id);
      }
      }
    } else {
      prepare_guard.release();
      write(ctx.output, Kind::prompt, ids.data(), ids.size(), request_id);
    }

    const auto emit_delta = [&](std::string_view delta) {
      if (!input.emit_text || delta.empty()) return;
      if (!input.emit_text(delta)) {
        peer_lost = true;
        throw std::runtime_error("peer closed during text delivery");
      }
    };
    const auto emit_reasoning_delta = [&](std::string_view delta) {
      if (!extras.emit_reasoning || delta.empty()) return;
      if (!extras.emit_reasoning(delta)) {
        peer_lost = true;
        throw std::runtime_error("peer closed during reasoning delivery");
      }
    };

    std::vector<int32_t> proposals;
    std::vector<std::vector<kps::keel::VellumProposalEntry>> proposal_q;
    std::size_t row_index = 0, proposed = 0, accepted = 0;
    uint64_t token_fold = 14695981039346656037ULL;
    DecodeTime sample_time;

    std::vector<float> masked_logits_buf;
    for (int step = 0; step < input.draw_limit; ++step) {
      if (rows.empty()) {
        auto step_reply = read_step_reply(request_id, /*allow_deferred_error=*/false, &rows);
        proposals = std::move(step_reply.proposals);
        proposal_q = std::move(step_reply.proposal_q);
        proposed += proposals.size();
        reply_due = true;
        wire.unlock();
      }
      check_peer("peer closed during generation");
      if (step == 0) {
        ctx.turns.start_decode(progress.warm);
        progress.ready = true;
        prefill_s = std::chrono::duration<double>(clock::now() - prompt_sent).count();
        std::cerr << "WIDE_FIRST_LOGITS prompt_tokens=" << ids.size()
                  << " prompt_to_logits_s=" << prefill_s << '\n';
      }

      const float* raw_logits = rows.data() + row_index * count;
      const float* logits = raw_logits;
      if (!masked_eog_ids.empty()) {
        masked_logits_buf.assign(raw_logits, raw_logits + count);
        for (int32_t eog_id : masked_eog_ids) {
          masked_logits_buf[static_cast<std::size_t>(eog_id)] =
              -std::numeric_limits<float>::infinity();
        }
        logits = masked_logits_buf.data();
      }
      const bool proposal_row = row_index < proposals.size();
      bool matched = false;
      const bool proposed_masked_eog = proposal_row && is_masked_eog(proposals[row_index]);
      const bool sampled_row =
          proposal_row && !proposed_masked_eog && !proposal_q.empty() && input.temperature > 0.f;
      int32_t id = 0;
      {
        DecodeTime::Scope measured(sample_time);
        if (sampled_row) {
          require(proposals[row_index] >= 0 && std::size_t(proposals[row_index]) < count,
                  "proposed token out of vocabulary range");
          const auto vr = sampler.verify_draft(
              logits, count, static_cast<std::uint32_t>(proposals[row_index]),
              proposal_q[row_index]);
          id = static_cast<int32_t>(vr.token);
          matched = vr.accepted;
        } else {
          id = static_cast<int32_t>(sampler.sample_logits(logits, count));
          if (proposal_row && !proposed_masked_eog) matched = (id == proposals[row_index]);
        }
      }

      token_fold = (token_fold ^ static_cast<uint32_t>(id)) * 1099511628211ULL;
      require(sampler.accept(static_cast<std::uint32_t>(id), /*apply_constraints=*/true),
              "native sampler/constraint rejected sampled token");
      ctx.turns.decoded(progress.warm);

      const std::string piece =
          kps::keel::token_to_piece(tok, static_cast<std::uint64_t>(id), /*special=*/true);
      const bool eog = kps::keel::is_eog(tok, static_cast<std::uint64_t>(id));
      const bool stopping = !ignore_eos && (piece != "<|end_message|>") && eog;

      if (raw_completion) {
        if (!stopping) {
          const std::string text_piece =
              kps::keel::token_to_piece(tok, static_cast<std::uint64_t>(id), /*special=*/false);
          raw_completion_text += text_piece;
          emit_delta(text_piece);
        }
        if (stopping || step + 1 == input.draw_limit) {
          const auto elapsed = std::chrono::duration<double>(clock::now() - prompt_sent).count();
#ifdef ANNUL_WIDE_HTTP_LAB
          const uint64_t acc_total = accepted + static_cast<uint64_t>(matched ? 1u : 0u);
          kps::serve::borrowed::record_wide_turn_timings(
              proposed, acc_total, (elapsed > prefill_s) ? (elapsed - prefill_s) : 0.0);
#endif
          release(scoped_request && park_cache);
          return {{}, ids.size(), step + 1, prefill_s, elapsed, cached, {},
                  raw_completion_text, stopping ? "stop" : "length"};
        }
        require(step + 1 < input.draw_limit, "model did not complete within the draw limit");
        if (matched) {
          ++accepted;
          ++row_index;
          continue;
        }
      } else {
        require(parser.feed(piece), "Inkling stream parser refused model output");

        if (tools_allowed && (piece == "<|end_message|>" || eog)) {
          if (!parser.tool_calls().empty()) {
            require(parser.tool_calls().size() == 1, "parallel tool calls are unsupported");
            const auto& call = parser.tool_calls().front();
            require(input.accepts_arguments(call.name, call.arguments_json),
                    "model tool arguments did not satisfy the admitted schema");
            if (extras.reasoning_out) *extras.reasoning_out = parser.reasoning_content();
            const auto first_tool_s =
                std::chrono::duration<double>(clock::now() - prompt_sent).count();
#ifdef ANNUL_WIDE_HTTP_LAB
            const uint64_t acc_total = accepted + static_cast<uint64_t>(matched ? 1u : 0u);
            kps::serve::borrowed::record_wide_turn_timings(
                proposed, acc_total,
                (first_tool_s > prefill_s) ? (first_tool_s - prefill_s) : 0.0,
                parser.reasoning_content());
#endif
            release(scoped_request && park_cache);
            std::cerr << "WIDE_REAL_TOOL_PASS name=" << call.name << " request_id=" << request_id
                      << " prompt_tokens=" << ids.size() << " sampled_tokens=" << step + 1
                      << " prompt_to_logits_s=" << prefill_s << " prompt_to_tool_s=" << first_tool_s
                      << " proposed=" << proposed << " accepted=" << accepted
                      << " token_fold=" << token_fold << '\n';
            if (DecodeTime::enabled()) {
              std::cerr << "WIDE_SAMPLER_COST request_id=" << request_id
                        << " calls=" << sample_time.calls
                        << " sample_ms=" << sample_time.total.count() << '\n';
            }
            return {call.arguments_json, ids.size(), step + 1, prefill_s, first_tool_s, cached,
                    call.name};
          }
        }

        if (!tool_required) {
          if (stopping || step + 1 == input.draw_limit) {
            require(parser.finish(!stopping), "Inkling stream parser failed at turn end");
            if (parser.content().empty() && !input.reasoning_effort.empty()) {
              std::cerr << "WIDE_NO_VISIBLE_END request_id=" << request_id
                        << " sampled=" << step + 1
                        << " reasoning_bytes=" << parser.reasoning_content().size()
                        << " ended=" << stopping << '\n';
            }
            require(parser.tool_calls().empty() &&
                        (!stopping || !parser.content().empty() ||
                         !parser.reasoning_content().empty()),
                    "model stopped without a visible text completion");
            emit_reasoning_delta(parser.take_reasoning_delta());
            emit_delta(parser.take_content_delta());
            if (extras.reasoning_out) *extras.reasoning_out = parser.reasoning_content();
            const auto elapsed = std::chrono::duration<double>(clock::now() - prompt_sent).count();
#ifdef ANNUL_WIDE_HTTP_LAB
            const uint64_t acc_total = accepted + static_cast<uint64_t>(matched ? 1u : 0u);
            kps::serve::borrowed::record_wide_turn_timings(
                proposed, acc_total, (elapsed > prefill_s) ? (elapsed - prefill_s) : 0.0,
                parser.reasoning_content());
#endif
            if (DecodeTime::enabled()) {
              std::fprintf(stderr, "WIDE_TEXT_DRAFT request_id=%llu proposed=%zu accepted=%zu fold=%llu\n",
                           static_cast<unsigned long long>(request_id), proposed,
                           accepted + std::size_t(matched),
                           static_cast<unsigned long long>(token_fold));
            }
            release(scoped_request && park_cache);
            return {{}, ids.size(), step + 1, prefill_s, elapsed, cached, {},
                    parser.content(), stopping ? "stop" : "length"};
          }
          if (parser.tool_calls().empty()) {
            emit_reasoning_delta(parser.take_reasoning_delta());
          }
          if (input.emit_text && (!automatic || parser.in_text_block()) &&
              parser.tool_calls().empty()) {
            emit_delta(parser.take_content_delta());
          }
        }

        if (tool_required) require(!eog, "model stopped before a valid tool call");
        require(step + 1 < input.draw_limit, "model did not complete within the draw limit");
        if (matched) {
          ++accepted;
          ++row_index;
          continue;
        }
      }

      const bool plain = solo && !solo();
      static const bool mixed_draft = [] {
        const auto* flag = std::getenv("ANNUL_WIDE_DSPARK_MIXED");
        return flag && std::string_view(flag) == "on";
      }();
      const unsigned active_decoders =
          std::max(ctx.turns.decoder_count(), (step == 0) ? mprl_cohort_size : 0u);
      const bool use_multi_cohort =
          ctx.multi_cohort && ctx.mixed_gpu_frame && plain && scoped_request &&
          active_decoders >= 2;

      if (use_multi_cohort && (join_settle || proposals.empty())) {
        check_peer("peer closed before multi_draft");
        const uint32_t pending_keep =
            (join_settle && !proposals.empty()) ? static_cast<uint32_t>(row_index + 1) : 0u;
        rows.clear();
        proposals.clear();
        proposal_q.clear();
        row_index = 0;
        reply_due = false;
        auto reply = ctx.multi_cohort->submit_coalesced_live(
            MultiDraftPacket{request_id, CohortToken{request_id, id, pending_keep}, &rows},
            [&] { return std::max(ctx.turns.decoder_count(), (step == 0) ? mprl_cohort_size : 0u); },
            ctx.max_lanes, ctx.tape_mutex,
            [&](const std::vector<MultiDraftPacket>& packets) {
              std::vector<MultiDraftReply> batch_out;
              batch_out.reserve(packets.size());
              if (packets.size() >= 2) {
                std::vector<CohortToken> wire_tokens;
                wire_tokens.reserve(packets.size());
                for (const auto& p : packets) wire_tokens.push_back(p.wire);
                write(ctx.output, Kind::multi_draft, wire_tokens.data(), wire_tokens.size(),
                      wire_tokens.front().request_id);
                for (const auto& p : packets) {
                  batch_out.push_back(
                      read_step_reply(p.request_id, /*allow_deferred_error=*/true, p.rows_dst));
                }
              } else {
                const auto& w = packets[0].wire;
                if (w.reserved > 0u) {
                  const std::array<int32_t, 2> settle_frame{static_cast<int32_t>(w.reserved),
                                                            w.token};
                  write(ctx.output, Kind::settle_token, settle_frame.data(), settle_frame.size(),
                        w.request_id);
                } else {
                  write(ctx.output, Kind::token, &w.token, 1, w.request_id);
                }
                batch_out.push_back(read_step_reply(w.request_id, /*allow_deferred_error=*/true,
                                                    packets[0].rows_dst));
              }
              return batch_out;
            },
            std::chrono::milliseconds(8),
            std::chrono::milliseconds(join_settle ? 8 : 0));
        if (reply.error_status != 0) {
          reply_due = false;
          throw_wide_status_error(reply.error_status, reply.error_message);
        }
        proposals = std::move(reply.proposals);
        proposal_q = std::move(reply.proposal_q);
        proposed += proposals.size();
        reply_due = true;
        continue;
      }

      wire.lock();
      const bool solo_or_mixed_settle =
          (solo && solo()) ||
          (ctx.mixed_gpu_frame && scoped_request && active_decoders < 2 &&
           (ctx.dynamic_prompt_budget || mixed_draft));
      if (join_settle && !proposals.empty() && solo_or_mixed_settle) {
        check_peer("peer closed before speculative settlement");
        const std::array<int32_t, 2> frame{static_cast<int32_t>(row_index + 1), id};
        write(ctx.output, Kind::settle_token, frame.data(), frame.size(), request_id);
        rows.clear();
        proposals.clear();
        proposal_q.clear();
        row_index = 0;
        reply_due = false;
        continue;
      }
      if (!proposals.empty()) {
        const int32_t keep = static_cast<int32_t>(row_index + 1);
        reply_due = false;
        write(ctx.output, Kind::keep, &keep, 1, request_id);
        (void)read_frame_or_error_from<uint8_t>(
            ctx.input, read_header_from(ctx.input, request_id), Kind::settled, 0, reply_due);
      }
      rows.clear();
      proposals.clear();
      proposal_q.clear();
      row_index = 0;
      reply_due = false;

      const bool two_decoders = plain && active_decoders >= 2;

      if (use_multi_cohort) {
        wire.unlock();
        auto reply = ctx.multi_cohort->submit_coalesced_live(
            MultiDraftPacket{request_id, CohortToken{request_id, id, 0}, &rows},
            [&] { return std::max(ctx.turns.decoder_count(), (step == 0) ? mprl_cohort_size : 0u); },
            ctx.max_lanes, ctx.tape_mutex,
            [&](const std::vector<MultiDraftPacket>& packets) {
              std::vector<MultiDraftReply> batch_out;
              batch_out.reserve(packets.size());
              if (packets.size() >= 2) {
                std::vector<CohortToken> wire_tokens;
                wire_tokens.reserve(packets.size());
                for (const auto& p : packets) wire_tokens.push_back(p.wire);
                write(ctx.output, Kind::multi_draft, wire_tokens.data(), wire_tokens.size(),
                      wire_tokens.front().request_id);
                for (const auto& p : packets) {
                  batch_out.push_back(
                      read_step_reply(p.request_id, /*allow_deferred_error=*/true, p.rows_dst));
                }
              } else {
                const auto& w = packets[0].wire;
                write(ctx.output, Kind::token, &w.token, 1, w.request_id);
                batch_out.push_back(read_step_reply(w.request_id, /*allow_deferred_error=*/true,
                                                    packets[0].rows_dst));
              }
              return batch_out;
            },
            std::chrono::milliseconds(8), std::chrono::milliseconds(8));
        if (reply.error_status != 0) {
          reply_due = false;
          throw_wide_status_error(reply.error_status, reply.error_message);
        }
        proposals = std::move(reply.proposals);
        proposal_q = std::move(reply.proposal_q);
        proposed += proposals.size();
        reply_due = true;
        continue;
      }

      if (ctx.cohort && two_decoders) {
        wire.unlock();
        auto batch_row = ctx.cohort->submit({request_id, id, 0}, [&](const auto& tokens) {
          std::lock_guard lock(ctx.tape_mutex);
          write(ctx.output, Kind::cohort, tokens.data(), tokens.size(),
                tokens.front().request_id);
          std::array<std::vector<float>, 2> result;
          int32_t err_status = 0;
          std::string err_msg;
          for (std::size_t i = 0; i < tokens.size(); ++i) {
            const auto hdr = read_header_from(ctx.input, tokens[i].request_id);
            if (hdr.kind == kTapeErrorKind) {
              auto [st, msg] = read_tape_error_payload(ctx.input, hdr);
              if (err_status == 0) {
                err_status = st;
                err_msg = std::move(msg);
              }
            } else {
              result[i] = read_frame_from<float>(ctx.input, hdr, Kind::logits, count);
              require(result[i].size() == count, "missing cohort row");
            }
          }
          if (err_status != 0) throw_wide_status_error(err_status, err_msg);
          return result;
        });
        if (batch_row) {
          rows = std::move(*batch_row);
          reply_due = true;
          continue;
        }
        wire.lock();
      }

      const bool allow_mixed_spec = mixed_draft || (ctx.mixed_gpu_frame && ctx.dynamic_prompt_budget);
      const bool direct = plain && (!allow_mixed_spec || !scoped_request || two_decoders);
      write(ctx.output, direct ? Kind::plain_token : Kind::token, &id, 1, request_id);
    }
    throw std::runtime_error("model did not produce a valid tool within the draw limit");
  } catch (const WideTapeError&) {
    throw;
#ifdef ANNUL_WIDE_HTTP_LAB
  } catch (const kps::serve::borrowed::WideHttpStatusError&) {
    throw;
#endif
  } catch (...) {
    if (reply_due) {
      release();
      if (peer_lost) {
        std::cerr << "WIDE_HTTP_CANCEL_FENCED request_id=" << request_id
                  << " fenced_prefix=" << fenced_prefix << '\n';
      }
    }
    throw;
  }
}

#ifdef ANNUL_WIDE_SIGNED_SCOPE
inline std::shared_ptr<kps::serve::VellumHopVerifier> load_hop_verifier_from_fd(
    std::string audience, std::string kid, int fd) {
  require(fd >= 3, "invalid inherited signed descriptor");
  struct CredentialGuard {
    int fd;
    std::array<unsigned char, 129> bytes{};
    ~CredentialGuard() {
      OPENSSL_cleanse(bytes.data(), bytes.size());
      ::close(fd);
    }
  } guard{fd};

  std::size_t used = 0;
  while (used < guard.bytes.size()) {
    pollfd pending{guard.fd, POLLIN, 0};
    if (::poll(&pending, 1, 1000) <= 0) break;
    const auto n = ::read(guard.fd, guard.bytes.data() + used, guard.bytes.size() - used);
    if (n == 0 && used >= 32 && used <= 128) {
      std::vector<kps::serve::VellumHopKey> keys;
      keys.reserve(1);
      keys.push_back({std::move(kid), {guard.bytes.data(), guard.bytes.data() + used}});
      try {
        return std::make_shared<kps::serve::VellumHopVerifier>(std::move(audience),
                                                               std::move(keys));
      } catch (...) {
        for (auto& key : keys) OPENSSL_cleanse(key.secret.data(), key.secret.size());
        throw;
      }
    }
    if (n <= 0) break;
    used += static_cast<std::size_t>(n);
  }
  throw std::invalid_argument("signed credential descriptor must supply 32..128 bytes and close");
}
#endif

}  // namespace kps::serve::vellum_peer

#ifndef ANNUL_VELLUM_PEER_NO_MAIN
int main(int argc, char** argv) try {
  if (kps::keel::said_version(argc, argv, "annul_vellum_peer")) return 0;
  using namespace kps::serve::vellum_peer;

  const bool multi = argc == 6 && std::string_view(argv[3]) == "--http-two";
  const bool dual_cache = argc == 7 && std::string_view(argv[3]) == "--http-cache-two";
  const bool shared_slot_cache =
      argc == 7 && std::string_view(argv[3]) == "--http-cache-shared-slot";
  const bool cache = dual_cache || shared_slot_cache ||
                     (argc == 7 && std::string_view(argv[3]) == "--http-cache");
  const bool managed = (argc == 10 || argc == 11) && std::string_view(argv[3]) == "--http-managed";
  MappedVerifyRows mapped(false);
  require(!mapped || managed, "mapped verify rows require managed mode");
  const bool signed_cache =
      managed || ((argc == 9 || argc == 10) && std::string_view(argv[3]) == "--http-signed-cache");

  unsigned signed_lanes = 1;
  if (signed_cache && argc >= 10) {
    const std::string count_text = argv[9];
    std::size_t end = 0;
    const auto value = std::stoul(count_text, &end);
    const std::string_view model_arg = (managed && argc >= 6) ? std::string_view(argv[5]) : std::string_view{};
    const bool is_inkwell_model =
        model_arg.starts_with("inkwell-");
    const auto limit =
        managed ? (is_inkwell_model ? managed_lane_ceiling : managed_lane_limit()) : 3u;
    require(end == count_text.size() && value >= 1u && value <= limit,
            "invalid signed wide lane count");
    signed_lanes = static_cast<unsigned>(value);
  }
  const auto lanes = signed_cache ? signed_lanes : (multi || dual_cache ? 2u : 1u);
#ifndef ANNUL_WIDE_SIGNED_SCOPE
  require(!signed_cache, "signed wide mode was not built");
#endif
  const bool http =
      signed_cache || cache || multi || (argc == 5 && std::string_view(argv[3]) == "--http-once");
  require(argc == 3 || argc == 4 || http,
          "usage: annul_vellum_peer MODEL.gguf TEMPLATE.jinja "
          "[FIXTURE.json | --http-once PORT | --http-two PORT LIMIT | "
          "--http-managed PORT MODEL AUD KID FD LANES [BIND_HOST]]");
#ifndef ANNUL_WIDE_HTTP_LAB
  require(!http, "HTTP mode was not built");
#endif

  auto output = binary_output();

  // Load vocab-only GGUF directly via native Keel BPE v2 (zero llama/ggml/Vulkan).
  const auto tokenizer = kps::keel::load_tokenizer_from_gguf(argv[1]);
  require(tokenizer.loaded && tokenizer.encode_ready, "cannot load native GGUF tokenizer");
  require(tokenizer.tokens.size() == kps::serve::borrowed::wide_mini_vocab,
          "wrong vocabulary for Vellum");
  const auto ink_vocab = std::make_shared<const kps::keel::NativeInklingVocabulary>(
      kps::keel::build_inkling_constraint_vocabulary(tokenizer));
  const auto grammar_vocab = kps::keel::NativeToolGrammarVocab::build(
      tokenizer, kps::keel::ToolGrammarFamily::Inkling);
  kps::keel::NativeToolGrammarCache grammar_cache;

  // Read the CLI template path if supplied (rendering is 100% native; /props exposes content + SHA-256).
  std::string template_text;
  std::string template_sha256;
  if (std::string_view(argv[2]) != "-") {
    std::ifstream source(argv[2], std::ios::binary | std::ios::ate);
    require(bool(source), "cannot open Vellum template path");
    const auto sz = static_cast<std::size_t>(source.tellg());
    source.seekg(0);
    template_text.resize(sz);
    if (sz > 0) source.read(template_text.data(), static_cast<std::streamsize>(sz));
#ifdef ANNUL_WIDE_SIGNED_SCOPE
    std::array<unsigned char, EVP_MAX_MD_SIZE> digest{};
    unsigned int digest_len = 0;
    if (EVP_Digest(template_text.data(), template_text.size(), digest.data(), &digest_len,
                   EVP_sha256(), nullptr) == 1 &&
        digest_len == 32u) {
      std::ostringstream hex;
      hex << std::hex << std::setfill('0');
      for (unsigned int i = 0; i < digest_len; ++i) {
        hex << std::setw(2) << static_cast<unsigned>(digest[i]);
      }
      template_sha256 = hex.str();
    }
#endif
  }

  FairTape tape_mutex;
  WideDecodePair cohort;
  WideMultiDraftCohort multi_cohort;
  WideMultiDraftCohort prefill_last_cohort;
  WidePrefixPair prefix_cohort;
  WidePrefixCohort multi_prefix_cohort;
  const char* pair_flag = std::getenv("ANNUL_WIDE_MIXA_PAIRED_GPU_PREFILL");
  const bool run_prefix_pair =
      managed && signed_cache && lanes >= 2 && pair_flag && std::string_view(pair_flag) == "on";
  MixedTurns turns;
  const bool ready_prefix = ready_prefix_requested();
  const bool mixed_gpu_frame = mixed_gpu_frame_requested();
  require(!(ready_prefix && mixed_gpu_frame),
          "ready prefix and mixed GPU frame are mutually exclusive");
  require(!ready_prefix || (managed && signed_cache && lanes == 2),
          "ready prefix requires signed managed two-lane mode");
  require(!mixed_gpu_frame || (managed && signed_cache && lanes >= 1 && lanes <= managed_lane_ceiling),
          "mixed GPU frame requires signed managed multi-lane mode");

  std::size_t prompt_budget = 0;
  int draw_budget = tool_draw_limit;
  if (signed_cache) {
    const unsigned expected_words =
        managed ? ((ready_prefix || mixed_gpu_frame) ? 4u : 3u) : (signed_lanes > 1 ? 2u : 1u);
    const auto ready = read_frame_from<int32_t>(stdin, read_header_from(stdin), Kind::ready,
                                                expected_words);
    require(ready.size() == expected_words && ready.front() > 1 &&
                (expected_words == 1 || ready[1] == static_cast<int32_t>(signed_lanes)),
            "missing matching admitted wide prompt budget and lanes");
    if (managed) {
      require(ready[2] > 0 && ready[2] <= managed_draw_limit_max, "invalid executor draw budget");
      require(!ready_prefix || ready[3] == ready_prefix_version,
              "executor ready prefix capability mismatch");
      require(!mixed_gpu_frame || ready[3] == mixed_gpu_frame_version,
              "executor mixed GPU frame capability mismatch");
      draw_budget = ready[2];
    }
    prompt_budget = static_cast<std::size_t>(ready.front());
    std::cerr << "WIDE_ADMITTED_PROMPT_BUDGET tokens=" << prompt_budget << '\n';
  } else {
    (void)read_frame_from<uint8_t>(stdin, read_header_from(stdin), Kind::ready, 0);
  }

#ifdef ANNUL_WIDE_HTTP_LAB
  if (http) {
    const std::string port_text = argv[4];
    std::size_t end = 0;
    const auto port = std::stoul(port_text, &end);
    require(end == port_text.size() && port > 0 && port <= 65535, "invalid loopback port");
    unsigned limit = managed ? 0 : 1;
    if (!managed && (multi || cache || signed_cache)) {
      const std::string count_text = argv[5];
      const auto value = std::stoul(count_text, &end);
      require(end == count_text.size() && value >= 2 && value <= 8, "invalid request limit");
      limit = static_cast<unsigned>(value);
    }
    std::string capability;
    if (cache) {
      std::ifstream file(argv[6], std::ios::binary);
      std::array<char, 129> bytes{};
      file.read(bytes.data(), bytes.size());
      const auto size = (dual_cache || shared_slot_cache) ? 128 : 64;
      require(file.eof() && file.gcount() == size, "invalid cache capability file");
      capability.assign(bytes.data(), size);
      require(size == 64 || std::string_view(capability).substr(0, 64) !=
                                std::string_view(capability).substr(64),
              "cache scopes must be distinct");
      require(capability.find_first_not_of("0123456789abcdef") == std::string::npos,
              "invalid cache capability encoding");
    }
    std::shared_ptr<kps::serve::VellumHopVerifier> signed_scope;
#ifdef ANNUL_WIDE_SIGNED_SCOPE
    if (signed_cache) {
      const std::string fd_text = argv[8];
      const auto fd = std::stoul(fd_text, &end);
      require(end == fd_text.size() && fd >= 3 &&
                  fd <= static_cast<unsigned long>(std::numeric_limits<int>::max()),
              "invalid inherited signed descriptor");
      signed_scope = load_hop_verifier_from_fd(argv[6], argv[7], static_cast<int>(fd));
    }
#endif
    std::atomic_size_t seed_cut{};
    const auto* match_cut = std::getenv("ANNUL_WIDE_CACHE_MATCH_PREFILL_CUT");
    const bool match_seed = signed_cache && match_cut && std::string_view(match_cut) == "seed";

    const bool is_inkwell_seat =
        managed && argc >= 6 && std::string_view(argv[5]).starts_with("inkwell-");
    TurnContext turn_ctx{
        tokenizer,
        ink_vocab,
        stdin,
        output.get(),
        tape_mutex,
        mapped,
        turns,
        lanes > 1 ? &cohort : nullptr,
        run_prefix_pair ? &prefix_cohort : nullptr,
        (mixed_gpu_frame && lanes >= 2) ? &multi_cohort : nullptr,
        match_seed ? &seed_cut : nullptr,
        prompt_budget,
        kps::serve::borrowed::wide_mini_vocab,
        ready_prefix,
        mixed_gpu_frame,
        lanes,
        (mixed_gpu_frame && run_prefix_pair && lanes >= 2) ? &multi_prefix_cohort : nullptr,
        static_cast<int32_t>(draw_budget),
        managed && (is_inkwell_seat || (prompt_budget + static_cast<std::size_t>(draw_budget) == 499968u)),
        (mixed_gpu_frame && lanes >= 2) ? &prefill_last_cohort : nullptr,
        grammar_vocab,
        &grammar_cache,
    };

    const char* dspark_flag = std::getenv("ANNUL_WIDE_DSPARK_SAMPLED");
    kps::serve::borrowed::WideSeatProps seat_props{};
    seat_props.n_ctx = static_cast<int32_t>(prompt_budget + static_cast<std::size_t>(draw_budget));
    seat_props.n_vocab = static_cast<int32_t>(tokenizer.tokens.size());
    seat_props.model_path = argv[1];
    seat_props.chat_template = template_text;
    seat_props.chat_template_sha256 = template_sha256;
    seat_props.speculative = (dspark_flag && std::string_view(dspark_flag) == "on");
    seat_props.tokenize = [&tokenizer](std::string_view text, bool add_special) {
      const auto raw =
          kps::keel::tokenize(tokenizer, std::string(text), add_special, /*parse_special=*/true);
      std::vector<int32_t> out;
      out.reserve(raw.size());
      for (const auto id : raw) out.push_back(static_cast<int32_t>(id));
      return out;
    };
    kps::serve::borrowed::set_wide_seat_props(std::move(seat_props));

    const auto result = kps::serve::borrowed::serve_mini_wide_tool_lab(
        static_cast<unsigned>(port), lanes, limit,
        [&](MiniWideToolInput body, uint64_t id, WideCachePlacement placement,
            const std::function<bool()>& cancelled, const std::function<bool()>& solo) {
          const CacheAddress address{placement.lane, placement.scope};
          return generate_turn(turn_ctx, std::move(body), false, id, cancelled, solo, address,
                               placement.park);
        },
        capability, std::move(signed_scope), managed ? argv[5] : "", draw_budget,
        managed && argc == 11 ? argv[10] : "127.0.0.1");
    if (multi || cache || signed_cache) {
      empty(output.get(), Kind::shutdown);
      (void)read_frame_from<uint8_t>(stdin, read_header_from(stdin), Kind::closed, 0);
    }
    return result;
  }
#endif

  std::string content =
      "Use read_file to read example.txt. Set path to example.txt. Use the tool now.";
  if (argc == 4) {
    std::ifstream input(argv[3], std::ios::binary | std::ios::ate);
    require(bool(input) && input.tellg() > 0 && input.tellg() <= 512 * 1024,
            "fixture missing or exceeds its byte bound");
    const auto sz = static_cast<std::size_t>(input.tellg());
    input.seekg(0);
    std::string raw(sz, '\0');
    input.read(raw.data(), static_cast<std::streamsize>(sz));
    const auto fields = kps::keel::native_json_wire::object(raw);
    require(fields.count("content") == 1, "fixture missing content field");
    content = kps::keel::native_json_wire::string(fields.at("content"));
  }

  const std::string messages_json =
      "[{\"role\":\"user\",\"content\":" + kps::serve::detail::json_quote_utf8(content) + "}]";
  const std::string tools_json =
      "[{\"type\":\"function\",\"function\":{\"name\":\"read_file\",\"description\":" +
      kps::serve::detail::json_quote_utf8(kps::serve::borrowed::mini_wide_tool_description) +
      ",\"parameters\":" + std::string(kps::serve::borrowed::mini_wide_tool_schema) + "}}]";

  MiniWideToolInput fixture{
      messages_json,
      tools_json,
      MiniWideToolChoice::required,
      [](const std::string& name, const std::string& args) {
        if (name != "read_file") return false;
        try {
          const auto fields = kps::keel::native_json_wire::object(args);
          return fields.size() == 1 && fields.count("path") &&
                 kps::keel::native_json_wire::string(fields.at("path")) == "example.txt";
        } catch (...) {
          return false;
        }
      },
  };

  TurnContext turn_ctx{
      tokenizer,
      ink_vocab,
      stdin,
      output.get(),
      tape_mutex,
      mapped,
      turns,
  };
  (void)generate_turn(turn_ctx, std::move(fixture), argc == 4, request, {}, {});
  return 0;
} catch (const std::exception& e) {
  std::cerr << "WIDE_REAL_TOOL_FAIL " << e.what() << '\n';
  return 1;
}
#endif
