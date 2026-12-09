// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// Clean-room Apache-2.0 Vellum (Inkling 2) serving frontend peer.
// Wires Keel native GGUF BPE v2, Serve deterministic prompt renderer & O(N)
// streaming parser, Keel native Inkling tool-call constraint FSM, and Keel
// clean-room CPU sampler / Leviathan speculative verifier directly onto
// Serve's HttpEdge, VellumHopVerifier, and multi-lane binary IPC tape.
// Zero llama.cpp, zero ggml, zero Vulkan, zero Jinja dependencies.

#include "kps/keel/native_inkling_tool.hpp"
#include "kps/keel/native_json_wire.hpp"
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
#include <poll.h>
#endif

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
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

struct MultiDraftReply {
  std::vector<int32_t> proposals;
  std::vector<std::vector<kps::keel::VellumProposalEntry>> proposal_q;
  std::vector<float> rows;
};

using WideMultiDraftCohort = WideDecodeCohort<CohortToken, MultiDraftReply>;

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
  unsigned warm_ready_{}, ready_{}, prefilling_{};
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
};

inline MiniWideToolResult generate_turn(
    TurnContext& ctx, MiniWideToolInput input, bool long_case, uint64_t request_id,
    const std::function<bool()>& cancelled, const std::function<bool()>& solo,
    CacheAddress placement = {}, bool park_cache = true) {
  const auto& tok = ctx.tokenizer;
  const std::size_t count = tok.tokens.size();
  require(tok.loaded && tok.encode_ready && count > 0, "native tokenizer is not ready");
  require(!ctx.expected_vocab || count == ctx.expected_vocab, "wrong vocabulary for Vellum");
  require(ctx.ink_vocab && ctx.ink_vocab->base.pieces.size() == count,
          "Inkling constraint vocabulary mismatch");

  const bool tool_required = input.tool_choice == MiniWideToolChoice::required;
  const bool automatic = input.tool_choice == MiniWideToolChoice::automatic;
  const bool tools_allowed = tool_required || automatic;

  // 1. Render Vellum prompt deterministically (zero Jinja runtime).
  VellumPromptOptions prompt_opts;
  prompt_opts.model_identity = input.model_identity;
  prompt_opts.reasoning_effort = input.reasoning_effort;
  const std::string prompt_text =
      render_vellum_oaicompat_prompt(input.messages_json, input.tools_json, prompt_opts);

  // 2. Build native Inkling tool-constraint owner & allowed-tool set when tools enabled.
  std::optional<kps::keel::NativeInklingConstraintOwner> constraint_owner;
  std::unordered_set<std::string> allowed_tools;
  if (tools_allowed) {
    const auto parsed_tools = parse_vellum_oaicompat_input({}, input.tools_json);
    require(!parsed_tools.tools.empty(), "tools_allowed requires at least one tool declaration");
    std::vector<kps::keel::NativeInklingToolSpec> specs;
    specs.reserve(parsed_tools.tools.size());
    for (const auto& t : parsed_tools.tools) {
      kps::keel::NativeInklingToolSpec spec;
      spec.name = t.name;
      spec.schema_json = t.parameters_json.empty() ? std::string("{}") : t.parameters_json;
      spec.schema = kps::keel::native_compile_tool_schema(spec.schema_json);
      allowed_tools.insert(t.name);
      specs.push_back(std::move(spec));
    }
    const kps::keel::NativeInklingConstraintOwner::Binding binding{
        "vellum", request_id ? request_id : 1u, 1u};
    constraint_owner.emplace(
        binding, ctx.ink_vocab, std::move(specs),
        tool_required ? kps::keel::InklingToolMode::Required : kps::keel::InklingToolMode::Auto,
        /*allow_thinking=*/true);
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
      count, sampler_params, constraint_owner ? &*constraint_owner : nullptr);

  // 4. Native GGUF BPE v2 tokenization (parse_special=true, ignore_merges=true for inkling2).
  const auto raw_ids =
      kps::keel::tokenize(tok, prompt_text, /*add_special=*/false, /*parse_special=*/true);
  std::vector<int32_t> ids;
  ids.reserve(raw_ids.size());
  for (const auto id : raw_ids) {
    require(id < count, "tokenized ID out of vocabulary bounds");
    ids.push_back(static_cast<int32_t>(id));
  }
  require(ids.size() > 1 && (!ctx.prompt_budget || ids.size() <= ctx.prompt_budget),
          "rendered tool prompt exceeds the admitted wide context after decode reserve");
  if (long_case) {
    require(ids.size() >= 32720, "rendered tool prompt missed the 32k benchmark floor");
  }
  for (const auto id : ids) {
    require(sampler.accept(static_cast<std::uint32_t>(id), /*apply_constraints=*/false),
            "sampler rejected prompt token");
  }
  require(!cancelled || !cancelled(), "peer closed before prefill");

  // 5. O(N) incremental streaming Inkling parser.
  VellumParseOptions parse_opts;
  parse_opts.extract_reasoning = !tool_required;
  parse_opts.tools_allowed = tools_allowed;
  parse_opts.tool_required = tool_required;
  parse_opts.parallel_tool_calls = false;
  parse_opts.allowed_tools = std::move(allowed_tools);
  VellumStreamParser parser(std::move(parse_opts));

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
    bool warm{}, ready{};
    ~Progress() { turns.done(warm, ready); }
  } progress{ctx.turns};

  bool peer_lost = false;
  std::size_t fenced_prefix = 0;
  const auto check_peer = [&](const char* phase) {
    if (cancelled && cancelled()) {
      peer_lost = true;
      throw std::runtime_error(phase);
    }
  };
  auto release = [&](bool park = false) {
    if (!wire.owns_lock()) wire.lock();
    if (park) check_peer("peer closed before cache checkpoint publication");
    reply_due = false;
    empty(ctx.output, park ? Kind::park_request : Kind::done, request_id);
    (void)read_frame_from<uint8_t>(ctx.input, read_header_from(ctx.input, request_id),
                                   Kind::released, 0);
    wire.unlock();
  };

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
      const auto info = read_frame_from<int32_t>(
          ctx.input, read_header_from(ctx.input, request_id), Kind::cache_info, 1);
      require(info.size() == 1 && info.front() >= 0 && std::size_t(info.front()) < ids.size(),
              "invalid private cache reuse report");
      cached = static_cast<std::size_t>(info.front());
      progress.warm = cached != 0;
    } else if (ctx.cohort) {
      const auto all = static_cast<int32_t>(ids.size());
      write(ctx.output, Kind::prefill_begin, &all, 1, request_id);
      (void)read_frame_from<uint8_t>(ctx.input, read_header_from(ctx.input, request_id),
                                     Kind::prefix_ready, 0);
    }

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
        bool active;
        PrefillGuard(MixedTurns& turns, bool on) : t(turns), active(on) {
          if (active) t.start_prefill();
        }
        ~PrefillGuard() {
          if (active) t.end_prefill();
        }
      } prefill_guard{ctx.turns, scoped_request && cached + 1 < ids.size()};
      for (std::size_t offset = cached; offset + 1 < ids.size();) {
        wire.unlock();
        std::this_thread::yield();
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
          (void)read_frame_from<uint8_t>(ctx.input, read_header_from(ctx.input, request_id),
                                         Kind::prefix_ready, 0);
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
          (void)read_frame_from<uint8_t>(ctx.input, read_header_from(ctx.input, request_id),
                                         Kind::prefix_ready, 0);
          offset += align_n;
          fenced_prefix = offset;
          continue;
        }

        // Mixed GPU frame offer for BOTH cold and warm returning prefillers whenever a sibling
        // decoder is active, with a bounded stall guard so zero-budget configs never livelock.
        if (ctx.mixed_gpu_frame && scoped_request && shared &&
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
              const auto receipt = read_frame_from<uint32_t>(
                  ctx.input, read_header_from(ctx.input, request_id), Kind::ready_prefix_cursor, 1);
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
              const auto receipt = read_frame_from<uint32_t>(
                  ctx.input, read_header_from(ctx.input, request_id), Kind::ready_prefix_cursor, 1);
              require(receipt.size() == 1 && receipt[0] >= offset && receipt[0] <= aligned_end,
                      "invalid mixed ready prefix close receipt");
              offset = fenced_prefix = receipt[0];
              check_peer("peer closed after mixed ready prefix close");
            }
            if (!stalled) continue;
          }
        }

        // Pure multi-prefill coalescing (K_p in 2..4, 2048 rows/owner up to B <= 8192:
        // 2x2048=4096, 3x2048=6144, 4x2048=8192) minimizes BOTH 10.75 GB weight loads
        // AND per-owner Loom 44K-55K KV cache reads on cold (incl. offset==0) and warm turns!
        if (ctx.multi_prefix_cohort && ctx.mixed_gpu_frame && scoped_request && shared &&
            !ctx.turns.has_decoder() && (offset % WideReadyPrefix::mixed_align) == 0 &&
            (edge - offset) >= WideReadyPrefix::mixed_align) {
          const unsigned active_prefillers = ctx.turns.prefill_count();
          if (active_prefillers >= 2) {
            const std::size_t target_chunk = 2048u;
            const std::size_t aligned_rem =
                ((edge - offset) / WideReadyPrefix::mixed_align) * WideReadyPrefix::mixed_align;
            const std::size_t mp_n = std::min(target_chunk, aligned_rem);
            if (mp_n >= WideReadyPrefix::mixed_align) {
              check_peer("peer closed before multi-prefill rendezvous");
              const MultiPrefixSpan part{request_id, static_cast<uint32_t>(offset),
                                         static_cast<uint32_t>(mp_n)};
              wire.unlock();
              const bool joined = ctx.multi_prefix_cohort->submit_coalesced(
                  part, std::min(active_prefillers, 4u), std::min(ctx.max_lanes, 16u), 8192u,
                  ctx.tape_mutex,
                  [&](const std::vector<MultiPrefixSpan>& spans) {
                    const auto encoded = encode_multi_prefill(spans);
                    require(bool(encoded), "invalid multi-prefill envelope");
                    write(ctx.output, Kind::paired_prefix, encoded->data(), encoded->size(),
                          spans[0].request_id);
                    for (const auto& s : spans) {
                      (void)read_frame_from<uint8_t>(
                          ctx.input, read_header_from(ctx.input, s.request_id),
                          Kind::prefix_ready, 0);
                    }
                  },
                  std::chrono::milliseconds(12));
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
            const auto receipt = read_frame_from<uint32_t>(
                ctx.input, read_header_from(ctx.input, request_id), Kind::ready_prefix_cursor, 1);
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
                for (const auto& span : parts) {
                  (void)read_frame_from<uint8_t>(
                      ctx.input, read_header_from(ctx.input, span.request_id), Kind::prefix_ready,
                      0);
                }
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
        (void)read_frame_from<uint8_t>(ctx.input, read_header_from(ctx.input, request_id),
                                       Kind::prefix_ready, 0);
        offset += n;
        fenced_prefix = offset;
      }
      }
      check_peer("peer closed before final prefill row");
      reply_due = false;
      write(ctx.output, Kind::prefill_last, &ids.back(), 1, request_id);
    } else {
      write(ctx.output, Kind::prompt, ids.data(), ids.size(), request_id);
    }

    const auto emit_delta = [&](std::string_view delta) {
      if (!input.emit_text || delta.empty()) return;
      if (!input.emit_text(delta)) {
        peer_lost = true;
        throw std::runtime_error("peer closed during text delivery");
      }
    };

    std::vector<int32_t> proposals;
    std::vector<std::vector<kps::keel::VellumProposalEntry>> proposal_q;
    std::vector<float> rows;
    std::size_t row_index = 0, proposed = 0, accepted = 0;
    uint64_t token_fold = 14695981039346656037ULL;
    DecodeTime sample_time;

    const auto read_step_reply = [&](uint64_t owner_id) {
      MultiDraftReply out{};
      const auto h = read_header_from(ctx.input, owner_id);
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
          out.rows.assign(view.begin(), view.end());
        } else {
          out.rows = read_frame_from<float>(ctx.input, frame, Kind::verify_rows, extent);
        }
      } else {
        out.rows = read_frame_from<float>(ctx.input, h, Kind::logits, count);
      }
      require(out.rows.size() == count * (out.proposals.size() + 1),
              "wrong verified logit row extent");
      return out;
    };

    for (int step = 0; step < input.draw_limit; ++step) {
      if (rows.empty()) {
        auto step_reply = read_step_reply(request_id);
        proposals = std::move(step_reply.proposals);
        proposal_q = std::move(step_reply.proposal_q);
        rows = std::move(step_reply.rows);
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

      const float* logits = rows.data() + row_index * count;
      const bool proposal_row = row_index < proposals.size();
      bool matched = false;
      const bool sampled_row = proposal_row && !proposal_q.empty() && input.temperature > 0.f;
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
          if (proposal_row) matched = (id == proposals[row_index]);
        }
      }

      token_fold = (token_fold ^ static_cast<uint32_t>(id)) * 1099511628211ULL;
      require(sampler.accept(static_cast<std::uint32_t>(id), /*apply_constraints=*/true),
              "native sampler/constraint rejected sampled token");
      ctx.turns.decoded(progress.warm);

      const std::string piece =
          kps::keel::token_to_piece(tok, static_cast<std::uint64_t>(id), /*special=*/true);
      require(parser.feed(piece), "Inkling stream parser refused model output");

      const bool eog = kps::keel::is_eog(tok, static_cast<std::uint64_t>(id));
      const bool stopping = (piece != "<|end_message|>") && eog;

      if (tools_allowed && (piece == "<|end_message|>" || eog)) {
        if (!parser.tool_calls().empty()) {
          require(parser.tool_calls().size() == 1, "parallel tool calls are unsupported");
          const auto& call = parser.tool_calls().front();
          require(input.accepts_arguments(call.name, call.arguments_json),
                  "model tool arguments did not satisfy the admitted schema");
          const auto first_tool_s =
              std::chrono::duration<double>(clock::now() - prompt_sent).count();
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
          require(parser.tool_calls().empty() && (!stopping || !parser.content().empty()),
                  "model stopped without a visible text completion");
          emit_delta(parser.take_content_delta());
          const auto elapsed = std::chrono::duration<double>(clock::now() - prompt_sent).count();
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

      wire.lock();
      if (join_settle && !proposals.empty() && solo && solo()) {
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
        (void)read_frame_from<uint8_t>(ctx.input, read_header_from(ctx.input, request_id),
                                       Kind::settled, 0);
      }
      rows.clear();
      proposals.clear();
      proposal_q.clear();
      row_index = 0;
      reply_due = false;

      const bool plain = solo && !solo();
      static const bool mixed_draft = [] {
        const auto* flag = std::getenv("ANNUL_WIDE_DSPARK_MIXED");
        return flag && std::string_view(flag) == "on";
      }();
      const unsigned active_decoders = ctx.turns.decoder_count();
      const bool two_decoders = plain && active_decoders >= 2;

      if (ctx.multi_cohort && ctx.mixed_gpu_frame && plain && scoped_request &&
          active_decoders >= 2) {
        wire.unlock();
        auto reply = ctx.multi_cohort->submit_coalesced(
            {request_id, id, 0}, active_decoders, ctx.max_lanes, ctx.tape_mutex,
            [&](const std::vector<CohortToken>& tokens) {
              std::vector<MultiDraftReply> batch_out;
              batch_out.reserve(tokens.size());
              if (tokens.size() >= 2) {
                write(ctx.output, Kind::multi_draft, tokens.data(), tokens.size(),
                      tokens.front().request_id);
                for (const auto& t : tokens) batch_out.push_back(read_step_reply(t.request_id));
              } else {
                write(ctx.output, Kind::token, &tokens[0].token, 1, tokens[0].request_id);
                batch_out.push_back(read_step_reply(tokens[0].request_id));
              }
              return batch_out;
            });
        proposals = std::move(reply.proposals);
        proposal_q = std::move(reply.proposal_q);
        rows = std::move(reply.rows);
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
          for (std::size_t i = 0; i < tokens.size(); ++i) {
            result[i] = read_frame_from<float>(
                ctx.input, read_header_from(ctx.input, tokens[i].request_id), Kind::logits, count);
            require(result[i].size() == count, "missing cohort row");
          }
          return result;
        });
        if (batch_row) {
          rows = std::move(*batch_row);
          reply_due = true;
          continue;
        }
        wire.lock();
      }

      const bool direct = plain && (!mixed_draft || !scoped_request || two_decoders);
      write(ctx.output, direct ? Kind::plain_token : Kind::token, &id, 1, request_id);
    }
    throw std::runtime_error("model did not produce a valid tool within the draw limit");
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
    const auto limit = managed ? managed_lane_limit() : 3u;
    require(end == count_text.size() && value >= (managed ? 2u : 1u) && value <= limit,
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

  // Verify the CLI template path is readable if supplied (rendering is 100% native).
  if (std::string_view(argv[2]) != "-") {
    std::ifstream source(argv[2]);
    require(bool(source), "cannot open Vellum template path");
  }

  FairTape tape_mutex;
  WideDecodePair cohort;
  WideMultiDraftCohort multi_cohort;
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
  require(!mixed_gpu_frame || (managed && signed_cache && lanes >= 2 && lanes <= managed_lane_ceiling),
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
    };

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
