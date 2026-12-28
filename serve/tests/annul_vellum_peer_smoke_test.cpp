// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// End-to-end fake-tape ASan+UBSan smoke test for clean-room annul_vellum_peer.cpp:
// exercises native prompt -> Keel BPE v2 -> NativeInklingConstraintOwner ->
// NativeVellumSampler (greedy + Leviathan speculative + reasoning_budget=0) ->
// VellumStreamParser -> tool-call & streaming-text completion over real pipes.

#define ANNUL_VELLUM_PEER_NO_MAIN 1
#include "../src/annul_vellum_peer.cpp"
#ifdef ANNUL_WIDE_SIGNED_SCOPE
#include "cache_seal.hpp"
#endif

#include <cassert>
#include <csignal>
#include <cstring>
#include <fcntl.h>
#include <iostream>
#include <string>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <vector>

#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>

namespace {

using namespace kps::serve::vellum_peer;
using namespace kps::serve::borrowed::tool_tape;

// Build a valid GPT-2 byte-level Inkling2 TokenizerTable (all 256 bytes +
// selected merged word pieces + all Inkling protocol/EOG control tokens).
kps::keel::TokenizerTable make_synthetic_inkling_tokenizer() {
  kps::keel::TokenizerTable t;
  t.loaded = true;
  t.model = "gpt2";
  t.pre = "inkling2";

  // Build exact GPT-2 byte-to-unicode strings for all 256 byte values.
  std::vector<bool> direct(256, false);
  for (int b = '!'; b <= '~'; ++b) direct[static_cast<std::size_t>(b)] = true;
  for (int b = 0xA1; b <= 0xAC; ++b) direct[static_cast<std::size_t>(b)] = true;
  for (int b = 0xAE; b <= 0xFF; ++b) direct[static_cast<std::size_t>(b)] = true;
  auto utf8_of = [](unsigned int cp) {
    std::string s;
    if (cp < 0x80) {
      s.push_back(static_cast<char>(cp));
    } else if (cp < 0x800) {
      s.push_back(static_cast<char>(0xC0 | (cp >> 6)));
      s.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else {
      s.push_back(static_cast<char>(0xE0 | (cp >> 12)));
      s.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
      s.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    }
    return s;
  };
  unsigned int extra = 0;
  for (int b = 0; b < 256; ++b) {
    const auto ub = static_cast<std::size_t>(b);
    t.tokens.push_back(direct[ub] ? utf8_of(static_cast<unsigned int>(b))
                                  : utf8_of(0x100 + extra));
    t.token_types.push_back(static_cast<std::uint8_t>(kps::keel::TokenType::Normal));
    if (!direct[ub]) ++extra;
  }

  // Add a merge so encode_ready == true and test BPE merging.
  t.tokens.push_back("ex");
  t.token_types.push_back(static_cast<std::uint8_t>(kps::keel::TokenType::Normal));
  t.bpe_ranks["e x"] = 0;
  t.n_merges = 1;

  // Add Inkling2 control + EOG tokens.
  auto add_control = [&](const char* tok_str) -> std::uint64_t {
    const auto id = static_cast<std::uint64_t>(t.tokens.size());
    t.tokens.push_back(tok_str);
    t.token_types.push_back(static_cast<std::uint8_t>(kps::keel::TokenType::Control));
    return id;
  };
  t.pad_id = add_control("<|endoftext|>");
  t.pad_known = true;
  (void)add_control("<|message_user|>");
  (void)add_control("<|message_model|>");
  (void)add_control("<|message_system|>");
  (void)add_control("<|message_tool|>");
  (void)add_control("<|content_text|>");
  (void)add_control("<|content_image|>");
  t.eos_id = add_control("<|content_model_end_sampling|>");
  t.eos_known = true;
  t.eot_id = t.eos_id;
  t.eot_known = true;
  (void)add_control("<|content_thinking|>");
  (void)add_control("<|end_message|>");
  (void)add_control("<|content_xml|>");
  (void)add_control("<|content_invoke_tool_json|>");
  (void)add_control("<|content_invoke_tool_text|>");
  (void)add_control("<|content_tool_error|>");

  t.vocab = t.tokens.size();
  kps::keel::finalize_tokenizer_table(&t);
  assert(t.loaded && t.encode_ready);
  return t;
}

struct PipePair {
  FILE* peer_in{nullptr};
  FILE* peer_out{nullptr};
  FILE* exec_in{nullptr};
  FILE* exec_out{nullptr};

  PipePair() {
    int p2e[2]{-1, -1}, e2p[2]{-1, -1};
    assert(::pipe(p2e) == 0 && ::pipe(e2p) == 0);
    exec_in = ::fdopen(p2e[0], "rb");
    peer_out = ::fdopen(p2e[1], "wb");
    peer_in = ::fdopen(e2p[0], "rb");
    exec_out = ::fdopen(e2p[1], "wb");
    assert(peer_in && peer_out && exec_in && exec_out);
  }
  ~PipePair() {
    if (peer_in) std::fclose(peer_in);
    if (peer_out) std::fclose(peer_out);
    if (exec_in) std::fclose(exec_in);
    if (exec_out) std::fclose(exec_out);
  }
};

std::vector<float> make_peaked_logits(std::size_t vocab, std::uint32_t peak_id,
                                      float peak_val = 20.0f,
                                      std::optional<std::uint32_t> decoy_id = std::nullopt,
                                      float decoy_val = 30.0f) {
  std::vector<float> row(vocab, -10.0f);
  row[peak_id] = peak_val;
  if (decoy_id && *decoy_id < vocab) {
    row[*decoy_id] = decoy_val;
  }
  return row;
}

// Drain scoped cache_prompt + prefill_more* + prefill_last on the fake executor side.
void fake_executor_consume_scoped_prefill(FILE* exec_in, FILE* exec_out, uint64_t req_id,
                                          int32_t report_cached = 0) {
  const auto h0 = read_header_from(exec_in, req_id);
  const auto prompt_words = read_frame_from<int32_t>(exec_in, h0, Kind::cache_prompt, max_elements);
  assert(prompt_words.size() > cache_address_words + 1);
  write(exec_out, Kind::cache_info, &report_cached, 1, req_id);
  for (;;) {
    const auto h = read_header_from(exec_in, req_id);
    if (h.kind == uint32_t(Kind::prefill_more)) {
      (void)read_frame_from<int32_t>(exec_in, h, Kind::prefill_more, max_elements);
      empty(exec_out, Kind::prefix_ready, req_id);
    } else if (h.kind == uint32_t(Kind::prefill_last)) {
      (void)read_frame_from<int32_t>(exec_in, h, Kind::prefill_last, 1);
      return;
    } else {
      assert(false && "unexpected prefill frame kind");
    }
  }
}

void test_required_tool_constrained_end_to_end(
    const kps::keel::TokenizerTable& tok,
    const std::shared_ptr<const kps::keel::NativeInklingVocabulary>& ink_vocab,
    bool cut_short) {
  const std::size_t V = tok.tokens.size();
  const std::string target_output =
      "<|message_model|>read_file<|content_invoke_tool_json|>"
      "{\"name\":\"read_file\",\"args\":{\"path\":\"example.txt\"}}<|end_message|>";
  const auto target_ids = kps::keel::tokenize(tok, target_output, false, true);
  assert(!target_ids.empty());

  const std::size_t steps = target_ids.size() - (cut_short ? 3 : 0);

  PipePair pipes;
  constexpr uint64_t req_id = 101;
  bool parked_ok = false;

  std::thread fake_exec([&] {
    fake_executor_consume_scoped_prefill(pipes.exec_in, pipes.exec_out, req_id, 0);
    // Feed each target token's logits while injecting a HIGHER-logit forbidden
    // decoy (<|content_text|> before JSON args, raw control byte 0x01 inside JSON)
    // to prove NativeInklingConstraintOwner actively masks illegal tokens!
    const auto ctrl_ids = kps::keel::tokenize(tok, std::string(1, '\x01'), false, false);
    assert(ctrl_ids.size() == 1);
    const auto id_ctrl_byte = static_cast<std::uint32_t>(ctrl_ids[0]);
    for (std::size_t step = 0; step < steps; ++step) {
      const auto want = static_cast<std::uint32_t>(target_ids[step]);
      const std::uint32_t decoy_tok =
          (step <= 10) ? ink_vocab->content_text_id : id_ctrl_byte;
      const std::optional<std::uint32_t> decoy =
          (want != decoy_tok) ? std::optional<std::uint32_t>(decoy_tok) : std::nullopt;
      const auto row = make_peaked_logits(V, want, 15.0f, decoy, 40.0f);
      write(pipes.exec_out, Kind::logits, row.data(), row.size(), req_id);

      const auto h = read_header_from(pipes.exec_in, req_id);
      if (step + 1 < steps) {
        const auto sent = read_frame_from<int32_t>(pipes.exec_in, h, Kind::token, 1);
        assert(sent.size() == 1 && static_cast<std::uint64_t>(sent[0]) == target_ids[step]);
      } else {
        assert(h.kind == uint32_t(Kind::park_request));
        parked_ok = true;
        empty(pipes.exec_out, Kind::released, req_id);
      }
    }
  });

  FairTape tape_mu;
  MappedVerifyRows mapped(false, "");
  MixedTurns turns;
  TurnContext ctx{tok, ink_vocab, pipes.peer_in, pipes.peer_out, tape_mu, mapped, turns};
  ctx.expected_vocab = V;

  MiniWideToolInput req;
  req.messages_json = R"([{"role":"user","content":"Read example.txt"}])";
  req.tools_json =
      R"([{"type":"function","function":{"name":"read_file","description":"Read file","parameters":{"type":"object","properties":{"path":{"type":"string"}},"required":["path"],"additionalProperties":false}}}])";
  req.tool_choice = MiniWideToolChoice::required;
  req.temperature = 0.0f;  // exact greedy
  req.reasoning_effort = "none";
  req.draw_limit = cut_short ? static_cast<int>(steps) : 256;
  req.accepts_arguments = [](const std::string& name, const std::string& args) {
    return name == "read_file" && args == R"({"path":"example.txt"})";
  };

  const auto res = generate_turn(ctx, std::move(req), false, req_id, {}, [] { return true; },
                                 CacheAddress{1, 1}, /*park_cache=*/true);
  fake_exec.join();

  assert(parked_ok);
  if (cut_short) {  // max_tokens came before the call was whole: that is no error, and what was read is kept
    assert(res.finish_reason == "length" && res.tool_name.empty() && res.sampled_tokens == static_cast<int>(steps));
    return;
  }
  assert(res.tool_name == "read_file");
  assert(res.arguments == R"({"path":"example.txt"})");
  assert(res.finish_reason == "tool_calls");
  assert(res.prompt_tokens > 1);
  assert(res.sampled_tokens == static_cast<int>(target_ids.size()));
}

void test_streaming_text_speculative_and_zero_reasoning_budget(
    const kps::keel::TokenizerTable& tok,
    const std::shared_ptr<const kps::keel::NativeInklingVocabulary>& ink_vocab) {
  const std::size_t V = tok.tokens.size();
  const auto id_think = static_cast<int32_t>(ink_vocab->content_thinking_id);
  const auto id_endm = static_cast<int32_t>(ink_vocab->end_message_id);
  const auto id_text = static_cast<int32_t>(ink_vocab->content_text_id);
  const auto id_eos = static_cast<int32_t>(tok.eos_id);
  const auto body_ids = kps::keel::tokenize(tok, "Hello!", false, false);
  assert(body_ids.size() >= 2);

  // Create a 0600 private mapped verify scratch file to exercise MappedVerifyRows too.
  std::string scratch_path = "/tmp/annul_vellum_peer_smoke_mapped_" + std::to_string(::getpid());
  {
    const int fd = ::open(scratch_path.c_str(), O_RDWR | O_CREAT | O_TRUNC, 0600);
    assert(fd >= 0);
    assert(::ftruncate(fd, static_cast<off_t>(MappedVerifyRows::bytes)) == 0);
    ::close(fd);
  }
  MappedVerifyRows producer(true, scratch_path.c_str());
  MappedVerifyRows consumer(false, scratch_path.c_str());
  assert(bool(producer) && bool(consumer));

  PipePair pipes;
  constexpr uint64_t req_id = 202;
  bool done_not_parked = false;

  std::thread fake_exec([&] {
    fake_executor_consume_scoped_prefill(pipes.exec_in, pipes.exec_out, req_id, 0);

    // Step 0: model wants to emit <|content_thinking|>.
    auto row0 = make_peaked_logits(V, static_cast<std::uint32_t>(id_think), 20.0f);
    write(pipes.exec_out, Kind::logits, row0.data(), row0.size(), req_id);
    {
      const auto h = read_header_from(pipes.exec_in, req_id);
      const auto tok0 = read_frame_from<int32_t>(pipes.exec_in, h, Kind::token, 1);
      assert(tok0.size() == 1 && tok0[0] == id_think);
    }

    // Steps 1 & 2: reasoning_budget_tokens=0 MUST force <|end_message|> then
    // <|content_text|>, even though logits peak elsewhere!
    {
      const auto decoy = make_peaked_logits(V, static_cast<std::uint32_t>(body_ids[0]), 25.0f);
      write(pipes.exec_out, Kind::logits, decoy.data(), decoy.size(), req_id);
      const auto h1 = read_header_from(pipes.exec_in, req_id);
      const auto tok1 = read_frame_from<int32_t>(pipes.exec_in, h1, Kind::token, 1);
      assert(tok1.size() == 1 && tok1[0] == id_endm);

      write(pipes.exec_out, Kind::logits, decoy.data(), decoy.size(), req_id);
      const auto h2 = read_header_from(pipes.exec_in, req_id);
      const auto tok2 = read_frame_from<int32_t>(pipes.exec_in, h2, Kind::token, 1);
      assert(tok2.size() == 1 && tok2[0] == id_text);
    }

    // Speculative Leviathan frame via MappedVerifyRows:
    // Propose body_ids[0..N-1] with q=1.0 and matching target logits -> accepted,
    // followed by a final mismatched proposal (decoy) whose target row selects EOS!
    std::vector<int32_t> props;
    std::vector<std::vector<ProposalMass>> support;
    std::vector<float> verify_rows;
    for (std::size_t i = 0; i < body_ids.size(); ++i) {
      const auto b = static_cast<int32_t>(body_ids[i]);
      props.push_back(b);
      support.push_back({ProposalMass{b, 1.0f}});
      const auto r = make_peaked_logits(V, static_cast<std::uint32_t>(b), 30.0f);
      verify_rows.insert(verify_rows.end(), r.begin(), r.end());
    }
    // Bonus row (index == props.size()) selects EOS to terminate turn!
    {
      const auto r_eos = make_peaked_logits(V, static_cast<std::uint32_t>(id_eos), 30.0f);
      verify_rows.insert(verify_rows.end(), r_eos.begin(), r_eos.end());
    }
    write_sampled_proposals(pipes.exec_out, props, support, req_id);
    const uint64_t seq = producer.publish_slot(0, req_id, verify_rows);
    const std::array<uint64_t, 2> ref{seq, 0u};
    write(pipes.exec_out, Kind::mapped_verify_rows, ref.data(), ref.size(), req_id);

    // Cold caller (park_cache == false) MUST send Kind::done, never Kind::park_request!
    const auto h_end = read_header_from(pipes.exec_in, req_id);
    assert(h_end.kind == uint32_t(Kind::done));
    done_not_parked = true;
    empty(pipes.exec_out, Kind::released, req_id);
  });

  FairTape tape_mu;
  MixedTurns turns;
  TurnContext ctx{tok, ink_vocab, pipes.peer_in, pipes.peer_out, tape_mu, consumer, turns};
  ctx.expected_vocab = V;

  std::string streamed;
  MiniWideToolInput req;
  req.messages_json = R"([{"role":"user","content":"Say hello"}])";
  req.tools_json = "[]";
  req.tool_choice = MiniWideToolChoice::none;
  req.temperature = 0.85f;
  req.min_p = 0.05f;
  req.reasoning_effort = "none";
  req.draw_limit = 64;
  req.emit_text = [&](std::string_view delta) {
    streamed.append(delta.data(), delta.size());
    return true;
  };

  const auto res = generate_turn(ctx, std::move(req), false, req_id, {}, [] { return true; },
                                 CacheAddress{2, 99}, /*park_cache=*/false);
  fake_exec.join();
  ::unlink(scratch_path.c_str());

  assert(done_not_parked);
  assert(res.finish_reason == "stop");
  assert(res.text == "Hello!");
  assert(streamed == "Hello!");
}

void test_auto_mode_narration_then_lazy_tool(
    const kps::keel::TokenizerTable& tok,
    const std::shared_ptr<const kps::keel::NativeInklingVocabulary>& ink_vocab) {
  const std::size_t V = tok.tokens.size();
  const std::string output_seq =
      "<|message_model|><|content_text|>Checking.<|end_message|>"
      "<|message_model|>read_file<|content_invoke_tool_json|>"
      "{\"name\":\"read_file\",\"args\":{\"path\":\"a.txt\"}}<|end_message|>";
  const auto ids = kps::keel::tokenize(tok, output_seq, false, true);
  assert(!ids.empty());

  PipePair pipes;
  constexpr uint64_t req_id = 303;
  std::thread fake_exec([&] {
    fake_executor_consume_scoped_prefill(pipes.exec_in, pipes.exec_out, req_id, 0);
    for (std::size_t step = 0; step < ids.size(); ++step) {
      const auto row = make_peaked_logits(V, static_cast<std::uint32_t>(ids[step]), 20.0f);
      write(pipes.exec_out, Kind::logits, row.data(), row.size(), req_id);
      const auto h = read_header_from(pipes.exec_in, req_id);
      if (step + 1 < ids.size()) {
        const auto sent = read_frame_from<int32_t>(pipes.exec_in, h, Kind::token, 1);
        assert(sent.size() == 1 && static_cast<std::uint64_t>(sent[0]) == ids[step]);
      } else {
        assert(h.kind == uint32_t(Kind::park_request));
        empty(pipes.exec_out, Kind::released, req_id);
      }
    }
  });

  FairTape tape_mu;
  MappedVerifyRows mapped(false, "");
  MixedTurns turns;
  TurnContext ctx{tok, ink_vocab, pipes.peer_in, pipes.peer_out, tape_mu, mapped, turns};
  ctx.expected_vocab = V;

  std::string streamed;
  MiniWideToolInput req;
  req.messages_json = R"([{"role":"user","content":"Check a.txt"}])";
  req.tools_json =
      R"([{"type":"function","function":{"name":"read_file","description":"Read file","parameters":{"type":"object","properties":{"path":{"type":"string"}},"required":["path"],"additionalProperties":false}}}])";
  req.tool_choice = MiniWideToolChoice::automatic;
  req.temperature = 0.0f;
  req.reasoning_effort = "low";
  req.draw_limit = 256;
  req.emit_text = [&](std::string_view delta) {
    streamed.append(delta.data(), delta.size());
    return true;
  };
  req.accepts_arguments = [](const std::string& name, const std::string& args) {
    return name == "read_file" && args == R"({"path":"a.txt"})";
  };

  const auto res = generate_turn(ctx, std::move(req), false, req_id, {}, [] { return true; },
                                 CacheAddress{1, 5}, /*park_cache=*/true);
  fake_exec.join();

  // Narration streamed cleanly and "read_file" name echo never leaked to visible text!
  assert(streamed == "Checking." && res.text == "Checking.");
  assert(res.tool_name == "read_file");
  assert(res.arguments == R"({"path":"a.txt"})");
  assert(res.finish_reason == "tool_calls");
}

void test_ignore_eos_and_tape_error_propagation(
    const kps::keel::TokenizerTable& tok,
    const std::shared_ptr<const kps::keel::NativeInklingVocabulary>& ink_vocab) {
  const std::size_t V = tok.tokens.size();
  const auto id_think = static_cast<int32_t>(kps::keel::tokenize(tok, "<|content_thinking|>", false, true).at(0));
  const auto id_end_msg = static_cast<int32_t>(kps::keel::tokenize(tok, "<|end_message|>", false, true).at(0));
  const auto id_text = static_cast<int32_t>(kps::keel::tokenize(tok, "<|content_text|>", false, true).at(0));
  const auto id_H = static_cast<int32_t>(kps::keel::tokenize(tok, "H", false, true).at(0));
  const int32_t eos_id = static_cast<int32_t>(tok.eos_id);

  // Part 1: ignore_eos masks EOG logits and rejects drafted EOG proposals.
  {
    PipePair pipes;
    constexpr uint64_t req_id = 404;
    std::thread fake_exec([&] {
      fake_executor_consume_scoped_prefill(pipes.exec_in, pipes.exec_out, req_id, 0);

      // Emit <|content_thinking|><|end_message|><|content_text|>, then EOS-peaked logits
      // alongside a drafted EOS proposal: peer must mask EOS and fall back to "H" (next highest).
      const std::vector<int32_t> prefix_tokens{id_think, id_end_msg, id_text};
      for (std::size_t step = 0; step < prefix_tokens.size(); ++step) {
        auto row = make_peaked_logits(V, static_cast<std::uint32_t>(prefix_tokens[step]), 20.0f);
        write(pipes.exec_out, Kind::logits, row.data(), row.size(), req_id);
        const auto h = read_header_from(pipes.exec_in, req_id);
        const auto sent = read_frame_from<int32_t>(pipes.exec_in, h, Kind::token, 1);
        assert(sent.size() == 1 && sent[0] == prefix_tokens[step]);
      }

      // Step 3: draft proposes eos_id, target row gives eos_id highest (30.0f) and "H" second (15.0f).
      std::vector<int32_t> props{eos_id};
      write(pipes.exec_out, Kind::proposals, props.data(), props.size(), req_id);
      std::vector<float> vrows(2 * V, -10.0f);
      vrows[static_cast<std::size_t>(eos_id)] = 30.0f;
      vrows[static_cast<std::size_t>(id_H)] = 15.0f;
      vrows[V + static_cast<std::size_t>(id_H)] = 20.0f;
      write(pipes.exec_out, Kind::verify_rows, vrows.data(), vrows.size(), req_id);

      const auto hk = read_header_from(pipes.exec_in, req_id);
      const auto keep = read_frame_from<int32_t>(pipes.exec_in, hk, Kind::keep, 1);
      assert(keep.size() == 1 && keep[0] == 1);  // proposal was rejected!
      empty(pipes.exec_out, Kind::settled, req_id);

      const auto hd = read_header_from(pipes.exec_in, req_id);
      const auto sent = read_frame_from<int32_t>(pipes.exec_in, hd, Kind::token, 1);
      assert(sent.size() == 1 && sent[0] == id_H);

      // Step 4 (draw_limit=5): emit "H" again to hit length stop cleanly.
      auto row4 = make_peaked_logits(V, static_cast<std::uint32_t>(id_H), 20.0f);
      write(pipes.exec_out, Kind::logits, row4.data(), row4.size(), req_id);

      const auto hp = read_header_from(pipes.exec_in, req_id);
      assert(hp.kind == uint32_t(Kind::park_request));
      empty(pipes.exec_out, Kind::released, req_id);
    });

    FairTape tape_mu;
    MappedVerifyRows mapped(false, "");
    MixedTurns turns;
    TurnContext ctx{tok, ink_vocab, pipes.peer_in, pipes.peer_out, tape_mu, mapped, turns};
    ctx.expected_vocab = V;

    MiniWideToolInput req;
    req.messages_json = R"([{"role":"user","content":"Keep going"}])";
    req.tools_json = "[]";
    req.tool_choice = MiniWideToolChoice::none;
    req.temperature = 0.0f;
    req.draw_limit = 5;

    TurnExtras extras;
    extras.ignore_eos = true;
    const auto res = generate_turn(ctx, std::move(req), false, req_id, {}, [] { return true; },
                                   CacheAddress{1, 7}, /*park_cache=*/true, std::move(extras));
    fake_exec.join();
    assert(res.finish_reason == "length");
    assert(res.text == "HH");
  }

  // Part 2: executor kTapeErrorKind(503) propagates clean status without sending Kind::done.
  {
    PipePair pipes;
    constexpr uint64_t req_id = 405;
    std::thread fake_exec([&] {
      const auto h = read_header_from(pipes.exec_in, req_id);
      (void)read_frame_from<int32_t>(pipes.exec_in, h, Kind::cache_prompt, 4096);
      const int32_t st = 503;
      const char msg[] = "global kv pool exhausted";
      std::vector<uint8_t> err_buf(sizeof(st) + sizeof(msg) - 1u);
      std::memcpy(err_buf.data(), &st, sizeof(st));
      std::memcpy(err_buf.data() + sizeof(st), msg, sizeof(msg) - 1u);
      const Header eh{generation, req_id, kTapeErrorKind, static_cast<uint32_t>(err_buf.size())};
      assert(std::fwrite(&eh, sizeof(eh), 1, pipes.exec_out) == 1);
      assert(std::fwrite(err_buf.data(), 1, err_buf.size(), pipes.exec_out) == err_buf.size());
      std::fflush(pipes.exec_out);
    });

    FairTape tape_mu;
    MappedVerifyRows mapped(false, "");
    MixedTurns turns;
    TurnContext ctx{tok, ink_vocab, pipes.peer_in, pipes.peer_out, tape_mu, mapped, turns};
    ctx.expected_vocab = V;

    MiniWideToolInput req;
    req.messages_json = R"([{"role":"user","content":"Hi"}])";
    req.tools_json = "[]";
    req.tool_choice = MiniWideToolChoice::none;
    req.draw_limit = 16;

    int caught_status = 0;
    try {
      (void)generate_turn(ctx, std::move(req), false, req_id, {}, [] { return true; },
                          CacheAddress{0, 9}, /*park_cache=*/true);
      assert(false && "expected 503 tape error exception");
    } catch (const kps::serve::borrowed::WideHttpStatusError& e) {
      caught_status = e.http_status;
    }
    fake_exec.join();
    assert(caught_status == 503);
  }
}

uint16_t pick_free_loopback_port() {
  const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
  assert(fd >= 0);
  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
  addr.sin_port = 0;
  assert(::bind(fd, reinterpret_cast<const sockaddr*>(&addr), sizeof(addr)) == 0);
  socklen_t len = sizeof(addr);
  assert(::getsockname(fd, reinterpret_cast<sockaddr*>(&addr), &len) == 0);
  const uint16_t port = ntohs(addr.sin_port);
  ::close(fd);
  return port;
}

int http_send(uint16_t port, std::string_view method, std::string_view target, std::string_view body = {},
              std::string_view headers = {}) {
  int fd = -1;
  for (int attempt = 0; attempt < 50; ++attempt) {
    fd = ::socket(AF_INET, SOCK_STREAM, 0);
    assert(fd >= 0);
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    addr.sin_port = htons(port);
    if (::connect(fd, reinterpret_cast<const sockaddr*>(&addr), sizeof(addr)) == 0) break;
    ::close(fd);
    fd = -1;
    std::this_thread::sleep_for(std::chrono::milliseconds(15));
  }
  assert(fd >= 0);
  std::string req = std::string(method) + " " + std::string(target) +
                    " HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n" + std::string(headers);
  if (!body.empty()) {
    req += "Content-Type: application/json\r\nContent-Length: " + std::to_string(body.size()) + "\r\n";
  }
  req += "\r\n";
  req.append(body.data(), body.size());
  size_t off = 0;
  while (off < req.size()) {
    const ssize_t n = ::send(fd, req.data() + off, req.size() - off, 0);
    assert(n > 0);
    off += static_cast<size_t>(n);
  }
  return fd;
}

std::pair<int, std::string> http_roundtrip(uint16_t port, std::string_view method, std::string_view target,
                                           std::string_view body = {}, std::string_view headers = {}) {
  const int fd = http_send(port, method, target, body, headers);
  std::string raw;
  char buf[4096];
  while (true) {
    const ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
    if (n <= 0) break;
    raw.append(buf, static_cast<size_t>(n));
  }
  ::close(fd);
  const auto sp = raw.find(' ');
  assert(sp != std::string::npos);
  const int status = std::stoi(raw.substr(sp + 1, 3));
  const auto sep = raw.find("\r\n\r\n");
  assert(sep != std::string::npos);
  return {status, raw.substr(sep + 4)};
}

// The HTTP side with `run` in the executor's place.
struct HttpSide {
  uint16_t port{pick_free_loopback_port()};
  std::thread server;
  HttpSide(unsigned lanes, kps::serve::borrowed::MiniWideToolRun run,
           std::shared_ptr<kps::serve::VellumHopVerifier> seals = {}) {
    kps::serve::borrowed::WideSeatProps props;
    props.n_ctx = 36864;
    props.model_path = "synthetic.gguf";
    props.chat_template_sha256 = "53a9035f3255945704b5857657cfb00c1165090c0641c4f782a0cbf268cc16dc";
    props.speculative = true;
    props.tokenize = [](std::string_view text, bool) { return std::vector<int32_t>(text.size(), 7); };
    server = std::thread([this, lanes, run = std::move(run), props, seals] {
      const int rc = kps::serve::borrowed::serve_mini_wide_http(port, lanes, run, seals, "test-model",
                                                               /*draw_budget=*/256, props);
      assert(rc == 0);
    });
    assert(get("/health").first == 200);
  }
  ~HttpSide() {
    std::raise(SIGTERM);
    server.join();
  }
  std::pair<int, std::string> get(std::string_view target) const { return http_roundtrip(port, "GET", target); }
  std::pair<int, std::string> chat(const std::string& fields, std::string_view headers = {}) const {
    return http_roundtrip(port, "POST", "/v1/chat/completions",
                          R"({"messages":[{"role":"user","content":"hi"}])" + fields + "}", headers);
  }
};

bool has(const std::string& text, std::string_view part) { return text.find(part) != std::string::npos; }

template <class Ready>
void until(Ready ready) {
  for (int i = 0; i < 500 && !ready(); ++i) std::this_thread::sleep_for(std::chrono::milliseconds(10));
  assert(ready());
}

constexpr const char* kReadFile =
    R"(,"tools":[{"type":"function","function":{"name":"read_file","parameters":{"type":"object","properties":{"path":{"type":"string"}},"required":["path"]}}}])";

void test_http_routes_and_answers() {
  namespace wide = kps::serve::borrowed;
  MiniWideToolInput seen;
  std::string before_call;
  std::function<void(const MiniWideToolInput&)> act;
  const HttpSide http(1, [&](MiniWideToolInput in, uint64_t, WideCachePlacement, const std::function<bool()>&,
                             const std::function<bool()>&) -> MiniWideToolResult {
    const auto& extras = wide::wide_turn_extras();
    wide::record_wide_turn_timings(4, 3, /*decode_seconds=*/0.1);
    if (act) act(in);
    seen = in;
    if (in.tool_choice == MiniWideToolChoice::required) {
      assert(in.accepts_arguments("read_file", R"({"path":"a"})") && !in.accepts_arguments("read_file", "{}") &&
             !in.accepts_arguments("other", R"({"path":"a"})"));
      return {R"({"path":"a"})", 16, 5, 0.02, 0.12, 0, "read_file", before_call};
    }
    return {{}, 16, 5, 0.02, 0.12, 0, {}, extras.raw_completion ? "raw:" + extras.raw_prompt : "ok",
            extras.ignore_eos ? "length" : "stop"};
  });

  const auto [ps, pb] = http.get("/props");
  assert(ps == 200 && has(pb, "\"total_slots\":1") && has(pb, "\"n_ctx\":36864") &&
         has(pb, "53a9035f3255945704b5857657cfb00c1165090c0641c4f782a0cbf268cc16dc"));
  assert(has(http.get("/slots").second, "\"n_ctx\":36864") && has(http.get("/v1/models").second, "\"test-model\""));
  const auto [ts, tb] = http_roundtrip(http.port, "POST", "/tokenize", R"({"content":"abc"})");
  assert(ts == 200 && has(tb, "\"tokens\":[7,7,7]"));
  assert(http_roundtrip(http.port, "POST", "/tokenize", R"({"text":"abc"})").first == 400);

  // An answer in one piece, and what is taken over from the request.
  const auto [cs, cb] = http.chat(R"(,"seed":5,"top_k":9,"max_tokens":8,"reasoning_effort":0.5)");
  assert(cs == 200 && has(cb, "\"content\":\"ok\"") && has(cb, "\"predicted_n\":5") && has(cb, "\"draft_n\":4") &&
         has(cb, "\"draft_n_accepted\":3") && has(cb, "\"predicted_per_second\":50.0") &&
         has(cb, "\"prompt_per_second\":800.0") && has(cb, "\"total_tokens\":21"));
  assert(seen.seed == 5 && seen.top_k == 9 && seen.draw_limit == 8 && seen.numeric_reasoning_effort == 0.5 &&
         seen.temperature == 0.85f && seen.min_p == 0.05f && seen.tool_choice == MiniWideToolChoice::none);
  assert(http.chat(R"(,"max_tokens":100000)").first == 200 && seen.draw_limit == 256);
  assert(http.chat(R"(,"reasoning_effort":0)").first == 200 && seen.reasoning_effort == "none");
  assert(has(http.chat(R"(,"ignore_eos":true)").second, "\"finish_reason\":\"length\""));
  assert(http.chat(kReadFile).first == 200 && seen.tool_choice == MiniWideToolChoice::automatic);
  const auto required = std::string(kReadFile) + R"(,"tool_choice":"required")";
  const auto [ks, kb] = http.chat(required);
  assert(ks == 200 && has(kb, "\"content\":null") && has(kb, R"("name":"read_file","arguments":"{\"path\":\"a\"}")") &&
         has(kb, "\"finish_reason\":\"tool_calls\""));
  before_call = "I look.";
  assert(has(http.chat(required).second, "\"content\":\"I look.\"") && has(http.chat(required + R"(,"stream":true)").second, "\"content\":\"I look.\""));
  before_call.clear();
  const auto [rs, rb] = http_roundtrip(http.port, "POST", "/completion", R"({"prompt":"1+1=","n_predict":8})");
  assert(rs == 200 && has(rb, "\"text\":\"raw:1+1=\"") && has(rb, "\"object\":\"text_completion\""));

  // The same as events: thoughts, words, the call, the end; a character is never cut in two.
  act = [&](const MiniWideToolInput& in) {
    wide::record_wide_turn_timings(0, 0, 0.1, "Think step.");
    if (!wide::wide_turn_extras().emit_reasoning) return;
    if (in.tool_choice == MiniWideToolChoice::required) return;
    assert(wide::wide_turn_extras().emit_reasoning("Think step."));
    assert(in.emit_text("o\xF0\x9F") && in.emit_text("\x98\x80k"));
  };
  assert(has(http.chat("").second, "\"reasoning_content\":\"Think step.\""));
  const auto [es, eb] = http.chat(R"(,"stream":true)");
  assert(es == 200 && has(eb, R"("delta":{"role":"assistant","reasoning_content":"Think step."})") &&
         has(eb, R"("delta":{"content":"o"})") && has(eb, "\"delta\":{\"content\":\"\xF0\x9F\x98\x80k\"}") &&
         has(eb, "\"cached_tokens\":0") && has(eb, "data: [DONE]\n\n"));
  const auto [fs, fb] = http.chat(required + R"(,"stream":true)");
  assert(fs == 200 && has(fb, R"("delta":{"role":"assistant","reasoning_content":"Think step."})") &&
         has(fb, R"("tool_calls":[{"index":0,"id":"call_)") && has(fb, "\"finish_reason\":\"tool_calls\""));

  act = [](const MiniWideToolInput&) { wide::record_wide_turn_timings(0, 0, 0.1, "Think \xF0\x9F"); };  // cut off inside a character
  assert(has(http.chat("").second, "\"reasoning_content\":\"Think \"") && has(http.chat(R"(,"stream":true)").second, "\"reasoning_content\":\"Think \""));

  // A turn that fails says so with its status. What another error said stays here.
  act = [](const MiniWideToolInput&) { throw wide::WideHttpStatusError(400, "prompt exceeds the context"); };
  const auto [os, ob] = http.chat("");
  assert(os == 400 && has(ob, "prompt exceeds the context"));
  assert(has(http.chat(R"(,"stream":true)").second, "prompt exceeds the context"));
  act = [](const MiniWideToolInput&) { throw std::runtime_error("words of the caller"); };
  const auto [xs, xb] = http.chat("");
  assert(xs == 500 && !has(xb, "words of the caller"));
  const auto [ys, yb] = http.chat(R"(,"stream":true)");
  assert(ys == 200 && has(yb, "\"error\"") && !has(yb, "words of the caller") && !has(yb, "[DONE]"));

  // What it cannot do, it names.
  for (const auto& [field, name] : std::vector<std::pair<std::string, std::string>>{
           {R"(,"stop":"x")", "stop"}, {R"(,"id_slot":0)", "id_slot"}, {R"(,"dry_multiplier":0.5)", "dry_multiplier"},
           {R"(,"temperature":"hot")", "temperature"},
           {R"(,"reasoning_effort":1.0)", "reasoning_effort"}, {R"(,"reasoning_effort":"banana")", "banana"},
           {R"(,"tool_choice":"required")", "tool_choice"}}) {
    const auto [status, body] = http.chat(field);
    assert(status == 400 && has(body, name));
  }
  const auto [is, ib] = http_roundtrip(http.port, "POST", "/v1/chat/completions",
      R"({"messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"x"}},{"type":"text","text":"?"}]}]})");
  assert(is == 400 && has(ib, "image"));
}

// Which call may go on in which lane's page: the scope says it, and `park` whether anything is kept at all.
void test_http_keeps_a_page_for_its_owner_only() {
  WideCachePlacement at;
  bool fail = false;
  const HttpSide http(8, [&](MiniWideToolInput, uint64_t, WideCachePlacement placement, const std::function<bool()>&,
                             const std::function<bool()>&) -> MiniWideToolResult {
    at = placement;
    if (fail) throw std::runtime_error("no");
    return {{}, 16, 5, 0.02, 0.12, 0, {}, "ok", "stop"};
  });
  const auto placed = [&](const std::string& fields, std::string_view headers = {}) {
    assert(http.chat(fields, headers).first == 200);
    return at;
  };
  const auto hers = placed(R"(,"scope_key":"her")");
  assert(hers.park && placed(R"(,"scope_key":"her")") == hers);
  const auto his = placed(R"(,"scope_key":"his")");
  assert(his.park && his.scope != hers.scope && his.lane != hers.lane);
  const auto nobodys = placed("");
  assert(nobodys.park && nobodys.scope != hers.scope && nobodys.scope != his.scope && placed("") == nobodys);

  assert(http.chat(R"(,"scope_key":"her","reasoning_effort":"banana")").first == 400);  // a wrong request costs no page
  assert(placed(R"(,"scope_key":"her")") == hers);

  const char* header = "X-Annul-Cache-Namespace: her\r\n";  // anyone can send it, and nobody checked it
  assert(!placed("", header).park);
  assert(placed(R"(,"scope_key":"her")", header) == hers);
  assert(!placed(R"(,"scope_key":"her","cache_prompt":false)").park);
  assert(placed(R"(,"scope_key":"her")") == hers);

  // One owner, two agents with the same instructions: two pages. The same talk with its last message edited: one.
  const auto agent = [&](const std::string& first, const std::string& last) {
    const std::string body = R"({"scope_key":"agents","messages":[{"role":"system","content":")" + std::string(6000, 'S') +
        R"("},{"role":"user","content":")" + first + R"("},{"role":"assistant","content":"Yes."},{"role":"user","content":")" + last + R"("}]})";
    assert(http_roundtrip(http.port, "POST", "/v1/chat/completions", body).first == 200);
    return at;
  };
  const auto river = agent("river", "one"), lamp = agent("lamp", "one");
  assert(river.park && lamp.park && river.lane != lamp.lane);
  assert(agent("river", "two") == river && agent("lamp", "two") == lamp);
  assert(placed(R"(,"scope_key":"her")").park);
  const auto hers_again = at;

  const auto lasting = placed(R"(,"scope_key":"time")");
  assert(placed(R"(,"scope_key":"time","cache_ttl_s":1800)").scope != lasting.scope);  // it would shorten that page
  assert(placed(R"(,"scope_key":"time")") == lasting);
  assert(placed(R"(,"scope_key":"her")") == hers_again);

  fail = true;
  assert(http.chat(R"(,"scope_key":"her")").first == 500 && at == hers_again);
  fail = false;
  assert(placed(R"(,"scope_key":"her")").scope != hers_again.scope);  // what a broken turn left is nobody's
}

#ifdef ANNUL_WIDE_SIGNED_SCOPE
// A seal holds once. A call refused because all lanes are busy has not used it up.
void test_http_a_seal_outlives_a_refusal() {
  WideCachePlacement at;
  std::atomic<bool> hold{false}, running{false};
  const HttpSide http(1, [&](MiniWideToolInput, uint64_t, WideCachePlacement placement, const std::function<bool()>&,
                             const std::function<bool()>&) -> MiniWideToolResult {
    at = placement;
    running = true;
    while (hold) std::this_thread::sleep_for(std::chrono::milliseconds(2));
    return {{}, 16, 5, 0.02, 0.12, 0, {}, "ok", "stop"};
  }, cache_seal::checker());
  const std::string body = R"({"messages":[{"role":"user","content":"hi"}]})";
  const auto sealed = [&](char nonce) {
    return "X-Annul-Cache-Namespace: " + cache_seal::seal(cache_seal::fields(body, nonce, 'a', static_cast<uint64_t>(std::time(nullptr)))) + "\r\n";
  };
  const auto first = sealed('1');
  assert(http.chat("", first).first == 200 && at.park);
  const auto kept = at;
  assert(http.chat("", first).first == 200 && !at.park);  // sent once more: it says nothing now
  assert(http.chat("", sealed('2')).first == 200 && at.park && at.scope != kept.scope);

  hold = true, running = false;
  const auto scope = at.scope;
  std::thread other([&] { assert(http.chat("", sealed('3')).first == 200); });
  until([&] { return running.load(); });
  const auto waits = sealed('4');
  assert(http.chat("", waits).first == 503);
  hold = false;
  other.join();
  assert(http.chat("", waits).first == 200 && at.park && at.scope == scope);
}
#endif

void test_http_lanes_are_given_back() {
  std::atomic<int> running{0}, ended{0};
  std::atomic<bool> hold{true};
  const HttpSide http(2, [&](MiniWideToolInput in, uint64_t, WideCachePlacement, const std::function<bool()>& gone,
                             const std::function<bool()>&) -> MiniWideToolResult {
    ++running;
    struct End { std::atomic<int>& n; ~End() { ++n; } } end{ended};
    if (in.draw_limit == 7) {  // a long answer to a reader who does not read
      for (int i = 0; i < 4000; ++i) assert(in.emit_text(std::string(1000, 'x')));
    } else {
      while (hold && !(gone && gone())) std::this_thread::sleep_for(std::chrono::milliseconds(2));
      if (gone && gone()) throw std::runtime_error("the caller left");
    }
    return {{}, 16, 5, 0.02, 0.12, 0, {}, "ok", "stop"};
  });
  const auto ask = [&](const char* fields) {
    return http_send(http.port, "POST", "/v1/chat/completions",
                     R"({"messages":[{"role":"user","content":"hi"}],"stream":true)" + std::string(fields) + "}");
  };
  const int asleep = ask(R"(,"max_tokens":7)");
  until([&] { return ended == 1; });  // the turn is through though nobody has read a word
  const int left = ask(""), stays = ask("");
  until([&] { return running == 3; });
  assert(has(http.get("/slots").second, "\"is_processing\":true"));
  const auto [bs, bb] = http.chat("");
  assert(bs == 503 && has(bb, "all 2 lanes are busy"));
  ::close(left);
  until([&] { return ended == 2; });
  hold = false;
  until([&] { return ended == 3; });
  until([&] { return !has(http.get("/slots").second, "\"is_processing\":true"); });
  assert(http.chat("").first == 200);
  std::vector<int> sleepers;
  for (int i = 0; i < 10; ++i) {  // more of them than lanes: she still answers everybody else
    const int done = ended;
    sleepers.push_back(ask(R"(,"max_tokens":7)"));
    until([&] { return ended == done + 1; });
  }
  assert(http.get("/health").first == 200 && http.chat("").first == 200);
  for (const int fd : sleepers) ::close(fd);
  ::close(stays);
  ::close(asleep);
}

void test_reasoning_content_and_dynamic_500k_budget(
    const kps::keel::TokenizerTable& tok,
    const std::shared_ptr<const kps::keel::NativeInklingVocabulary>& ink_vocab) {
  const std::size_t V = tok.tokens.size();
  const std::string output_seq =
      "<|message_model|><|content_thinking|>Think.<|end_message|>"
      "<|content_text|>42<|content_model_end_sampling|>";
  const auto ids = kps::keel::tokenize(tok, output_seq, false, true);
  assert(!ids.empty());

  // 1. Reasoning streaming + full reasoning_out + dynamic prompt_tokens + max_tokens <= total_ctx.
  {
    PipePair pipes;
    constexpr uint64_t req_id = 406;
    std::thread fake_exec([&] {
      fake_executor_consume_scoped_prefill(pipes.exec_in, pipes.exec_out, req_id, 0);
      for (std::size_t step = 0; step < ids.size(); ++step) {
        const auto row = make_peaked_logits(V, static_cast<std::uint32_t>(ids[step]), 20.0f);
        write(pipes.exec_out, Kind::logits, row.data(), row.size(), req_id);
        const auto h = read_header_from(pipes.exec_in, req_id);
        if (step + 1 < ids.size()) {
          const auto sent = read_frame_from<int32_t>(pipes.exec_in, h, Kind::token, 1);
          assert(sent.size() == 1 && static_cast<std::uint64_t>(sent[0]) == ids[step]);
        } else {
          assert(h.kind == uint32_t(Kind::park_request));
          empty(pipes.exec_out, Kind::released, req_id);
        }
      }
    });

    FairTape tape_mu;
    MappedVerifyRows mapped(false, "");
    MixedTurns turns;
    TurnContext ctx{tok, ink_vocab, pipes.peer_in, pipes.peer_out, tape_mu, mapped, turns};
    ctx.expected_vocab = V;
    // Simulate 500k reserve geometry scaled down: prompt_budget=30, draw_budget=40 -> total=70.
    // Prompt is ~38 tokens (>30), draw_limit=16 -> 38+16 <= 70 -> MUST be admitted dynamically!
    ctx.prompt_budget = 30;
    ctx.draw_budget = 40;
    ctx.dynamic_prompt_budget = true;

    std::string streamed_reasoning;
    std::string streamed_content;
    std::string captured_reasoning;

    MiniWideToolInput req;
    req.messages_json = R"([{"role":"user","content":"Compute 6*7."}])";
    req.tools_json = "[]";
    req.tool_choice = MiniWideToolChoice::none;
    req.temperature = 0.0f;
    req.draw_limit = 16;
    req.emit_text = [&](std::string_view d) {
      streamed_content.append(d.data(), d.size());
      return true;
    };

    TurnExtras extras;
    extras.emit_reasoning = [&](std::string_view d) {
      streamed_reasoning.append(d.data(), d.size());
      return true;
    };
    extras.reasoning_out = &captured_reasoning;

    const auto res = generate_turn(ctx, std::move(req), false, req_id, {}, [] { return true; },
                                   CacheAddress{1, 11}, /*park_cache=*/true, std::move(extras));
    fake_exec.join();

    assert(res.text == "42");
    assert(streamed_content == "42");
    assert(streamed_reasoning == "Think.");
    assert(captured_reasoning == "Think.");
  }

  // 2. When prompt_tokens + draw_limit > total_ctx, dynamic budget rejects cleanly before tape IO.
  {
    PipePair pipes;
    FairTape tape_mu;
    MappedVerifyRows mapped(false, "");
    MixedTurns turns;
    TurnContext ctx{tok, ink_vocab, pipes.peer_in, pipes.peer_out, tape_mu, mapped, turns};
    ctx.expected_vocab = V;
    ctx.prompt_budget = 30;
    ctx.draw_budget = 40;
    ctx.dynamic_prompt_budget = true;

    MiniWideToolInput req;
    req.messages_json = R"([{"role":"user","content":"Compute 6*7."}])";
    req.tools_json = "[]";
    req.tool_choice = MiniWideToolChoice::none;
    req.draw_limit = 38;  // ~38 + 38 > 70 -> must reject!
    int caught_status = 0;
    try {
      (void)generate_turn(ctx, std::move(req), false, 407, {}, [] { return true; });
    } catch (const kps::serve::borrowed::WideHttpStatusError& e) {
      caught_status = e.http_status;
    }
    assert(caught_status == 400);
  }
}

void test_c2_cohort_breaks_ping_pong_and_fast_exit() {
  // 1. Reproduce the exact C=2 staggered-start ping-pong condition:
  //    Thread A holds the tape lock for 30ms (simulating solo GPU step 1 after prefill_last).
  //    Thread B enters submit_coalesced_live at t=5ms while A holds the tape, waits out the 8ms
  //    pre-wait, and blocks on the tape lock. When A releases the tape at t=30ms, A simulates 2ms
  //    of CPU sampling and enters submit_coalesced_live at t=32ms.
  //    With the post-tape coalesce window, B MUST capture A into a K=2 batch instead of
  //    ping-ponging K=1 forever!
  FairTape tape;
  WideDecodeCohort<CohortToken, int> cohort;
  std::atomic<unsigned> active{2};
  std::atomic<int> k2_batches{0};
  std::atomic<int> k1_batches{0};

  std::unique_lock<FairTape> initial_gpu(tape);
  std::thread thread_b([&] {
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
    for (int step = 0; step < 6; ++step) {
      const int rep = cohort.submit_coalesced_live(
          CohortToken{202, step, 0}, [&] { return active.load(); }, 4u, tape,
          [&](const std::vector<CohortToken>& batch) {
            if (batch.size() == 2) ++k2_batches;
            else ++k1_batches;
            std::this_thread::sleep_for(std::chrono::milliseconds(15));
            return std::vector<int>(batch.size(), static_cast<int>(batch.size()));
          },
          std::chrono::milliseconds(8), std::chrono::milliseconds(8));
      assert(rep == 2);
      // Simulate 1-2ms CPU sampling
      std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
  });

  // Thread A holds tape for 30ms (simulating solo step 1), then unlocks, samples 2ms, and joins.
  std::this_thread::sleep_for(std::chrono::milliseconds(30));
  initial_gpu.unlock();
  for (int step = 0; step < 6; ++step) {
    std::this_thread::sleep_for(std::chrono::milliseconds(2));
    const int rep = cohort.submit_coalesced_live(
        CohortToken{101, step, 0}, [&] { return active.load(); }, 4u, tape,
        [&](const std::vector<CohortToken>& batch) {
          if (batch.size() == 2) ++k2_batches;
          else ++k1_batches;
          std::this_thread::sleep_for(std::chrono::milliseconds(15));
          return std::vector<int>(batch.size(), static_cast<int>(batch.size()));
        },
        std::chrono::milliseconds(8), std::chrono::milliseconds(8));
    assert(rep == 2);
  }
  thread_b.join();
  assert(k2_batches.load() == 6);
  assert(k1_batches.load() == 0);

  // 2. notify_target_change() wakes a waiting leader immediately when its sibling exits.
  active.store(2);
  const auto t0 = std::chrono::steady_clock::now();
  std::thread finisher([&] {
    std::this_thread::sleep_for(std::chrono::milliseconds(3));
    active.store(1);
    cohort.notify_target_change();
  });
  const int solo_rep = cohort.submit_coalesced_live(
      CohortToken{303, 1, 0}, [&] { return active.load(); }, 4u, tape,
      [&](const std::vector<CohortToken>& batch) {
        return std::vector<int>(batch.size(), static_cast<int>(batch.size()));
      },
      std::chrono::milliseconds(200), std::chrono::milliseconds(200));
  finisher.join();
  const auto elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
      std::chrono::steady_clock::now() - t0).count();
  assert(solo_rep == 1);
  assert(elapsed_ms < 80);
}

}  // namespace

int main() {
  const auto tok = make_synthetic_inkling_tokenizer();
  const auto ink_vocab = std::make_shared<const kps::keel::NativeInklingVocabulary>(
      kps::keel::build_inkling_constraint_vocabulary(tok));

  test_required_tool_constrained_end_to_end(tok, ink_vocab, /*cut_short=*/false);
  test_required_tool_constrained_end_to_end(tok, ink_vocab, /*cut_short=*/true);
  test_streaming_text_speculative_and_zero_reasoning_budget(tok, ink_vocab);
  test_auto_mode_narration_then_lazy_tool(tok, ink_vocab);
  test_ignore_eos_and_tape_error_propagation(tok, ink_vocab);
  test_reasoning_content_and_dynamic_500k_budget(tok, ink_vocab);
  test_c2_cohort_breaks_ping_pong_and_fast_exit();
  test_http_routes_and_answers();
  test_http_keeps_a_page_for_its_owner_only();
  test_http_lanes_are_given_back();
#ifdef ANNUL_WIDE_SIGNED_SCOPE
  test_http_a_seal_outlives_a_refusal();
#endif
  std::cout << "ANNUL_VELLUM_PEER_SMOKE_PASS all=9\n";
  return 0;
}
