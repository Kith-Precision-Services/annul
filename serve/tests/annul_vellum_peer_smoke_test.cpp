// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// End-to-end fake-tape ASan+UBSan smoke test for clean-room annul_vellum_peer.cpp:
// exercises native prompt -> Keel BPE v2 -> NativeInklingConstraintOwner ->
// NativeVellumSampler (greedy + Leviathan speculative + reasoning_budget=0) ->
// VellumStreamParser -> tool-call & streaming-text completion over real pipes.

#define ANNUL_VELLUM_PEER_NO_MAIN 1
#include "../src/annul_vellum_peer.cpp"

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

#if defined(ANNUL_WIDE_HTTP_LAB) && defined(ANNUL_WIDE_SIGNED_SCOPE)
#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#endif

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
    const std::shared_ptr<const kps::keel::NativeInklingVocabulary>& ink_vocab) {
  const std::size_t V = tok.tokens.size();
  const std::string target_output =
      "<|message_model|>read_file<|content_invoke_tool_json|>"
      "{\"name\":\"read_file\",\"args\":{\"path\":\"example.txt\"}}<|end_message|>";
  const auto target_ids = kps::keel::tokenize(tok, target_output, false, true);
  assert(!target_ids.empty());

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
    for (std::size_t step = 0; step < target_ids.size(); ++step) {
      const auto want = static_cast<std::uint32_t>(target_ids[step]);
      const std::uint32_t decoy_tok =
          (step <= 10) ? ink_vocab->content_text_id : id_ctrl_byte;
      const std::optional<std::uint32_t> decoy =
          (want != decoy_tok) ? std::optional<std::uint32_t>(decoy_tok) : std::nullopt;
      const auto row = make_peaked_logits(V, want, 15.0f, decoy, 40.0f);
      write(pipes.exec_out, Kind::logits, row.data(), row.size(), req_id);

      const auto h = read_header_from(pipes.exec_in, req_id);
      if (step + 1 < target_ids.size()) {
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
  req.draw_limit = 256;
  req.accepts_arguments = [](const std::string& name, const std::string& args) {
    return name == "read_file" && args == R"({"path":"example.txt"})";
  };

  const auto res = generate_turn(ctx, std::move(req), false, req_id, {}, [] { return true; },
                                 CacheAddress{1, 1}, /*park_cache=*/true);
  fake_exec.join();

  assert(parked_ok);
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
  assert(streamed == "Checking.");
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
    } catch (const WideTapeError& e) {
      caught_status = e.http_status;
    }
    fake_exec.join();
    assert(caught_status == 503);
  }
}

#if defined(ANNUL_WIDE_HTTP_LAB) && defined(ANNUL_WIDE_SIGNED_SCOPE)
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

std::pair<int, std::string> http_roundtrip(uint16_t port, std::string_view method,
                                           std::string_view target, std::string_view body = {}) {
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
                    " HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n";
  if (!body.empty()) {
    req += "Content-Type: application/json\r\nContent-Length: " +
           std::to_string(body.size()) + "\r\n";
  }
  req += "\r\n";
  req.append(body.data(), body.size());
  size_t off = 0;
  while (off < req.size()) {
    const ssize_t n = ::send(fd, req.data() + off, req.size() - off, 0);
    assert(n > 0);
    off += static_cast<size_t>(n);
  }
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

void test_http_edge_routes_and_aliases() {
  std::vector<uint8_t> secret(32, 0x42);
  auto verifier = std::make_shared<kps::serve::VellumHopVerifier>(
      "inkwell-test-aud",
      std::vector<kps::serve::VellumHopKey>{{"kid0", std::move(secret)}});

  kps::serve::borrowed::WideSeatProps seat_props;
  seat_props.n_ctx = 499968;
  seat_props.n_vocab = 200058;
  seat_props.model_path = "synthetic-recut-t2d.gguf";
  seat_props.chat_template = "{# synthetic jinja #}";
  seat_props.chat_template_sha256 =
      "53a9035f3255945704b5857657cfb00c1165090c0641c4f782a0cbf268cc16dc";
  seat_props.speculative = true;
  kps::serve::borrowed::set_wide_seat_props(std::move(seat_props));

  std::atomic<bool> force_503{false};
  std::atomic<bool> force_over_ctx_400{false};
  std::atomic<bool> emit_reasoning_flag{false};
  auto run_once = [&](MiniWideToolInput input, uint64_t, WideCachePlacement,
                      const std::function<bool()>&,
                      const std::function<bool()>&) -> MiniWideToolResult {
    if (force_503.load()) {
      throw kps::serve::borrowed::WideHttpStatusError(503, "active pool exhausted");
    }
    if (force_over_ctx_400.load()) {
      throw kps::serve::borrowed::WideHttpStatusError(
          400, "rendered tool prompt exceeds the admitted wide context after decode reserve");
    }
    const auto& ext = kps::serve::borrowed::current_wide_turn_extras();
    std::string rc;
    if (emit_reasoning_flag.load()) {
      rc = "Think step.";
      if (input.stream && ext.emit_reasoning) {
        assert(ext.emit_reasoning("Think step."));
      }
      if (input.stream && input.emit_text) {
        assert(input.emit_text("ok"));
      }
    }
    kps::serve::borrowed::record_wide_turn_timings(/*draft_n=*/4u, /*draft_n_accepted=*/3u,
                                                   /*decode_seconds=*/0.1, rc);
    std::string reply = ext.raw_completion ? ("raw:" + ext.raw_prompt)
                                           : (ext.ignore_eos ? "noeos" : "ok");
    return {{}, 16u, 5u, 0.02, 0.12, 0u, {}, std::move(reply),
            ext.ignore_eos ? "length" : "stop"};
  };

  for (unsigned lanes : {1u, 4u}) {
    const uint16_t port = pick_free_loopback_port();
    std::thread server([&] {
      const int rc = kps::serve::borrowed::serve_mini_wide_tool_lab(
          port, lanes, /*request_limit=*/0, run_once, "", verifier,
          "inkwell-small2-mixa-recut-t2d-serve-annul-v6-node0", /*draw_budget=*/256,
          "127.0.0.1");
      assert(rc == 0);
    });

    const auto [hs, hb] = http_roundtrip(port, "GET", "/health");
    assert(hs == 200 && hb.find("\"status\":\"listening\"") != std::string::npos);

    const auto [ps, pb] = http_roundtrip(port, "GET", "/props");
    assert(ps == 200);
    assert(pb.find("\"total_slots\":" + std::to_string(lanes)) != std::string::npos);
    assert(pb.find("\"n_ctx\":499968") != std::string::npos);
    assert(pb.find("53a9035f3255945704b5857657cfb00c1165090c0641c4f782a0cbf268cc16dc") !=
           std::string::npos);

    const auto [ss, sb] = http_roundtrip(port, "GET", "/slots");
    assert(ss == 200 && sb.find("\"n_ctx\":499968") != std::string::npos);

    const auto [ms, mb] = http_roundtrip(port, "GET", "/v1/models");
    assert(ms == 200 &&
           mb.find("inkwell-small2-mixa-recut-t2d-serve-annul-v6-node0") != std::string::npos &&
           mb.find("inkwell-small2-mixa-bearer01-serve-annul-v6-node0") != std::string::npos);

    if (lanes == 1u) {
      // Legacy wire alias, recut-t2d alias, omitted model, ignore_eos, timings, /completion, 503:
      const auto [c1s, c1b] = http_roundtrip(
          port, "POST", "/v1/chat/completions",
          R"({"model":"inkwell-small2-mixa-bearer01-serve-annul-v6-node0","messages":[{"role":"user","content":"hi"}]})");
      assert(c1s == 200 && c1b.find("\"predicted_n\":5") != std::string::npos &&
             c1b.find("\"draft_n\":4") != std::string::npos &&
             c1b.find("\"draft_n_accepted\":3") != std::string::npos &&
             c1b.find("\"predicted_per_second\":50.0") != std::string::npos &&
             c1b.find("\"prompt_per_second\":800.0") != std::string::npos);

      const auto [c2s, c2b] = http_roundtrip(
          port, "POST", "/v1/chat/completions",
          R"({"ignore_eos":true,"messages":[{"role":"user","content":"omitted model"}]})");
      assert(c2s == 200 && c2b.find("\"noeos\"") != std::string::npos &&
             c2b.find("\"length\"") != std::string::npos);

      const auto [r1s, r1b] = http_roundtrip(
          port, "POST", "/completion",
          R"({"prompt":"1+1=","n_predict":8,"temperature":0.0})");
      assert(r1s == 200 && r1b.find("\"raw:1+1=\"") != std::string::npos &&
             r1b.find("\"draft_n\":4") != std::string::npos);

      emit_reasoning_flag.store(true);
      const auto [rc1s, rc1b] = http_roundtrip(
          port, "POST", "/v1/chat/completions",
          R"({"model":"inkwell-small2-mixa-recut-t2d-serve-annul-v6-node0","messages":[{"role":"user","content":"think"}]})");
      assert(rc1s == 200 && rc1b.find("\"reasoning_content\":\"Think step.\"") != std::string::npos &&
             rc1b.find("\"content\":\"ok\"") != std::string::npos);

      const auto [rcs, rcb] = http_roundtrip(
          port, "POST", "/v1/chat/completions",
          R"({"model":"inkwell-small2-mixa-recut-t2d-serve-annul-v6-node0","stream":true,"messages":[{"role":"user","content":"stream think"}]})");
      assert(rcs == 200 && rcb.find("\"reasoning_content\":\"Think step.\"") != std::string::npos &&
             rcb.find("\"content\":\"ok\"") != std::string::npos);
      emit_reasoning_flag.store(false);

      force_503.store(true);
      const auto [es, eb] = http_roundtrip(
          port, "POST", "/v1/chat/completions",
          R"({"model":"inkwell-small2-mixa-recut-t2d-serve-annul-v6-node0","messages":[{"role":"user","content":"busy"}]})");
      assert(es == 503 && eb.find("active pool exhausted") != std::string::npos);
      force_503.store(false);

      force_over_ctx_400.store(true);
      const auto [ocs, ocb] = http_roundtrip(
          port, "POST", "/v1/chat/completions",
          R"({"model":"inkwell-small2-mixa-recut-t2d-serve-annul-v6-node0","messages":[{"role":"user","content":"too long"}]})");
      assert(ocs == 400 && ocb.find("admitted wide context") != std::string::npos);
      force_over_ctx_400.store(false);
    }

    std::raise(SIGTERM);
    server.join();
  }
}
#endif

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
    } catch (const WideTapeError& e) {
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

  test_required_tool_constrained_end_to_end(tok, ink_vocab);
  test_streaming_text_speculative_and_zero_reasoning_budget(tok, ink_vocab);
  test_auto_mode_narration_then_lazy_tool(tok, ink_vocab);
  test_ignore_eos_and_tape_error_propagation(tok, ink_vocab);
  test_reasoning_content_and_dynamic_500k_budget(tok, ink_vocab);
  test_c2_cohort_breaks_ping_pong_and_fast_exit();
#if defined(ANNUL_WIDE_HTTP_LAB) && defined(ANNUL_WIDE_SIGNED_SCOPE)
  test_http_edge_routes_and_aliases();
  std::cout << "ANNUL_VELLUM_PEER_SMOKE_PASS all=7\n";
#else
  std::cout << "ANNUL_VELLUM_PEER_SMOKE_PASS all=6\n";
#endif
  return 0;
}
