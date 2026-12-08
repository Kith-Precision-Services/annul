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
#include <cstring>
#include <fcntl.h>
#include <iostream>
#include <string>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <vector>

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

}  // namespace

int main() {
  const auto tok = make_synthetic_inkling_tokenizer();
  const auto ink_vocab = std::make_shared<const kps::keel::NativeInklingVocabulary>(
      kps::keel::build_inkling_constraint_vocabulary(tok));

  test_required_tool_constrained_end_to_end(tok, ink_vocab);
  test_streaming_text_speculative_and_zero_reasoning_budget(tok, ink_vocab);
  test_auto_mode_narration_then_lazy_tool(tok, ink_vocab);
  std::cout << "ANNUL_VELLUM_PEER_SMOKE_PASS all=3\n";
  return 0;
}
