// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// The Muse serve from request JSON to its scheduler, over a tiny in-memory model: whose page a request takes.

#define main annul_muse_serve_main
#include "../src/annul_muse_serve.cpp"
#undef main

#include "../../keel/tests/muse_tiny_model.hpp"

#include <cassert>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <cstdio>
#include <cstdlib>
#include <functional>

namespace {

// One token a byte, and Muse's control tokens.
kps::keel::TokenizerTable byte_tokenizer() {
  kps::keel::TokenizerTable t;
  t.model = "gpt2";
  t.pre = "gpt-4o";
  const auto add = [&](std::string piece, kps::keel::TokenType type) {
    t.tokens.push_back(std::move(piece));
    t.token_types.push_back(static_cast<uint8_t>(type));
  };
  uint32_t extra = 256;
  for (uint32_t b = 0; b < 256; ++b) {
    const bool direct = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || b >= 174;
    const uint32_t cp = direct ? b : extra++;
    std::string s;
    if (cp < 0x80) {
      s.push_back(static_cast<char>(cp));
    } else {
      s.push_back(static_cast<char>(0xC0 | (cp >> 6)));
      s.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    }
    add(std::move(s), kps::keel::TokenType::Normal);
  }
  add("th", kps::keel::TokenType::Normal);
  t.bpe_ranks.emplace("t h", 0);
  for (const char* c : {"<|begin_of_text|>", "<|start|>", "<|message|>", "<|eom|>", "<|eot|>", "<|end_of_text|>"}) {
    add(c, kps::keel::TokenType::Control);
  }
  finalize_tokenizer_table(&t);
  assert(t.loaded && t.encode_ready);
  return t;
}

const kps::keel::TokenizerTable& tokenizer() {
  static const auto tok = byte_tokenizer();
  return tok;
}

// The request body a caller posts: its system words, then user and assistant by turns.
std::string body(const std::string& system, const std::vector<std::string>& turns, int max_tokens = 3) {
  std::string j = R"({"temperature":0,"max_tokens":)" + std::to_string(max_tokens) +
                  R"(,"messages":[{"role":"system","content":")" + system + "\"}";
  for (size_t i = 0; i < turns.size(); ++i) {
    j += std::string(R"(,{"role":")") + (i % 2 == 0 ? "user" : "assistant") + R"(","content":")" + turns[i] + "\"}";
  }
  return j + "]}";
}

std::string words(size_t n, int seed) {
  std::string w;
  for (size_t i = 0; i < n; ++i) w.push_back(static_cast<char>('a' + (i * 7u + static_cast<size_t>(seed) * 11u) % 26u));
  return w;
}

struct Asked {
  int32_t warm{0};    // tokens the request found on the slot it took
  int32_t prompt{0};
  int32_t first_message_end{0};
};

// `hangs_up`: asked by the scheduler whether the caller has gone, as the HTTP edge answers it.
Asked ask(MuseScheduler& sched, const std::string& json, std::function<bool()> hangs_up = {}, const CliOptions& how = {}) {
  static uint64_t seq = 0;
  auto req = parse_openai_chat_request(json, how);
  auto enc = encode_prompt(tokenizer(), req);
  auto job = std::make_shared<MuseJob>("t", ++seq, std::move(enc.toks), std::move(req), MuseToolConstraint{});
  job->first_message_end = enc.first_message_end;
  job->transport_cancelled = hangs_up;
  sched.enqueue(job);
  std::unique_lock<std::mutex> lk(job->mu);
  job->cv.wait(lk, [&] { return job->finished; });
  assert(job->failed == static_cast<bool>(hangs_up));
  return {job->cached_toks, static_cast<int32_t>(job->ptoks.size()), job->first_message_end};
}

// `json` as somebody else posts it, or as a call of which nothing may be kept.
std::string with(const std::string& json, const std::string& fields) { return "{" + fields + "," + json.substr(1); }

void test_the_fields_are_read_from_the_body() {
  const auto said = [](const std::string& fields) { return parse_openai_chat_request(with(body("S", {"hi"}), fields), CliOptions{}); };
  const auto plain = parse_openai_chat_request(body("S", {"hi"}), CliOptions{});
  assert(plain.scope_key.empty() && plain.cache_prompt);
  assert(said(R"("scope_key":null,"cache_prompt":null)").scope_key.empty() && said(R"("scope_key":"","cache_prompt":null)").cache_prompt);
  assert(said(R"("scope_key":"a\u0062")").scope_key == "ab" && !said(R"("cache_prompt":false)").cache_prompt);
  assert(plain.cache_ttl_s == 0 && said(R"("cache_ttl_s":null)").cache_ttl_s == 0 && said(R"("cache_ttl_s":1800)").cache_ttl_s == 1800);
  for (const char* wrong : {R"("cache_ttl_s":0)", R"("cache_ttl_s":-5)", R"("cache_ttl_s":"1800")", R"("cache_ttl_s":1.5)", R"("cache_ttl_s":true)", R"("scope_key":7)", R"("scope_key":["a"])", R"("cache_prompt":"false")", R"("cache_prompt":0)"}) {
    bool refused = false;
    try {
      (void)said(wrong);
    } catch (const std::exception&) {
      refused = true;
    }
    assert(refused);  // rather than kept against the caller's word
  }
  std::printf("[PASS] scope_key, cache_prompt and cache_ttl_s are read from the body, and refused when they are neither\n");
}

void test_reasoning_request_and_response_formatting() {
  const auto said = [](const std::string& fields) {
    return parse_openai_chat_request(with(body("S", {"hi"}), fields), CliOptions{});
  };
  const auto r_ex = said(R"("reasoning":{"exclude":true,"effort":"low"})");
  assert(r_ex.exclude_reasoning && r_ex.effort == "low");
  const auto r_min = said(R"("reasoning":{"exclude":false,"effort":"minimal"})");
  assert(!r_min.exclude_reasoning && r_min.effort == "low");
  const auto r_none = said(R"("reasoning":{"effort":"none"})");
  assert(!r_none.exclude_reasoning && r_none.effort == "low");
  assert(said(R"("reasoning_effort":"none")").effort == "low");
  assert(said(R"("reasoning_effort":"minimal")").effort == "low");
  assert(said(R"("chat_template_kwargs":{"reasoning_effort":"none"})").effort == "low");
  assert(said(R"("chat_template_kwargs":{"reasoning_effort":"minimal"})").effort == "low");
  for (const char* bad : {
           R"("reasoning":"bad")",
           R"("reasoning":{"exclude":"true"})",
           R"("reasoning":{"effort":"bogus"})",
           R"("reasoning":{"effort":true})",
       }) {
    bool refused = false;
    try {
      (void)said(bad);
    } catch (const std::exception&) {
      refused = true;
    }
    assert(refused);
  }

  MuseParsedOutput parsed{};
  parsed.reasoning = "thinking carefully";
  parsed.content = "final answer";
  const std::string j_inc = format_muse_chat_completion_json(
      "chatcmpl-1", 1, "muse-openrouter", parsed, "stop", 10, 12, 4, 7, /*exclude_reasoning=*/false);
  assert(j_inc.find(R"("reasoning_content":"thinking carefully")") != std::string::npos);
  assert(j_inc.find(R"("completion_tokens_details":{"reasoning_tokens":7})") != std::string::npos);

  const std::string j_exc = format_muse_chat_completion_json(
      "chatcmpl-2", 2, "muse-openrouter", parsed, "stop", 10, 12, 4, 7, /*exclude_reasoning=*/true);
  assert(j_exc.find("reasoning_content") == std::string::npos);
  assert(j_exc.find(R"("content":"final answer")") != std::string::npos);
  assert(j_exc.find(R"("completion_tokens_details":{"reasoning_tokens":7})") != std::string::npos);

  const std::string j_clamp = format_muse_chat_completion_json(
      "chatcmpl-3", 3, "muse-openrouter", parsed, "stop", 10, 5, 0, 20, /*exclude_reasoning=*/true);
  assert(j_clamp.find(R"("completion_tokens_details":{"reasoning_tokens":5})") != std::string::npos);

  // SSE delta suppression when exclude_reasoning == true, while keeping content, tool_calls, and reasoning_tokens count.
  const std::string raw =
      "<|start|>assistant to=self<|message|>step one and two<|eom|>"
      "<|start|>assistant to=user<|message|>ok<|eom|>"
      "<|start|>assistant to=calc<|message|>{\"a\":1}<|eom|>";
  {
    MuseStreamChannelParser sp;
    std::vector<std::string> ev_exc;
    int32_t tool_idx = 0;
    bool role_sent = false;
    bool had_tool = false;
    for (size_t i = 0; i < raw.size(); i += 3) {
      format_muse_sse_delta_events(
          "chatcmpl-sse-exc", 10, "muse-openrouter",
          sp.feed(std::string_view(raw).substr(i, std::min<size_t>(3, raw.size() - i))),
          tool_idx, role_sent, had_tool, ev_exc, /*exclude_reasoning=*/true);
    }
    format_muse_sse_delta_events(
        "chatcmpl-sse-exc", 10, "muse-openrouter", sp.finish(),
        tool_idx, role_sent, had_tool, ev_exc, /*exclude_reasoning=*/true);
    assert(sp.reasoning_tokens() > 0);
    assert(role_sent && had_tool);
    std::string joined;
    for (const auto& ev : ev_exc) joined += ev;
    assert(joined.find("reasoning_content") == std::string::npos);
    assert(joined.find(R"("role":"assistant")") != std::string::npos);
    assert(joined.find(R"("content":"")") == std::string::npos);
    assert(joined.find(R"("content":"o")") != std::string::npos);
    assert(joined.find(R"("content":"k")") != std::string::npos);
    assert(joined.find(R"("tool_calls":[)") != std::string::npos);
  }
  {
    MuseStreamChannelParser sp;
    std::vector<std::string> ev_inc;
    int32_t tool_idx = 0;
    bool role_sent = false;
    bool had_tool = false;
    format_muse_sse_delta_events(
        "chatcmpl-sse-inc", 11, "muse-openrouter", sp.feed(raw),
        tool_idx, role_sent, had_tool, ev_inc, /*exclude_reasoning=*/false);
    format_muse_sse_delta_events(
        "chatcmpl-sse-inc", 11, "muse-openrouter", sp.finish(),
        tool_idx, role_sent, had_tool, ev_inc, /*exclude_reasoning=*/false);
    assert(sp.reasoning_tokens() >= 1);
    std::string joined;
    for (const auto& ev : ev_inc) joined += ev;
    assert(joined.find(R"("reasoning_content":"step one and two")") != std::string::npos);
  }
  // Short token-by-token thought fully buffered inside kGuard=7u must still count exact tokens.
  {
    MuseStreamChannelParser sp;
    (void)sp.feed("<|start|>assistant to=self<|message|>");
    (void)sp.feed("4");
    (void)sp.feed(" + ");
    (void)sp.feed("4");
    const auto tail = sp.feed("<|eom|>");
    assert(tail.reasoning == "4 + 4");
    (void)sp.finish();
    assert(sp.reasoning_tokens() == 3);
  }
  std::printf("[PASS] reasoning.exclude, reasoning.effort, and completion_tokens_details.reasoning_tokens\n");
}

void test_ferry_weight_identity_signature() {
  namespace fs = std::filesystem;
  using E = kps::keel::MuseGlimmerEngine;

  const fs::path tmp_root = fs::temp_directory_path() / "annul_ferry_weight_sig_test";
  std::error_code ec;
  fs::remove_all(tmp_root, ec);
  const fs::path dir_a = tmp_root / "host_a" / "weights";
  const fs::path dir_b = tmp_root / "host_b" / "nested" / "weights";
  fs::create_directories(dir_a, ec);
  fs::create_directories(dir_b, ec);

  auto write_blob = [](const fs::path& p, std::string_view prefix, size_t size) {
    std::ofstream ofs(p, std::ios::binary);
    std::vector<uint8_t> data(size, 0x5Au);
    std::memcpy(data.data(), prefix.data(), std::min(prefix.size(), size));
    ofs.write(reinterpret_cast<const char*>(data.data()), static_cast<std::streamsize>(data.size()));
    assert(ofs.good());
  };

  const fs::path gguf_a = dir_a / "model.mixa.gguf";
  const fs::path gguf_b = dir_b / "model.mixa.gguf";
  const fs::path gguf_other = dir_a / "model_alt.mixa.gguf";
  const fs::path loop_a = dir_a / "loop-v2.gguf";
  const fs::path loop_b = dir_b / "loop-v2.gguf";
  write_blob(gguf_a, "GGUF-CROWN-V2", 70000u);
  write_blob(gguf_b, "GGUF-CROWN-V2", 70000u);
  write_blob(gguf_other, "GGUF-STOCK-V1", 70000u);
  write_blob(loop_a, "LOOP-V2-SIDECAR", 4096u);
  write_blob(loop_b, "LOOP-V2-SIDECAR", 4096u);

  auto sig_for = [](const kps::keel::MuseInitOptions& o) {
    E eng;
    std::string err;
    assert(eng.init(o, err));
    return eng.ferry_arch_geom_sig();
  };

  kps::keel::MuseInitOptions opts_a{};
  opts_a.mixa_gguf_path = gguf_a.string();
  opts_a.loop_sidecar_path = loop_a.string();
  opts_a.weight_mode = kps::keel::MuseWeightMode::MixA;
  opts_a.loop_passes = 3;
  opts_a.loop_min_passes = 2;
  opts_a.loop_exit_eps = 0.05f;

  kps::keel::MuseInitOptions opts_b = opts_a;
  opts_b.mixa_gguf_path = gguf_b.string();
  opts_b.loop_sidecar_path = loop_b.string();

  const uint64_t sig_a = sig_for(opts_a);
  const uint64_t sig_b = sig_for(opts_b);
  assert(sig_a == sig_b);  // Identical GGUF + loop contents across different host dirs MUST match

  kps::keel::MuseInitOptions opts_diff_gguf = opts_a;
  opts_diff_gguf.mixa_gguf_path = gguf_other.string();
  assert(sig_for(opts_diff_gguf) != sig_a);

  kps::keel::MuseInitOptions opts_diff_loop_passes = opts_a;
  opts_diff_loop_passes.loop_passes = 4;
  assert(sig_for(opts_diff_loop_passes) != sig_a);

  kps::keel::MuseInitOptions opts_diff_eps = opts_a;
  opts_diff_eps.loop_exit_eps = 0.10f;
  assert(sig_for(opts_diff_eps) != sig_a);

  kps::keel::MuseInitOptions opts_diff_mode = opts_a;
  opts_diff_mode.mixa_gguf_path.clear();
  opts_diff_mode.weight_mode = kps::keel::MuseWeightMode::Had128S4;
  assert(sig_for(opts_diff_mode) != sig_a);

  // Verify cached signature does not re-read disk after first computation
  {
    E cached_eng;
    std::string err;
    assert(cached_eng.init(opts_a, err));
    const uint64_t first = cached_eng.ferry_arch_geom_sig();
    fs::remove_all(tmp_root, ec);
    const uint64_t second = cached_eng.ferry_arch_geom_sig();
    assert(first == second && first == sig_a);
  }
  fs::remove_all(tmp_root, ec);
  std::printf("[PASS] ferry_arch_geom_sig folds weight identity, matches across host dirs, and caches\n");

  // Split-KV backend/elastic-KV layout guard: any non-Metal elastic_kv (AQL/CUDA/ZE) must be skipped cleanly.
  assert(!E::ferry_split_kv_backend_supported(/*elastic_kv=*/true, /*is_aql=*/true, /*is_metal=*/false, 1u));
  assert(!E::ferry_split_kv_backend_supported(/*elastic_kv=*/true, /*is_aql=*/true, /*is_metal=*/false, 16u));
  assert(!E::ferry_split_kv_backend_supported(/*elastic_kv=*/true, /*is_aql=*/false, /*is_metal=*/false, 1u));
  assert(!E::ferry_split_kv_backend_supported(/*elastic_kv=*/true, /*is_aql=*/false, /*is_metal=*/false, 4u));
  assert(E::ferry_split_kv_backend_supported(/*elastic_kv=*/false, /*is_aql=*/true, /*is_metal=*/false, 1u));
  assert(E::ferry_split_kv_backend_supported(/*elastic_kv=*/false, /*is_aql=*/false, /*is_metal=*/false, 1u));
  assert(E::ferry_split_kv_backend_supported(/*elastic_kv=*/true, /*is_aql=*/false, /*is_metal=*/true, 1u));
  assert(E::ferry_split_kv_backend_supported(/*elastic_kv=*/true, /*is_aql=*/false, /*is_metal=*/true, 16u));
  std::printf("[PASS] ferry_split_kv_backend_supported refuses non-Metal elastic KV\n");
}

void test_the_word_map_keeps_owners_apart() {
  using kps::serve::NgramMapPool;
  const auto hers = NgramMapPool::owner_key("her"), his = NgramMapPool::owner_key("him");
  assert(NgramMapPool::owner_key("") == 0u && hers != 0u && his != 0u && hers != his);
  NgramMapPool pool;
  std::vector<int32_t> said;
  for (int32_t i = 0; i < 64; ++i) said.push_back(1000 + i);
  pool.ingest(said, hers);
  const auto offered = [&](uint64_t owner) {
    kps::serve::NgramSessionState st{.owner = owner};
    st.reset();
    std::vector<int32_t> out;
    return pool.propose_linear(std::span<const int32_t>(said).first(20), 20, 40, st, out);
  };
  assert(offered(hers) > 0 && offered(his) == 0 && offered(0u) == 0);
  pool.ingest(said);
  assert(offered(0u) > 0 && offered(his) == 0);
  std::printf("[PASS] the word map offers an owner only what that owner was told\n");
}

void test_a_page_meets_only_its_owner_here(MuseScheduler& sched) {
  const auto mine = body("S", {words(600, 40)});
  const auto as = [&](const std::string& fields) { return ask(sched, with(mine, fields)).warm; };
  const int32_t all = ask(sched, with(mine, R"("scope_key":"a")")).prompt - 1;
  assert(as(R"("scope_key":"a")") == all);
  assert(as(R"("scope_key":"b")") == 0 && as(R"("scope_key":"b")") == all);
  assert(ask(sched, mine).warm == 0 && as(R"("scope_key":"")") == all && as(R"("scope_key":null)") == all);
  assert(as(R"("scope_key":"a")") == all);  // still hers
  std::printf("[PASS] the same words find a page only under the same owner\n");
}

void test_a_page_goes_when_its_own_time_is_up(MuseScheduler& sched) {
  const auto hers = body("S", {words(600, 60)}), his = body("S", {words(600, 61)});
  const auto wait = [] { std::this_thread::sleep_for(std::chrono::milliseconds(5600)); };
  const int32_t all = ask(sched, with(hers, R"("cache_ttl_s":4)")).prompt - 1;
  assert(ask(sched, his).warm < 40 && ask(sched, with(hers, R"("cache_ttl_s":4)")).warm == all);
  wait();
  assert(ask(sched, with(hers, R"("cache_ttl_s":4)")).warm < 40 && ask(sched, his).warm == all);
  assert(ask(sched, hers).warm == all);  // the last call asked for no less than everybody has
  wait();
  assert(ask(sched, hers).warm == all);
  std::printf("[PASS] a page goes when its own time is up, and the next call sets it again\n");
}

// One owner, one opening, two kinds of time. His talk was kept with none given; others start from it and go on from the
// whole of it with half an hour. They neither take his page, nor shorten it, nor lengthen theirs by it. `parked`: it waits
// in host memory by then.
void test_his_talk_outlives_those_who_start_from_it(kps::keel::MuseGlimmerEngine& engine, MuseScheduler& sched, bool parked, const char* where) {
  const auto later = [&](int32_t seconds) {
    engine.put_clock_forward_for_test(seconds);
    std::this_thread::sleep_for(std::chrono::milliseconds(1600));
  };
  const auto kept_of = [&](const std::string& json) {  // the most any page holds of these words, whoever may take it
    const auto req = parse_openai_chat_request(json, CliOptions{});
    const auto toks = encode_prompt(tokenizer(), req).toks;
    int32_t most = engine.standby_prefix_len(toks);
    for (const auto& s : engine.slot_snapshots()) most = std::max(most, engine.reusable_prefix_len(s.id, toks, /*may_draft=*/false));
    return most;
  };
  const std::string brief = R"("cache_ttl_s":1800)", said = words(700, 80), more = words(300, 81);
  const auto his = body("S", {said}), his_next = body("S", {said, "abc", "and then"});
  const auto same_opening = body("S", {said.substr(0, 400) + words(300, 82)}), all_and_more = body("S", {said, "xyz", more});
  const int32_t all = ask(sched, his).prompt - 1;
  if (parked) later(121);
  assert(engine.standby_stats().copies == (parked ? 1 : 0));
  (void)ask(sched, with(same_opening, brief));
  const int32_t hers = ask(sched, with(all_and_more, brief)).prompt - 1;
  assert(kept_of(his) == all && kept_of(all_and_more) == hers && kept_of(same_opening) > 400);
  later(31 * 60);
  assert(kept_of(his) == all);                                                    // whole
  assert(kept_of(all_and_more) < hers - 200 && kept_of(same_opening) < 460);      // of hers only what he has said himself
  later(28 * 3600);
  assert(kept_of(his) == all && ask(sched, his_next).warm > all - 60);            // and with all its time
  later(29 * 3600 + 60);
  assert(kept_of(his) < 40);
  // The other way round: who gives no time may go on in a page that had half an hour, and then it has the long time.
  (void)ask(sched, with(his, brief));
  assert(ask(sched, his_next).warm > all - 60);
  later(2 * 3600);
  assert(kept_of(his_next) > all - 60);
  std::printf("[PASS] a talk outlives those who start from it with less time (%s)\n", where);
}

// Her page is parked and has a minute. She is back within it, but the only lane is at work for longer than that.
void test_no_page_runs_out_while_its_caller_waits(kps::keel::MuseGlimmerEngine& engine, MuseScheduler& sched) {
  const auto post = [&](const std::string& json) {
    static uint64_t seq = 900000;
    auto req = parse_openai_chat_request(json, CliOptions{});
    auto enc = encode_prompt(tokenizer(), req);
    auto job = std::make_shared<MuseJob>("waits", ++seq, std::move(enc.toks), std::move(req), MuseToolConstraint{});
    job->first_message_end = enc.first_message_end;
    sched.enqueue(job);
    return job;
  };
  const auto done = [](const std::shared_ptr<MuseJob>& job) {
    std::unique_lock<std::mutex> lk(job->mu);
    job->cv.wait(lk, [&] { return job->finished; });
  };
  const auto pause = [](int ms) { std::this_thread::sleep_for(std::chrono::milliseconds(ms)); };
  const auto hers = with(body("S", {words(700, 60)}), R"("cache_ttl_s":60)");
  const int32_t all = ask(sched, hers).prompt;
  for (int i = 0; i < 400 && engine.standby_stats().copies == 0; ++i) pause(20);
  assert(engine.standby_stats().copies == 1);
  const auto busy = post(body("Other", {words(300, 9)}, 15000));  // longer than the test looks on, on any card
  while (busy->n_gen < 20) pause(2);
  const auto next = post(hers);
  pause(100);
  engine.put_clock_forward_for_test(100);
  pause(600);
  const bool waited = !busy->finished && next->n_gen == 0;
  busy->cancelled = true;
  done(busy), done(next);
  assert(waited && next->cached_toks == all - 1);
  std::printf("[PASS] no page runs out while its caller waits\n");
}

// Where every lane is taken, the page whose time ends first makes way. Hers was used a moment ago and has half an hour,
// the others are older and named no time: with all the serve allows they outlast her, with its default they do not.
void test_who_names_no_time_gets_the_default(MuseScheduler& sched, const CliOptions& how, int32_t lanes) {
  const auto page = [](int seed) { return body("S", {words(700, seed)}); };
  const auto asks = [&](const std::string& json) { return ask(sched, json, {}, how); };
  const auto hers = with(page(70), R"("cache_ttl_s":1800)");
  for (int32_t i = 1; i < lanes; ++i) (void)asks(page(70 + i));
  const int32_t all = asks(hers).prompt - 1;
  (void)asks(page(70 + lanes));
  const bool kept = asks(hers).warm == all;
  assert(kept == (how.slot_idle_default_s > 0));
  std::printf("[PASS] %s\n", kept ? "with a default, a page in use stays and an old one that named no time goes"
                                  : "without one, who names no time outlasts a page in use");
}

// While she reads, a stream says how far she is, as a comment that clients pass over; an answer's own words go first.
void test_a_silent_stream_says_it_is_alive() {
  const auto a_job = [] { return std::make_shared<MuseJob>("alive", 1, std::vector<int32_t>(40, 7), ParsedChatRequest{}, MuseToolConstraint{}); };
  std::string said;
  const auto job = a_job();
  MuseJobSseStream stream(job, {}, /*alive_s=*/1);
  assert(stream.next(&said) && said == ": reading 0 of 40 tokens\n\n");
  job->prefill_st.total_new = 30, job->prefill_st.off = 12;
  job->note_read();
  assert(stream.next(&said) && said == ": reading 22 of 40 tokens\n\n");
  job->prefill_st.off = 30;
  job->note_read();
  assert(stream.next(&said) && said == ": writing\n\n");
  {
    std::lock_guard<std::mutex> lk(job->mu);
    job->sse_queue.push_back("data: 1\n\n");
    job->finished = true;
  }
  assert(stream.next(&said) && said == "data: 1\n\n" && !stream.next(&said));
  const auto quiet = a_job();
  MuseJobSseStream as_before(quiet);  // off: nothing but the answer, however long it takes
  std::thread later([&] {
    std::this_thread::sleep_for(std::chrono::milliseconds(1300));
    std::lock_guard<std::mutex> lk(quiet->mu);
    quiet->sse_queue.push_back("data: 2\n\n");
  });
  assert(as_before.next(&said) && said == "data: 2\n\n");
  later.join();
  std::printf("[PASS] a silent stream says how far she has read, when it is asked to\n");
}

void test_what_cannot_be_answered_is_refused() {
  const auto refused = [](const std::string& json, const char* why) {
    try {
      (void)parse_openai_chat_request(json, CliOptions{});
    } catch (const std::exception& e) {
      return std::string(e.what()).find(why) != std::string::npos;
    }
    return false;
  };
  assert(refused(R"({"messages":[]})", "messages is empty") && refused(with(body("S", {"hi"}), R"("n":2)"), "n must be 1"));
  for (const char* n : {R"("n":1)", R"("n":null)"}) (void)parse_openai_chat_request(with(body("S", {"hi"}), n), CliOptions{});
  std::printf("[PASS] no messages, or more than one answer, is refused and not passed over\n");
}

// Six talks idle for longer than their lanes' second. With room on the card all stay where they are and host memory holds
// none; where the room is nearly full, or by the clock alone, they move out. Every one is there when its caller is back.
void test_talks_stay_on_a_card_with_room(kps::keel::MuseGlimmerEngine& engine, MuseScheduler& sched, bool stay) {
  const auto page = [](int i) { return body("S", {words(900, 100 + i)}); };
  std::vector<int32_t> all;
  for (int i = 0; i < 6; ++i) all.push_back(ask(sched, page(i)).prompt - 1);
  std::this_thread::sleep_for(std::chrono::milliseconds(4500));  // a second idle, and one lane a quarter of a second
  const auto st = engine.standby_stats();
  std::printf("       room %zu KB, in use %zu KB, %llu moved out\n", engine.kv_pool_limit_bytes() >> 10, engine.kv_resident_bytes() >> 10,
              static_cast<unsigned long long>(st.moved));
  std::fflush(stdout);
  assert((st.moved == 0) == stay && (engine.kv_resident_bytes() > 0 || !stay));
  for (int i = 0; i < 6; ++i) assert(ask(sched, page(i)).warm == all[static_cast<size_t>(i)]);
  std::printf("[PASS] %s\n", stay ? "idle talks stay on a card that has room" : "idle talks move out where the card is short of room, or by the clock alone");
}

void test_the_idle_switch_means_one_thing() {
  int32_t s = -7;
  using kps::keel::parse_slot_idle_ttl;
  assert(parse_slot_idle_ttl("0", s) && s == 0 && parse_slot_idle_ttl("1800", s) && s == 1800);
  assert(parse_slot_idle_ttl("never", s) && s == kps::keel::kNeverIdleS);
  for (const char* wrong : {"", "-1", "12h", "Never", "1e3", " 5", "2592001", "99999999999"}) assert(!parse_slot_idle_ttl(wrong, s));
  assert(s == kps::keel::kNeverIdleS);
  std::printf("[PASS] the idle switch takes seconds, 0 or never, and nothing else\n");
  const auto started = [](const char* v, CliOptions& how) {
    const char* argv[] = {"annul_muse_serve", "--serve", "--slot-idle-default-s", v};
    std::string err;
    return parse_cli(4, const_cast<char**>(argv), how, err) || err.find("--slot-idle-default-s") == std::string::npos;
  };
  CliOptions how;
  assert(how.slot_idle_default_s == 0 && started("1800", how) && how.slot_idle_default_s == 1800);
  for (const char* wrong : {"0", "never", "-1", "", "30m", "2592001"}) assert(!started(wrong, how));
  const auto time_of = [&](const std::string& fields) { return parse_openai_chat_request(with(body("S", {"hi"}), fields), how).cache_ttl_s; };
  assert(time_of(R"("cache_ttl_s":null)") == 1800 && time_of(R"("cache_ttl_s":60)") == 60 && time_of(R"("cache_ttl_s":104400)") == 104400);
  std::printf("[PASS] a call that names no time gets the serve's default, and one that does its own\n");
}

// 0 keeps nothing once an answer has ended. With "never" a page is there after years.
void test_nothing_kept_or_never_given_up(kps::keel::MuseGlimmerEngine& engine, MuseScheduler& sched, const CliOptions& how) {
  const auto json = body("S", {words(700, 60)});
  const auto again = [&] {
    auto req = parse_openai_chat_request(json, how);
    auto enc = encode_prompt(tokenizer(), req);
    auto job = std::make_shared<MuseJob>("idle", 1, std::move(enc.toks), std::move(req), MuseToolConstraint{});
    job->first_message_end = enc.first_message_end;
    sched.enqueue(job);
    std::unique_lock<std::mutex> lk(job->mu);
    job->cv.wait(lk, [&] { return job->finished; });
    return job->cached_toks;
  };
  const bool nothing = how.slot_idle_ttl_s == 0;
  assert(again() == 0);
  engine.put_clock_forward_for_test(nothing ? 0 : 5 * 365 * 86400);
  std::this_thread::sleep_for(std::chrono::milliseconds(1600));
  if (nothing) {
    for (const auto& s : engine.slot_snapshots()) assert(s.kv_resident_bytes == 0 && engine.slot_pos(s.id) == 0);
    assert(engine.standby_stats().copies == 0);
  }
  assert((again() > 600) == !nothing);
  std::printf("[PASS] %s\n", nothing ? "0 keeps nothing once an answer has ended" : "with never, a page is there after years");
}

// Whatever a call that keeps nothing meets, and however it ends, the next caller of the same owner finds none of it.
void test_a_call_that_keeps_nothing_here(kps::keel::MuseGlimmerEngine& engine, MuseScheduler& sched) {
  const std::string never = R"("scope_key":"a","cache_prompt":false)", hers = R"("scope_key":"a")";
  const auto kept = [&] {  // once the lane of the last call has been seen to
    const auto lanes = [&] {
      int32_t busy = 0;
      for (const auto& s : engine.slot_snapshots()) busy += s.pos > 0;
      return busy;
    };
    int32_t n = lanes();
    for (int i = 0; i < 40; ++i) {
      std::this_thread::sleep_for(std::chrono::milliseconds(50));
      n = lanes();
    }
    const auto st = engine.standby_stats();
    const std::string health = sched.health_json();
    const size_t at = health.find("\"ngram_words_kept\":");
    assert(at != std::string::npos);
    return std::tuple(n, st.copies, st.marks, st.bytes, st.mark_bytes, health.substr(at, health.find(',', at) - at));
  };
  const auto page = body("S", {words(600, 50)}, /*max_tokens=*/24);
  const int32_t all = ask(sched, with(page, hers)).prompt - 1;
  const auto before = kept();
  assert(ask(sched, with(page, never)).warm == 0);            // it is read nothing, though her page is there
  assert(kept() == before);
  assert(ask(sched, with(page, hers)).warm == all);           // and her page is still there
  const auto other = body("S", {words(600, 51)}, /*max_tokens=*/24);
  const auto with_page = kept();
  assert(ask(sched, with(other, never)).warm == 0 && ask(sched, with(other, never)).warm == 0);
  assert(kept() == with_page);
  for (const int gone_after : {2, 12}) {                      // hung up while it was read, and while it was answered
    int seen = 0;
    (void)ask(sched, with(body("S", {words(1100, 52)}, /*max_tokens=*/400), never), [&] { return ++seen > gone_after; });
    assert(seen > gone_after && kept() == with_page);
  }
  assert(ask(sched, with(other, hers)).warm < 40 && ask(sched, with(body("S", {words(1100, 52)}), hers)).warm < 40);  // only the template
  std::printf("[PASS] nothing of a call that keeps nothing is found afterwards, whether it was answered or hung up\n");
}

// A step that fails for any other reason than memory may have written rows nobody counted. What the failure is made of
// here: between two steps the lane is filled to its last word, so the next step has no room and says so.
void test_a_step_that_fails_empties_its_lane(kps::keel::MuseGlimmerEngine& engine, MuseScheduler& sched, int32_t ctx) {
  const auto page = body("S", {words(600, 70)}, /*max_tokens=*/64);
  int asked = 0;
  bool filled = false;
  auto req = parse_openai_chat_request(page, CliOptions{});
  auto enc = encode_prompt(tokenizer(), req);
  auto job = std::make_shared<MuseJob>("f", 9001, enc.toks, std::move(req), MuseToolConstraint{});
  job->first_message_end = enc.first_message_end;
  job->transport_cancelled = [&] {  // the scheduler asks this between its steps, on its own thread
    if (++asked < 12 || filled) return false;
    for (int32_t s = 0; s < 4; ++s) {
      if (engine.slot_pos(s) < static_cast<int32_t>(enc.toks.size())) continue;
      const std::vector<int32_t> rest(static_cast<size_t>(ctx - engine.slot_pos(s)), 9);
      int32_t next = 0;
      std::string err;
      assert(engine.prefill_slot(s, rest, next, nullptr, err) && engine.slot_pos(s) == ctx);
      filled = true;
    }
    return false;
  };
  sched.enqueue(job);
  {
    std::unique_lock<std::mutex> lk(job->mu);
    job->cv.wait(lk, [&] { return job->finished; });
  }
  assert(filled && job->failed && job->http_status == 503);
  assert(ask(sched, page).warm < 40);  // only the template: nothing of that lane is gone on from
  std::printf("[PASS] a step that fails empties its lane\n");
}

// One caller alone, whose answer outgrows the pool: 507, but what she had been read is sound, and she may ask for less.
// Cards hand memory out in blocks, some of them large, so the pool is cut to hold her page to the end of a block and
// half of the next.
void test_memory_that_runs_out_costs_no_page(const std::vector<uint8_t>& blob, const kps::keel::MuseGlimmerArchConfig& arch, const char* hsaco) {
#if !ANNUL_MUSE_HAS_GPU
  (void)blob; (void)arch; (void)hsaco;
  std::printf("[SKIP] elastic KV pool OOM test requires a GPU backend\n");
  return;
#else
  using Engine = kps::keel::MuseGlimmerEngine;
  constexpr int32_t kCtx = 32000;
  const auto on_a_seat = [&](size_t pool, auto&& test) {
    kps::keel::muse_test::run_isolated([&] {
      kps::keel::MuseInitOptions init{};
      init.max_ctx = kCtx;
      init.max_batch = 512;
      init.max_slots = 2;
      init.elastic_kv = true;
      init.kv_pool_bytes = pool;
      init.kv_standby_idle_s = 0;
      if (hsaco) init.hsaco_path = hsaco;
      std::string err;
      Engine engine;
      if (!engine.init(init, err) || !engine.load_from_memory(blob, arch, err)) {
        std::fprintf(stderr, "tiny elastic model did not load: %s\n", err.c_str());
        std::exit(1);
      }
      CliOptions opts{};
      opts.ctx = init.max_ctx;
      opts.min_free_ram_mib = 0;
      MuseScheduler sched(engine, tokenizer(), opts);
      test(engine, [&](int32_t n_words, int max_tokens) {
        static uint64_t seq = 7000;
        auto req = parse_openai_chat_request(body("S", {words(n_words, 90)}, max_tokens), CliOptions{});
        auto enc = encode_prompt(tokenizer(), req);
        auto job = std::make_shared<MuseJob>("m", ++seq, std::move(enc.toks), std::move(req), MuseToolConstraint{});
        job->first_message_end = enc.first_message_end;
        sched.enqueue(job);
        std::unique_lock<std::mutex> lk(job->mu);
        job->cv.wait(lk, [&] { return job->finished; });
        return job;
      });
    });
  };
  const auto note = std::filesystem::temp_directory_path() / ("muse-tiny-pool-" + std::to_string(::getpid()));
  on_a_seat(0, [&](Engine& engine, const auto& say) {
    int32_t edge = 4000;  // the last page length its block still holds
    while (edge < kCtx && engine.estimate_slot_kv_bytes(edge + 1) == engine.estimate_slot_kv_bytes(edge)) ++edge;
    const int32_t n_words = edge - 20 - (static_cast<int32_t>(say(1000, 1)->ptoks.size()) - 1000);
    engine.reset_all_slots();
    const auto page = say(n_words, 1);
    size_t held = 0;
    for (const auto& s : engine.slot_snapshots()) held += s.kv_resident_bytes;
    std::ofstream(note) << edge << ' ' << n_words << ' ' << page->ptoks.size() << ' '
                        << held + (engine.estimate_slot_kv_bytes(edge + 1) - engine.estimate_slot_kv_bytes(edge)) / 2;
  });
  int32_t edge = 0, n_words = 0;
  size_t asked = 0, pool = 0;
  std::ifstream(note) >> edge >> n_words >> asked >> pool;
  std::filesystem::remove(note);
  assert(edge + 200 < kCtx && static_cast<int32_t>(asked) == edge - 20 && pool > 0);
  on_a_seat(pool, [&](Engine&, const auto& say) {
    const auto first = say(n_words, 3000);
    assert(first->failed && first->http_status == 507 && first->n_gen > 0);
    const auto again = say(n_words, 4);
    assert(!again->failed && again->cached_toks == static_cast<int32_t>(asked) - 1);
    std::printf("[PASS] memory that runs out in an answer costs its caller no page (after %d of %d tokens)\n", first->n_gen, 3000);
  });
#endif
}

void test_a_warm_page_meets_strangers(MuseScheduler& sched) {
  const auto mine = body("S", {words(1100, 1)});
  const Asked cold = ask(sched, mine);
  assert(cold.warm == 0 && cold.prompt > 1100);
  assert(ask(sched, mine).warm == cold.prompt - 1);
  assert(ask(sched, body("S", {"Name a stone."})).warm == 0);      // the same opening, another conversation
  assert(ask(sched, body("Another", {"What hour?"})).warm == 0);   // only the template in common
  assert(ask(sched, mine).warm == cold.prompt - 1);
  std::printf("[PASS] strangers leave a warm page whole\n");
}

void test_what_continues_a_page(MuseScheduler& sched) {
  const std::string u1 = words(200, 2), a1 = words(30, 3), u2 = words(80, 4);
  const Asked first = ask(sched, body("S", {u1, a1, u2}));
  assert(ask(sched, body("S", {u1, a1, u2})).warm == first.prompt - 1);                // the same request again
  assert(ask(sched, body("S", {u1, a1, u2.substr(0, 79) + "!"})).warm > first.first_message_end + 79);  // edited
  assert(ask(sched, body("S", {u1, a1, "short"})).warm > first.first_message_end);     // trimmed to another
  std::printf("[PASS] a repeat and an edited last message keep the page\n");
}

void test_a_stopped_call_keeps_the_page(MuseScheduler& sched) {
  int seed = 20;
  // Mid-prefill cancel (after 1st chunk of ~1120-tok prompt) aborts cleanly without burning the
  // remaining chunks, while keeping the already-read prefix chunk warm on the slot.
  {
    const std::vector<std::string> said{words(1100, ++seed)};
    int seen = 0;
    const Asked cut = ask(sched, body("S", said, /*max_tokens=*/400), [&] { return ++seen > 2; });
    assert(cut.warm < 300 && seen > 2);
    const Asked next = ask(sched, body("S", said));
    assert(next.warm >= 320 && next.warm < cut.prompt - 1);
  }
  // Post-prefill cancel (during decode) keeps the entire prompt warm on the slot.
  {
    const std::vector<std::string> said{words(1100, ++seed)};
    int seen = 0;
    const Asked cut = ask(sched, body("S", said, /*max_tokens=*/400), [&] { return ++seen > 12; });
    assert(cut.warm < 300 && seen > 12);
    assert(ask(sched, body("S", said)).warm == cut.prompt - 1);
  }
  std::printf("[PASS] a stopped call keeps the page it read (mid-prefill and mid-decode)\n");
}

void test_chunked_prefill_interleaves_sjf_cancel_and_short_page(
    const std::vector<uint8_t>& blob,
    const kps::keel::MuseGlimmerArchConfig& arch,
    const char* hsaco) {
  kps::keel::muse_test::run_isolated([&] {
    kps::keel::MuseInitOptions init{};
    init.max_ctx = 8192;
    init.max_batch = 512;
    init.max_slots = 4;
    if (hsaco) init.hsaco_path = hsaco;
    std::string err;
    kps::keel::MuseGlimmerEngine engine;
    if (!engine.init(init, err) || !engine.load_from_memory(blob, arch, err)) {
      std::fprintf(stderr, "chunked prefill tiny model did not load: %s\n", err.c_str());
      std::exit(1);
    }

    auto make_job = [&](const std::string& json, bool stream = false) {
      static uint64_t seq = 5000;
      auto req = parse_openai_chat_request(json, CliOptions{});
      req.stream = stream;
      auto enc = encode_prompt(tokenizer(), req);
      auto job = std::make_shared<MuseJob>("cp", ++seq, std::move(enc.toks), std::move(req), MuseToolConstraint{});
      job->first_message_end = enc.first_message_end;
      return job;
    };

    // 1. Reference unchunked engine prefill + 4 greedy tokens for a 4096-tok cold prompt.
    const std::string cold_json = body("SYS", {words(4060, 77)}, /*max_tokens=*/4);
    auto ref_job = make_job(cold_json);
    assert(ref_job->ptoks.size() > 4000u);
    std::vector<uint64_t> ref_gen;
    {
      int32_t tok = 0, cached = 0;
      assert(engine.prefill_with_reuse(0, ref_job->ptoks, tok, cached, nullptr, err));
      assert(cached == 0);
      ref_gen.push_back(static_cast<uint64_t>(tok));
      for (int step = 1; step < 4; ++step) {
        int32_t nxt = 0;
        const int32_t one[1] = {tok};
        assert(engine.prefill_slot(0, one, nxt, nullptr, err));
        tok = nxt;
        ref_gen.push_back(static_cast<uint64_t>(tok));
      }
      engine.reset_slot(0);
    }

    CliOptions opts{};
    opts.ctx = init.max_ctx;
    opts.max_batch = init.max_batch;
    opts.min_free_ram_mib = 0;
    opts.max_active_decode = 4;
    MuseScheduler sched(engine, tokenizer(), opts);

    // 2. Interleaved chunked prefill + Warm/Short SJF:
    // Start active decoding stream A, then enqueue 4096-tok cold prompt C followed by short 128-tok prompt W.
    // W must finish BEFORE C (SJF), A must make decode progress interleaved during C's chunks,
    // and C's generated tokens must be bit-exact with ref_gen!
    auto job_a = make_job(body("A", {words(64, 10)}, /*max_tokens=*/12), /*stream=*/true);
    sched.enqueue(job_a);
    // Wait until A has entered active decode (at least 1 SSE event emitted).
    {
      std::unique_lock<std::mutex> lk(job_a->mu);
      job_a->cv.wait(lk, [&] { return !job_a->sse_queue.empty() || job_a->finished; });
    }
    auto job_c = make_job(cold_json, /*stream=*/false);
    auto job_w = make_job(body("W", {words(96, 11)}, /*max_tokens=*/4), /*stream=*/false);
    std::atomic<int> order_seq{0};
    int a_done_order = 0, w_done_order = 0, c_done_order = 0;
    std::thread waiter_a([&] {
      std::unique_lock<std::mutex> lk(job_a->mu);
      job_a->cv.wait(lk, [&] { return job_a->finished; });
      a_done_order = ++order_seq;
    });
    std::thread waiter_w([&] {
      std::unique_lock<std::mutex> lk(job_w->mu);
      job_w->cv.wait(lk, [&] { return job_w->finished; });
      w_done_order = ++order_seq;
    });
    std::thread waiter_c([&] {
      std::unique_lock<std::mutex> lk(job_c->mu);
      job_c->cv.wait(lk, [&] { return job_c->finished; });
      c_done_order = ++order_seq;
    });
    sched.enqueue(job_c);
    sched.enqueue(job_w);
    waiter_a.join();
    waiter_w.join();
    waiter_c.join();
    assert(!job_a->failed && !job_w->failed && !job_c->failed);
    assert(a_done_order > 0 && w_done_order > 0 && c_done_order > 0);
    assert(a_done_order < c_done_order && w_done_order < c_done_order);
    assert(job_c->gen_ids == ref_gen);
    // Repeat C immediately: must hit warm prefix cache (cached_toks == prompt - 1).
    auto job_c2 = make_job(cold_json, /*stream=*/false);
    sched.enqueue(job_c2);
    {
      std::unique_lock<std::mutex> lk(job_c2->mu);
      job_c2->cv.wait(lk, [&] { return job_c2->finished; });
    }
    assert(!job_c2->failed && job_c2->cached_toks == static_cast<int32_t>(job_c2->ptoks.size()) - 1);
    assert(job_c2->gen_ids == ref_gen);

    // 3. Mid-prefill cancel on a 4096-tok cold prompt aborts after 1 chunk (512 tok), not 4096.
    const std::string cancel_json = body("CAN", {words(4060, 88)}, /*max_tokens=*/4);
    auto job_x = make_job(cancel_json, /*stream=*/false);
    int seen_x = 0;
    job_x->transport_cancelled = [&] { return ++seen_x > 2; };
    sched.enqueue(job_x);
    {
      std::unique_lock<std::mutex> lk(job_x->mu);
      job_x->cv.wait(lk, [&] { return job_x->finished; });
    }
    assert(job_x->failed && job_x->http_status == 499);
    auto job_x2 = make_job(cancel_json, /*stream=*/false);
    sched.enqueue(job_x2);
    {
      std::unique_lock<std::mutex> lk(job_x2->mu);
      job_x2->cv.wait(lk, [&] { return job_x2->finished; });
    }
    assert(!job_x2->failed && job_x2->cached_toks == init.max_batch);

    // 4. short_page=2048 protects a >2048-tok trajectory from eviction by <2048-tok short prompts.
    const std::string long_traj = body("LONG", {words(2400, 91)}, /*max_tokens=*/2);
    const Asked l0 = ask(sched, long_traj);
    assert(l0.prompt > 2048);
    // Fill remaining 3 slots + churn 6 more short (<2048) one-shots; long_traj must stay warm!
    for (int i = 0; i < 9; ++i) {
      assert(ask(sched, body("SH", {words(300, 120 + i)}, /*max_tokens=*/2)).warm < 300);
    }
    const Asked l1 = ask(sched, long_traj);
    assert(l1.warm == l0.prompt - 1);

    // 5. Mid-wave should_yield preemption + 256-tok microbatch override leaves exact prefix warm.
    {
      auto job_y = make_job(body("YIELD", {words(1500, 77)}, /*max_tokens=*/2), /*stream=*/false);
      assert(job_y->ptoks.size() > 1024u);
      kps::keel::MuseGlimmerEngine::ChunkedPrefillState yst{};
      std::string yerr;
      assert(engine.begin_prefill_with_reuse(0, job_y->ptoks, false, yst, yerr));
      int32_t next_t = 0;
      bool done = false;
      int yield_checks = 0;
      // Request full prompt with 256-tok sub-chunks, yielding after 2 chunks (512 tok).
      assert(engine.step_prefill_chunk(
          yst, job_y->ptoks, yst.total_new, next_t, nullptr, done, yerr,
          /*sparse=*/nullptr, /*max_microbatch_override=*/256,
          [&]() { return ++yield_checks >= 2; }));
      assert(!done);
      assert(yst.off == 512);
      // Finish remaining suffix cleanly without yield.
      assert(engine.step_prefill_chunk(
          yst, job_y->ptoks, yst.total_new - yst.off, next_t, nullptr, done, yerr,
          /*sparse=*/nullptr, /*max_microbatch_override=*/256));
      assert(done);
      assert(yst.off == yst.total_new);
      // 6. rewind_slot(0, 0) is a validated no-op; negative/over-range rewinds fail cleanly.
      const int32_t pos_before = engine.slot_pos(0);
      assert(pos_before > 0);
      assert(engine.rewind_slot(0, 0));
      assert(engine.slot_pos(0) == pos_before);
      assert(!engine.rewind_slot(0, -1));
      assert(!engine.rewind_slot(0, pos_before + 1));
      assert(engine.rewind_slot(0, 2));
      assert(engine.slot_pos(0) == pos_before - 2);
      engine.reset_slot(0);
    }

    // 7. Co-arriving warm prompts (4x ~1.5k) advance via fair round-robin and enter decode
    // together without HOL starvation (every peer produces tokens cleanly with zero failure).
    {
      std::vector<std::shared_ptr<MuseJob>> co_jobs;
      co_jobs.reserve(4u);
      for (int i = 0; i < 4; ++i) {
        co_jobs.push_back(make_job(body("CO", {words(1450, 200 + i)}, /*max_tokens=*/8), /*stream=*/true));
        assert(co_jobs.back()->ptoks.size() > 1024u && co_jobs.back()->ptoks.size() <= 2048u);
      }
      for (auto& j : co_jobs) sched.enqueue(j);
      for (auto& j : co_jobs) {
        std::unique_lock<std::mutex> lk(j->mu);
        j->cv.wait(lk, [&] { return j->finished; });
        assert(!j->failed && j->n_gen == 8);
      }
    }
    std::printf("[PASS] chunked prefill interleaving + warm/short SJF + fair warm RR + mid-prefill cancel + short_page=2048 + mid-wave yield + rewind_slot(0)\n");
  });
}

void test_prefill_layer_groups_parity_and_interleave(
    const std::vector<uint8_t>& blob,
    const kps::keel::MuseGlimmerArchConfig& arch,
    const char* hsaco) {
  // 1. CLI parsing: default 1 (monolithic), valid 1..52, invalid 0 / 53.
  {
    auto parse_args = [](std::initializer_list<const char*> args, CliOptions& out, std::string& perr) -> bool {
      std::vector<std::string> storage(args.begin(), args.end());
      std::vector<char*> argv;
      argv.reserve(storage.size());
      for (auto& s : storage) argv.push_back(s.data());
      out = CliOptions{};
      perr.clear();
      return parse_cli(static_cast<int>(argv.size()), argv.data(), out, perr);
    };
    CliOptions o{};
    std::string perr;
    assert(parse_args({"annul_muse_serve", "--self-test"}, o, perr) && o.prefill_layer_groups == 1);
    assert(parse_args({"annul_muse_serve", "--self-test", "--prefill-layer-groups", "8"}, o, perr) &&
           o.prefill_layer_groups == 8);
    assert(parse_args({"annul_muse_serve", "--self-test", "--prefill-layer-groups", "52"}, o, perr) &&
           o.prefill_layer_groups == 52);
    assert(!parse_args({"annul_muse_serve", "--self-test", "--prefill-layer-groups", "0"}, o, perr));
    assert(!parse_args({"annul_muse_serve", "--self-test", "--prefill-layer-groups", "53"}, o, perr));
  }

  kps::keel::muse_test::run_isolated([&] {
    kps::keel::MuseInitOptions init{};
    init.max_ctx = 4096;
    init.max_batch = 256;
    init.max_slots = 4;
    if (hsaco) init.hsaco_path = hsaco;
    std::string err;
    kps::keel::MuseGlimmerEngine engine;
    if (!engine.init(init, err) || !engine.load_from_memory(blob, arch, err)) {
      std::fprintf(stderr, "layer-groups tiny model did not load: %s\n", err.c_str());
      std::exit(1);
    }

    auto make_job = [&](const std::string& json, bool stream = false) {
      static uint64_t seq = 9000;
      auto req = parse_openai_chat_request(json, CliOptions{});
      req.stream = stream;
      auto enc = encode_prompt(tokenizer(), req);
      auto job = std::make_shared<MuseJob>("lg", ++seq, std::move(enc.toks), std::move(req), MuseToolConstraint{});
      job->first_message_end = enc.first_message_end;
      return job;
    };

    // 2. Direct prefill_layer_range parity with active decode waves interleaved between every layer slice!
    {
      auto ref_job = make_job(body("LG", {words(120, 42)}, /*max_tokens=*/4));
      const int32_t M = std::min<int32_t>(static_cast<int32_t>(ref_job->ptoks.size()), init.max_batch);
      const auto span_m = std::span<const int32_t>(ref_job->ptoks).first(static_cast<size_t>(M));
      int32_t mono_tok = -1;
      std::vector<float> mono_logits;
      assert(engine.prefill_slot(0, span_m, mono_tok, &mono_logits, err));
      assert(engine.slot_pos(0) == M);
      engine.reset_slot(0);

      // Seed slot 1 as an active decoder that will run between every layer slice of slot 0.
      auto dec_job = make_job(body("DEC", {words(32, 7)}, /*max_tokens=*/4));
      int32_t dec_tok = 0;
      assert(engine.prefill_slot(1, dec_job->ptoks, dec_tok, nullptr, err));

      const int32_t n_layers = engine.arch().n_layers;
      int32_t sliced_tok = -1;
      std::vector<float> sliced_logits;
      for (int32_t l = 0; l < n_layers; ++l) {
        const bool is_last = (l + 1 == n_layers);
        assert(engine.prefill_layer_range(
            0, span_m, l, l + 1, /*emit_logits=*/true, sliced_tok,
            &sliced_logits, err));
        if (!is_last) {
          assert(engine.slot_pos(0) == 0);
          assert(engine.slot_prefill_streams_bytes(0) > 0u);
          assert(sliced_logits.empty());
          // Partial layer-group slot must never be evicted even if not marked in_use!
          assert(!engine.evict_lru_slot(1));
          // Interleave a real decode step on slot 1 (clobbers shared scratch buffers!).
          const int32_t sids[1] = {1};
          const int32_t dtoks[1] = {dec_tok};
          std::vector<int32_t> dam;
          assert(engine.decode_slots_batch(sids, dtoks, dam, nullptr, err));
          dec_tok = dam[0];
        }
      }
      assert(engine.slot_pos(0) == M);
      assert(sliced_tok == mono_tok);
      assert(sliced_logits.size() == mono_logits.size());
      for (size_t i = 0; i < mono_logits.size(); ++i) {
        assert(std::fabs(sliced_logits[i] - mono_logits[i]) <= 1e-4f);
      }
      engine.release_slot_prefill_streams(0);
      assert(engine.slot_prefill_streams_bytes(0) == 0u);
      engine.reset_all_slots();
    }

    // 3. Scheduler bit-exact greedy parity: --prefill-layer-groups 1 vs 8 (solo AND interleaved with writers).
    const std::string cold_json = body("LG_COLD", {words(1200, 93)}, /*max_tokens=*/6);
    std::vector<uint64_t> ref_ids;
    {
      CliOptions o1{};
      o1.ctx = init.max_ctx;
      o1.max_batch = init.max_batch;
      o1.min_free_ram_mib = 0;
      o1.max_active_decode = 4;
      o1.prefill_layer_groups = 1;
      MuseScheduler sched1(engine, tokenizer(), o1);
      auto j1 = make_job(cold_json, /*stream=*/false);
      sched1.enqueue(j1);
      {
        std::unique_lock<std::mutex> lk(j1->mu);
        j1->cv.wait(lk, [&] { return j1->finished; });
      }
      assert(!j1->failed && j1->gen_ids.size() == 6u);
      ref_ids = j1->gen_ids;
    }
    engine.reset_all_slots();
    {
      CliOptions o8{};
      o8.ctx = init.max_ctx;
      o8.max_batch = init.max_batch;
      o8.min_free_ram_mib = 0;
      o8.max_active_decode = 4;
      o8.prefill_layer_groups = 8;
      MuseScheduler sched8(engine, tokenizer(), o8);
      auto writer_a = make_job(body("WR_A", {words(48, 15)}, /*max_tokens=*/16), /*stream=*/true);
      auto writer_b = make_job(body("WR_B", {words(48, 16)}, /*max_tokens=*/16), /*stream=*/true);
      sched8.enqueue(writer_a);
      sched8.enqueue(writer_b);
      {
        std::unique_lock<std::mutex> lk(writer_a->mu);
        writer_a->cv.wait(lk, [&] { return !writer_a->sse_queue.empty() || writer_a->finished; });
      }
      auto j8 = make_job(cold_json, /*stream=*/false);
      sched8.enqueue(j8);
      for (auto& j : {writer_a, writer_b, j8}) {
        std::unique_lock<std::mutex> lk(j->mu);
        j->cv.wait(lk, [&] { return j->finished; });
        assert(!j->failed);
      }
      assert(j8->gen_ids == ref_ids);
      assert(engine.total_prefill_streams_bytes() == 0u);
    }
    std::printf("[PASS] prefill_layer_groups CLI + prefill_layer_range interleaved parity + scheduler lg=1 vs lg=8 parity\n");
  });
}

void test_only_an_allocator_means_memory() {
  for (const char* memory : {"Muse elastic KV pool budget exhausted (out of memory)",
                             "AQL allocation would consume host reserve or available memory is unknown",
                             "AMDKFD_IOC_ALLOC_MEMORY_OF_GPU failed (errno=12: Cannot allocate memory)",
                             "Catalyst-CUDA: cuMemAlloc(4096 B) failed rc=2 (free=0)",
                             "Catalyst-CUDA OOM: cuMemCreate failed rc=2",
                             "Catalyst-ZE: zePhysicalMemCreate(2097152 B) failed: ZE_RESULT_ERROR_OUT_OF_DEVICE_MEMORY (0x70000003)",
                             "Catalyst-ZE: zeMemAllocDevice(65536 B) failed: ZE_RESULT_ERROR_OUT_OF_DEVICE_MEMORY (0x70000003)"}) assert(is_oom_error(memory));
  for (const char* device : {"AMDKFD_IOC_CREATE_QUEUE failed (errno=12: Cannot allocate memory)",
                             "Catalyst-CUDA: cuLaunchKernel(k) failed rc=2",
                             "MuseGlimmerEngine: batched tail-fusion slot tap buffer is not allocated",
                             "Catalyst-ZE: zeMemAllocDevice(65536 B) failed: ZE_RESULT_ERROR_OUT_OF_HOST_MEMORY (0x70000002)",
                             "Catalyst-ZE: zeFenceHostSynchronize failed: ZE_RESULT_ERROR_OUT_OF_DEVICE_MEMORY (0x70000003)",
                             "Catalyst-ZE: zePhysicalMemCreate(2097152 B) failed: ZE_RESULT_ERROR_DEVICE_LOST (0x70000001)",
                             "Catalyst-Metal: replay command buffer failed: Insufficient Memory"}) assert(!is_oom_error(device));
  std::printf("[PASS] only an allocator's own words mean memory ran out\n");
}

void test_a_full_seat_gives_its_oldest_page(MuseScheduler& sched, int slots) {
  const auto page = [](int i) { return body("S", {words(300, 60 + i)}); };
  for (int i = 0; i <= slots; ++i) assert(ask(sched, page(i)).warm < 300);   // the last takes page 0's slot
  const Asked kept = ask(sched, page(1));
  assert(kept.warm == kept.prompt - 1);
  assert(ask(sched, page(0)).warm < 300);
  std::printf("[PASS] a full seat gives its oldest page\n");
}

// A page nobody has asked about for a second leaves the card, and its caller still finds it warm: the next turn, a
// turn after midnight, and one that comes when every slot has since been taken.
void test_an_idle_page_waits_in_standby(kps::keel::MuseGlimmerEngine& engine, MuseScheduler& sched, int slots) {
  const auto wait_for = [&](uint64_t moves) {  // since the seat opened: a copy that was taken back stays, so it cannot tell
    for (int i = 0; i < 400 && engine.standby_stats().moved < moves; ++i) {
      std::this_thread::sleep_for(std::chrono::milliseconds(25));
    }
    assert(engine.standby_stats().moved >= moves);
  };
  const std::string mine = words(1100, 1), answer = words(40, 2);
  const Asked cold = ask(sched, body("S", {mine}));
  assert(cold.warm == 0);
  // The gateway knows a conversation by the pos its slot shows. Parked, the same count stands in /health.
  int32_t shown = 0;
  std::string slots_now = sched.slots_json();
  for (int i = 0; i < 80 && slots_now.find("\"is_processing\":true") != std::string::npos; ++i) {  // until her last word is in
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
    slots_now = sched.slots_json();
  }
  for (size_t at = 0; (at = slots_now.find("\"pos\":", at)) != std::string::npos; at += 6) {
    shown = std::max(shown, static_cast<int32_t>(std::atoi(slots_now.c_str() + at + 6)));
  }
  assert(shown >= cold.prompt - 1);
  wait_for(1);
  assert(engine.kv_resident_bytes() == 0 && engine.standby_stats().bytes > 0);
  assert(engine.standby_positions() == std::vector<int32_t>{shown});
  const std::string listed = "\"pos\":[" + std::to_string(shown) + "]";
  for (int i = 0; i < 200 && sched.health_json().find(listed) == std::string::npos; ++i) {
    std::this_thread::sleep_for(std::chrono::milliseconds(25));
  }
  assert(sched.health_json().find(listed) != std::string::npos);
  const Asked back = ask(sched, body("S", {mine, answer, "And then?"}));
  assert(back.warm >= cold.prompt - 1 && engine.standby_stats().restored == 1);

  // Every slot taken by others while it is away.
  wait_for(2);
  for (int i = 0; i < slots; ++i) assert(ask(sched, body("S", {words(300, 60 + i)})).warm < 300);
  assert(ask(sched, body("S", {mine, answer, "And then?"})).warm == back.prompt - 1);
  // And before it has idled at all: it steps aside for whoever takes its lane.
  const std::string hasty = words(900, 3);
  const Asked just_now = ask(sched, body("S", {hasty}));
  for (int i = 0; i < slots; ++i) assert(ask(sched, body("S", {words(300, 80 + i)})).warm < 300);
  assert(ask(sched, body("S", {hasty, answer, "And then?"})).warm >= just_now.prompt - 1);
  std::printf("[PASS] an idle page waits in standby and its caller finds it warm\n");

  // Opened on day 100, asked again on day 101: written for the new day alone it would share only the opening.
  const auto ask_on = [&](const std::string& json, int32_t today) {
    static uint64_t seq = 9000;
    CliOptions welcome{};
    welcome.frame = kps::serve::MuseFrame::Welcome;
    auto req = parse_openai_chat_request(json, welcome);
    assert(req.page.dated);
    auto days = muse_day_pages(tokenizer(), req, today, sched.earlier_days(today));
    auto toks = days.front().toks;
    auto job = std::make_shared<MuseJob>("d", ++seq, std::move(toks), std::move(req), MuseToolConstraint{});
    job->first_message_end = days.front().opening_end;
    job->day = days.front().day;
    job->days = std::move(days);
    sched.enqueue(job);
    std::unique_lock<std::mutex> lk(job->mu);
    job->cv.wait(lk, [&] { return job->finished; });
    assert(!job->failed);
    return std::pair{job->cached_toks, job->day};
  };
  const std::string evening = words(700, 5), said = words(30, 6);
  assert(ask_on(body("S", {evening}), 100).second == 100);
  std::this_thread::sleep_for(std::chrono::milliseconds(1100));
  while (engine.kv_resident_bytes() > 0) std::this_thread::sleep_for(std::chrono::milliseconds(25));
  for (int i = 0; i < slots; ++i) ask_on(body("S", {words(300, 80 + i)}), 101);  // no slot remembers day 100
  const auto [warm, day] = ask_on(body("S", {evening, said, "Still here?"}), 101);
  assert(day == 100 && warm >= 700);
  std::printf("[PASS] a page in standby is found again after midnight\n");
}

void test_the_first_message_ends_where_the_tokenizer_says() {
  const auto start = static_cast<int32_t>(tokenizer().piece_to_id.at("<|start|>"));
  const auto check = [&](const std::string& json) {
    const auto req = parse_openai_chat_request(json, CliOptions{});
    const auto enc = encode_prompt(tokenizer(), req);
    kps::serve::RenderedPrompt full;
    full.append(req.page.to_day).append(req.page.opening).append(req.page.rest);
    std::vector<int32_t> whole;
    for (auto id : full.encode(tokenizer(), /*add_special=*/false)) whole.push_back(static_cast<int32_t>(id));
    assert(enc.toks == whole);  // cutting it changes no token
    assert(enc.toks[static_cast<size_t>(enc.first_message_end)] == start);
    return enc.first_message_end;
  };
  const int32_t one = check(body("S", {"hi"}));
  assert(check(body("S", {"hi", "yes", "more"})) == one);                  // the turns after it do not move it
  assert(check(body("S", {"hi there"})) > one);
  assert(check(body("a <|start|> b", {"hi"})) > one);                      // nor a marker written in the words
  assert(check(body("S", {"<|start|>hi"})) > one);
  assert(check(R"({"messages":[{"role":"user","content":"hi"}]})") > 0);   // no system words of its own
  std::printf("[PASS] the first message ends where the tokenizer says\n");
}

void test_one_oom_slot_does_not_fail_its_wave(const std::vector<uint8_t>& blob,
                                             const kps::keel::MuseGlimmerArchConfig& arch,
                                             const char* hsaco) {
#if !(defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL)
  (void)blob; (void)arch; (void)hsaco;
  std::printf("[SKIP] elastic 16-token page wave OOM test targets AQL\n");
  return;
#else
  kps::keel::muse_test::run_isolated([&] {
    auto make_job = [&](const std::string& content, int max_toks) {
      static uint64_t seq = 1000;
      const std::string j = R"({"temperature":0,"max_tokens":)" + std::to_string(max_toks) +
                            R"(,"messages":[{"role":"user","content":")" + content + R"("}]})";
      auto req = parse_openai_chat_request(j, CliOptions{});
      auto enc = encode_prompt(tokenizer(), req);
      auto job = std::make_shared<MuseJob>("oom", ++seq, std::move(enc.toks), std::move(req), MuseToolConstraint{});
      job->first_message_end = enc.first_message_end;
      return job;
    };

    // On AQL with max_ctx >= 4096, elastic full-KV bands allocate in 4096-token bands.
    // Size the pool to 3 bands + small headroom (< 4 bands) so 3 slots with aligned SWA
    // all admit together, j0 starts at 4095 tokens (1 band at admission and step 1), and
    // on batched decode step 2 j0 crosses into band 2 (token 4097) and fails alone with
    // 507 while j1 and j2 remain inside band 1 and finish cleanly.
    constexpr size_t kBandToks = 4096u;
    const size_t edge_toks = kBandToks - 1u;
    const size_t peer_toks = 3600u;

    kps::keel::MuseInitOptions init{};
    init.max_ctx = 8192;
    init.max_batch = 512;
    init.max_slots = 3;
    init.elastic_kv = true;
    init.kv_pool_tokens = static_cast<int64_t>(3u * kBandToks + 512u);
    if (hsaco) init.hsaco_path = hsaco;
    std::string err;
    kps::keel::MuseGlimmerEngine engine;
    if (!engine.init(init, err) || !engine.load_from_memory(blob, arch, err)) {
      std::fprintf(stderr, "tiny elastic model did not load: %s\n", err.c_str());
      std::exit(1);
    }
    CliOptions opts{};
    opts.ctx = init.max_ctx;
    opts.elastic_kv = true;
    opts.min_free_ram_mib = 0;
    opts.max_active_decode = 3;
    MuseScheduler sched(engine, tokenizer(), opts);

    auto make_sized_prompt = [&](size_t want_toks, char fill) {
      std::string s(want_toks - make_job("", 6)->ptoks.size(), fill);
      while (make_job(s, 6)->ptoks.size() < want_toks) s.push_back(fill);
      while (make_job(s, 6)->ptoks.size() > want_toks) s.pop_back();
      assert(make_job(s, 6)->ptoks.size() == want_toks);
      return s;
    };
    auto j0 = make_job(make_sized_prompt(edge_toks, 'a'), 6);
    // The peers must still be writing when j0 crosses: a finished one's page moves to standby and makes j0 the room.
    constexpr int kPeerWrites = 400;
    auto j1 = make_job(make_sized_prompt(peer_toks, 'b'), kPeerWrites);
    auto j2 = make_job(make_sized_prompt(peer_toks, 'c'), kPeerWrites);
    assert(j1->ptoks.size() + kPeerWrites <= kBandToks && j2->ptoks.size() + kPeerWrites <= kBandToks);

    sched.enqueue(j0);
    sched.enqueue(j1);
    sched.enqueue(j2);
    for (auto* jp : {&j0, &j1, &j2}) {
      std::unique_lock<std::mutex> lk((*jp)->mu);
      (*jp)->cv.wait(lk, [&] { return (*jp)->finished; });
    }
    if (!(j0->failed && j0->http_status == 507 && !j1->failed && j1->n_gen > 0 && !j2->failed && j2->n_gen > 0)) {
      std::fprintf(stderr,
                   "507 wave test mismatch: limit=%zu est1=%zu est2=%zu res=%zu j0(failed=%d status=%d gen=%d) j1(failed=%d status=%d gen=%d) j2(failed=%d status=%d gen=%d)\n",
                   engine.kv_pool_limit_bytes(),
                   engine.estimate_slot_kv_bytes(4096),
                   engine.estimate_slot_kv_bytes(4097),
                   engine.kv_resident_bytes(),
                   int(j0->failed), j0->http_status, j0->n_gen,
                   int(j1->failed), j1->http_status, j1->n_gen,
                   int(j2->failed), j2->http_status, j2->n_gen);
    }
    assert(j0->failed && j0->http_status == 507);
    assert(!j1->failed && j1->n_gen > 0);
    assert(!j2->failed && j2->n_gen > 0);
    std::printf("[PASS] one slot hitting 507 leaves its wave peers finishing cleanly\n");
  });
#endif
}

void test_fair_chunked_prefill_policy() {
  // 1. Warm/short classification strictly uses initial `total_new <= 2048`, NEVER remaining `rem`.
  assert(is_warm_or_short_prefill(1));
  assert(is_warm_or_short_prefill(1500));
  assert(is_warm_or_short_prefill(2048));
  assert(!is_warm_or_short_prefill(2049));
  assert(!is_warm_or_short_prefill(3000));
  {
    // A 3000-tok cold prompt at rem=500 MUST remain cold, and a 1500-tok warm prompt at rem=1500 MUST preempt it.
    const std::vector<PrefillCandidate> cold_only{{/*sid=*/0, /*total_new=*/3000, /*rem=*/500, /*req_seq=*/1}};
    const auto p_cold = pick_next_prefill_slot(cold_only, -1);
    assert(p_cold.sid == 0 && p_cold.rem == 500 && !p_cold.is_warm_or_short && p_cold.n_warm == 0 && p_cold.n_bound == 1);

    const std::vector<PrefillCandidate> mixed{
        {0, 3000, 500, 1},
        {2, 1500, 1500, 2},
    };
    const auto p_mix = pick_next_prefill_slot(mixed, -1);
    assert(p_mix.sid == 2 && p_mix.rem == 1500 && p_mix.is_warm_or_short && p_mix.n_warm == 1 && p_mix.n_bound == 2);
  }

  // 1b. By arrival, whoever came first is read to the end wherever the turns stood, up to 8,192 new words; a longer read waits.
  {
    std::vector<PrefillCandidate> c = {{0, 1500, 900, 7}, {1, 1500, 1500, 5}, {2, 30000, 30000, 1}, {3, 600, 600, 9}};
    assert(pick_next_prefill_slot(c, 1).sid == 3 && pick_next_prefill_slot(c, 1, true).sid == 1);
    assert(pick_next_prefill_slot(c, 1, true).is_warm_or_short && pick_next_prefill_slot(c, 1, true).n_warm == 3);
    c.push_back({4, 2300, 2300, 4});  // just past the short line: last by turns, first by arrival
    assert(pick_next_prefill_slot(c, 1).sid == 3 && pick_next_prefill_slot(c, 1, true).sid == 4);
    assert(!pick_next_prefill_slot(c, 1, true).is_warm_or_short);
    assert(pick_next_prefill_slot({{2, 30000, 30000, 1}}, -1, true).sid == 2);
  }
  // 2. Co-arriving warm round-robin when !has_active_decode + max_steps_here=1 when has_active_decode.
  {
    const std::vector<PrefillCandidate> four_warm{
        {0, 1500, 1500, 10},
        {1, 1500, 1500, 11},
        {2, 1500, 1500, 12},
        {3, 1500, 1500, 13},
    };
    int32_t last = -1;
    std::vector<int32_t> order;
    for (int step = 0; step < 6; ++step) {
      const auto pk = pick_next_prefill_slot(four_warm, last);
      assert(pk.is_warm_or_short && pk.n_warm == 4);
      assert(compute_prefill_max_steps(pk.is_warm_or_short, /*has_active_decode=*/false, pk.n_warm) == 1);
      order.push_back(pk.sid);
      last = pk.sid;
    }
    const std::vector<int32_t> expect{0, 1, 2, 3, 0, 1};
    assert(order == expect);

    // Tiny warm-hit drain: 16 x 1-tok warm hits drain in one tick, never pulling rem=65,
    // and bounded strictly by kTinyWarmDrainMaxSlots (16) and kTinyWarmDrainMaxTotalTokens (256).
    {
      std::vector<PrefillCandidate> sixteen_tiny;
      for (int32_t i = 0; i < 16; ++i) {
        sixteen_tiny.push_back(PrefillCandidate{i, 800, 1, static_cast<uint64_t>(i + 1)});
      }
      sixteen_tiny.push_back(PrefillCandidate{16, 800, 65, 17});
      int32_t drained_slots = 0;
      int32_t drained_tokens = 0;
      while (!sixteen_tiny.empty()) {
        const PrefillPick pk = pick_next_tiny_warm_slot(sixteen_tiny);
        if (drained_slots > 0 &&
            !should_continue_tiny_warm_drain(pk, drained_slots, drained_tokens)) {
          break;
        }
        if (pk.sid < 0) break;
        assert(pk.rem == 1);
        ++drained_slots;
        drained_tokens += pk.rem;
        sixteen_tiny.erase(
            std::remove_if(sixteen_tiny.begin(), sixteen_tiny.end(),
                           [&](const PrefillCandidate& c) { return c.sid == pk.sid; }),
            sixteen_tiny.end());
      }
      assert(drained_slots == 16 && drained_tokens == 16);
      assert(sixteen_tiny.size() == 1u && sixteen_tiny[0].sid == 16);
      assert(!should_continue_tiny_warm_drain(PrefillPick{0, 1, true, 1, 1}, 16, 16));
      assert(!should_continue_tiny_warm_drain(PrefillPick{0, 64, true, 1, 1}, 4, 193));
      assert(should_continue_tiny_warm_drain(PrefillPick{0, 64, true, 1, 1}, 4, 192));
      assert(!should_continue_tiny_warm_drain(PrefillPick{0, 65, true, 1, 1}, 1, 1));
      // Cold prompt tail (total_new > 2048) must never hijack the tiny warm lane even when rem <= 64.
      assert(pick_next_tiny_warm_slot({{0, /*total_new=*/24000, /*rem=*/32, 1}}).sid == -1);
      const PrefillPick mixed_tail = pick_next_tiny_warm_slot({
          {0, /*total_new=*/24000, /*rem=*/16, 1},
          {1, /*total_new=*/800, /*rem=*/32, 2},
      });
      assert(mixed_tail.sid == 1 && mixed_tail.rem == 32 && mixed_tail.is_warm_or_short);
    }

    // Pipeline switches: on by default, on|off only.
    for (const char* flag : {"--pp-chain-step", "--pp-ride-reads"}) {
      CliOptions o{};
      std::string cli_err;
      assert(o.pp_chain_step && o.pp_ride_reads);
      const char* off[] = {"annul_muse_serve", "--self-test", flag, "off"};
      assert(parse_cli(4, const_cast<char**>(off), o, cli_err) && (o.pp_chain_step != o.pp_ride_reads));
      const char* on[] = {"annul_muse_serve", "--self-test", flag, "on"};
      assert(parse_cli(4, const_cast<char**>(on), o, cli_err) && o.pp_chain_step && o.pp_ride_reads);
      const char* bad[] = {"annul_muse_serve", "--self-test", flag, "maybe"};
      assert(!parse_cli(4, const_cast<char**>(bad), o, cli_err));
    }

    // --dflash-draft-shortlist-k CLI validation (0 = full shortlist, or 64..16384).
    {
      CliOptions o{};
      std::string cli_err;
      assert(o.dflash_draft_shortlist_k == 0);
      const char* good_args[] = {"annul_muse_serve", "--self-test", "--dflash-draft-shortlist-k", "256"};
      assert(parse_cli(4, const_cast<char**>(good_args), o, cli_err) && o.dflash_draft_shortlist_k == 256);
      const char* bad_args[] = {"annul_muse_serve", "--self-test", "--dflash-draft-shortlist-k", "63"};
      assert(!parse_cli(4, const_cast<char**>(bad_args), o, cli_err));
    }

    // --dflash-draft-block CLI validation (0 or 2..16).
    {
      CliOptions o{};
      std::string cli_err;
      const char* good_args[] = {"annul_muse_serve", "--self-test", "--dflash-draft-block", "6"};
      assert(parse_cli(4, const_cast<char**>(good_args), o, cli_err) && o.dflash_draft_block == 6);
      const char* zero_args[] = {"annul_muse_serve", "--self-test", "--dflash-draft-block", "0"};
      assert(parse_cli(4, const_cast<char**>(zero_args), o, cli_err) && o.dflash_draft_block == 0);
      CliOptions tiles_def, tiles_off;
      const char* def_args[] = {"annul_muse_serve", "--model", "m"};
      const char* off_args[] = {"annul_muse_serve", "--model", "m", "--no-q8-tiles"};
      assert(parse_cli(3, const_cast<char**>(def_args), tiles_def, cli_err) && tiles_def.q8_tiles);
      assert(parse_cli(4, const_cast<char**>(off_args), tiles_off, cli_err) && !tiles_off.q8_tiles);
      CliOptions wide_off;
      const char* wide_args[] = {"annul_muse_serve", "--model", "m", "--wide-lookback"};
      assert(!tiles_def.wide_lookback && parse_cli(4, const_cast<char**>(wide_args), wide_off, cli_err) && wide_off.wide_lookback);
      const char* bad_args[] = {"annul_muse_serve", "--self-test", "--dflash-draft-block", "1"};
      assert(!parse_cli(4, const_cast<char**>(bad_args), o, cli_err));
      const char* bad_hi[] = {"annul_muse_serve", "--self-test", "--dflash-draft-block", "17"};
      assert(!parse_cli(4, const_cast<char**>(bad_hi), o, cli_err));
    }

    // --bench measures the loop the way it is served: a loaded loop sidecar
    // defaults loop_exit_eps to 0.05. An explicit --loop-exit-eps (even 0)
    // wins, and serving (no --bench) keeps the 0.0 default.
    {
      CliOptions o{};
      std::string cli_err;
      const char* bench_args[] = {"annul_muse_serve", "--self-test", "--bench", "--loop-sidecar", "loop.safetensors"};
      assert(parse_cli(5, const_cast<char**>(bench_args), o, cli_err) && o.bench &&
             o.loop_exit_eps == 0.05);
      const char* bench_zero[] = {"annul_muse_serve", "--self-test", "--bench", "--loop-sidecar",
                                  "loop.safetensors", "--loop-exit-eps", "0"};
      assert(parse_cli(7, const_cast<char**>(bench_zero), o, cli_err) && o.loop_exit_eps == 0.0);
      CliOptions serve_o{};
      const char* serve_args[] = {"annul_muse_serve", "--self-test", "--loop-sidecar", "loop.safetensors"};
      assert(parse_cli(4, const_cast<char**>(serve_args), serve_o, cli_err) && !serve_o.bench &&
             serve_o.loop_exit_eps == 0.0);
      CliOptions no_sidecar_o{};
      const char* bench_no_sidecar[] = {"annul_muse_serve", "--self-test", "--bench"};
      assert(parse_cli(3, const_cast<char**>(bench_no_sidecar), no_sidecar_o, cli_err) &&
             no_sidecar_o.bench && no_sidecar_o.loop_exit_eps == 0.0);
    }

    // --kv-standby-idle-s / --kv-standby-ram-mib CLI validation.
    {
      const auto parse = [](const char* flag, const char* value, CliOptions& o) {
        std::string cli_err;
        const char* args[] = {"annul_muse_serve", "--self-test", flag, value};
        return parse_cli(4, const_cast<char**>(args), o, cli_err);
      };
      CliOptions o{};
      assert(o.kv_standby_idle_s == -1 && o.kv_standby_ram_mib == 0);
      assert(parse("--kv-standby-idle-s", "300", o) && o.kv_standby_idle_s == 300);
      assert(parse("--kv-standby-idle-s", "auto", o) && o.kv_standby_idle_s == -1);
      assert(parse("--kv-standby-idle-s", "0", o) && o.kv_standby_idle_s == 0);
      assert(o.kv_standby_from_pct == 75 && parse("--kv-standby-from", "0", o) && o.kv_standby_from_pct == 0);
      assert(!parse("--kv-standby-from", "101", o) && !parse("--kv-standby-from", "-1", o) && !parse("--kv-standby-from", "half", o));
      assert(parse("--kv-standby-ram-mib", "8192", o) && o.kv_standby_ram_mib == 8192);
      assert(!parse("--kv-standby-idle-s", "-5", o) && !parse("--kv-standby-idle-s", "soon", o));
      assert(!parse("--kv-standby-ram-mib", "-1", o));
    }

    // --ferry-vault requires explicit non-default --ferry-tenant-salt and auth key for non-loopback endpoints.
    {
      std::string cli_err;
      CliOptions o{};
      const char* no_salt[] = {"annul_muse_serve", "--self-test", "--ferry-vault", "127.0.0.1:28470"};
      assert(!parse_cli(4, const_cast<char**>(no_salt), o, cli_err));

      CliOptions o_def{};
      const char* def_salt[] = {
          "annul_muse_serve", "--self-test", "--ferry-vault", "127.0.0.1:28470",
          "--ferry-tenant-salt", "annul-ferry-v1"};
      assert(!parse_cli(6, const_cast<char**>(def_salt), o_def, cli_err));

      CliOptions o_empty{};
      const char* empty_salt[] = {
          "annul_muse_serve", "--self-test", "--ferry-vault", "127.0.0.1:28470",
          "--ferry-tenant-salt", ""};
      assert(!parse_cli(6, const_cast<char**>(empty_salt), o_empty, cli_err));

      CliOptions o_ok_lo{};
      const char* ok_lo[] = {
          "annul_muse_serve", "--self-test", "--ferry-vault", "127.0.0.1:28470",
          "--ferry-tenant-salt", "unit-test-salt-2026"};
      assert(parse_cli(6, const_cast<char**>(ok_lo), o_ok_lo, cli_err) &&
             o_ok_lo.ferry_tenant_salt == "unit-test-salt-2026");

      CliOptions o_rem_no_auth{};
      const char* rem_no_auth[] = {
          "annul_muse_serve", "--self-test", "--ferry-vault", "203.0.113.10:28470",
          "--ferry-tenant-salt", "unit-test-salt-2026"};
      assert(!parse_cli(6, const_cast<char**>(rem_no_auth), o_rem_no_auth, cli_err));

      CliOptions o_rem_ok{};
      const char* rem_ok[] = {
          "annul_muse_serve", "--self-test", "--ferry-vault", "203.0.113.10:28470",
          "--ferry-tenant-salt", "unit-test-salt-2026",
          "--ferry-auth-key", "unit-test-auth-key"};
      assert(parse_cli(8, const_cast<char**>(rem_ok), o_rem_ok, cli_err) &&
             o_rem_ok.ferry_auth_key == "unit-test-auth-key");
    }

    // Solo warm with no active decode still runs 4-step fast path; active decode ALWAYS caps at 1 step.
    assert(compute_prefill_max_steps(/*warm=*/true, /*has_active_decode=*/false, /*n_warm=*/1) == 4);
    assert(compute_prefill_max_steps(/*warm=*/true, /*has_active_decode=*/true, /*n_warm=*/1) == 1);
    assert(compute_prefill_max_steps(/*warm=*/true, /*has_active_decode=*/true, /*n_warm=*/4) == 1);
    assert(compute_prefill_max_steps(/*warm=*/false, /*has_active_decode=*/false, /*n_warm=*/0) == 1);
    assert(compute_prefill_max_steps(/*warm=*/false, /*has_active_decode=*/true, /*n_warm=*/0) == 1);
  }

  // 3. Cold SJF tie-breaking (smallest rem, then oldest req_seq).
  {
    const std::vector<PrefillCandidate> colds{
        {0, 32000, 28000, 1},
        {1, 2580, 2580, 3},
        {2, 2580, 2580, 2},
    };
    const auto pk = pick_next_prefill_slot(colds, -1);
    assert(!pk.is_warm_or_short && pk.sid == 2 && pk.rem == 2580);
  }

  // 4. Backend- and crowd-aware decode stride scaling (single-GPU vs PP=3, n_waiting=1 vs 11).
  assert(compute_prefill_decode_stride(/*warm=*/true, /*pp=*/false, 1) == 2);
  assert(compute_prefill_decode_stride(/*warm=*/true, /*pp=*/false, 11) == 2);
  assert(compute_prefill_decode_stride(/*warm=*/true, /*pp=*/true, 1) == 4);
  assert(compute_prefill_decode_stride(/*warm=*/true, /*pp=*/true, 3) == 4);
  assert(compute_prefill_decode_stride(/*warm=*/true, /*pp=*/true, 4) == 1);
  assert(compute_prefill_decode_stride(/*warm=*/true, /*pp=*/true, 11) == 1);

  assert(compute_prefill_decode_stride(/*warm=*/false, /*pp=*/false, 1) == 4);
  assert(compute_prefill_decode_stride(/*warm=*/false, /*pp=*/false, 2) == 2);
  assert(compute_prefill_decode_stride(/*warm=*/false, /*pp=*/false, 4) == 1);
  assert(compute_prefill_decode_stride(/*warm=*/false, /*pp=*/false, 11) == 1);

  assert(compute_prefill_decode_stride(/*warm=*/false, /*pp=*/true, 1) == 16);
  assert(compute_prefill_decode_stride(/*warm=*/false, /*pp=*/true, 2) == 8);
  assert(compute_prefill_decode_stride(/*warm=*/false, /*pp=*/true, 4) == 4);
  assert(compute_prefill_decode_stride(/*warm=*/false, /*pp=*/true, 8) == 2);
  assert(compute_prefill_decode_stride(/*warm=*/false, /*pp=*/true, 11) == 2);
  assert(compute_prefill_decode_stride(/*warm=*/false, /*pp=*/true, 1, /*cold_steps=*/4) == 4);
  assert(compute_prefill_decode_stride(/*warm=*/false, /*pp=*/true, 11, /*cold_steps=*/4) == 2);
  assert(compute_prefill_decode_stride(/*warm=*/false, /*pp=*/true, 1, /*cold_steps=*/1) == 1);
  assert(compute_prefill_decode_stride(/*warm=*/true, /*pp=*/true, 1, /*cold_steps=*/1) == 4);

  // 5. The PP cohort ring keeps its OWN share, separate from the read brake. These are the
  //    same numbers the old joined stride gave, so the pipeline ring round count is untouched by the heal.
  assert(compute_pp_ring_rounds(/*warm=*/false, /*pp=*/true, 1) == 16);
  assert(compute_pp_ring_rounds(/*warm=*/false, /*pp=*/false, 1) == 4);
  assert(compute_pp_ring_rounds(/*warm=*/true, /*pp=*/true, 4) == 1);
  assert(compute_pp_ring_rounds(/*warm=*/false, /*pp=*/true, 8) == 2);

  // 6. THE READ BRAKE IS THE PROMISE, not a step count. A writer must keep the floor;
  //    whatever that promise can spare belongs to reading, on every shape of card.
  {
    const double floor_tps = 10.0;
    assert(std::fabs(ReadShareLedger::share_for(50.0, floor_tps) - 0.80) < 1e-9);
    assert(std::fabs(ReadShareLedger::share_for(20.0, floor_tps) - 0.50) < 1e-9);
    // At or under the promise reading keeps its guaranteed slice and never zero, or one
    // slow writer would freeze every read on the box for ever.
    assert(std::fabs(ReadShareLedger::share_for(10.0, floor_tps) -
                     ReadShareLedger::kMinReadShare) < 1e-9);
    assert(std::fabs(ReadShareLedger::share_for(2.0, floor_tps) -
                     ReadShareLedger::kMinReadShare) < 1e-9);
    // Promise off, or nothing measured yet: reading is never made to wait on a number
    // that only writing can produce.
    assert(std::fabs(ReadShareLedger::share_for(50.0, 0.0) - ReadShareLedger::kMaxReadShare) < 1e-9);
    assert(std::fabs(ReadShareLedger::share_for(0.0, floor_tps) - ReadShareLedger::kMaxReadShare) < 1e-9);

    // The share is REALISED, and it does not move with the cost of a wave. This is the
    // whole heal: the old brake gave a pipeline 16 steps and one card 4, so reading's real
    // share fell as waves grew. Earning from a 50 ms wave and a 100 ms wave must leave
    // reading the same fraction of the wall.
    const auto realised = [&](double wave_ms) {
      ReadShareLedger l{};
      l.credit_ms = 0.0;
      l.write_tps = 20.0;
      l.on_decode_wave(wave_ms, 20.0, floor_tps);
      return l.credit_ms / (l.credit_ms + wave_ms);
    };
    assert(std::fabs(realised(50.0) - 0.50) < 1e-6);
    assert(std::fabs(realised(100.0) - 0.50) < 1e-6);
    assert(std::fabs(realised(7.0) - 0.50) < 1e-6);

    // A fresh ledger reads at once; nothing writing means no brake at all; and credit is
    // a float rather than a bank.
    ReadShareLedger fresh{};
    assert(fresh.may_read(/*has_active_decode=*/true));
    assert(fresh.credit_ms > 0.0);
    ReadShareLedger owing{};
    owing.credit_ms = -1.0;
    assert(owing.may_read(/*has_active_decode=*/false));
    assert(!owing.may_read(/*has_active_decode=*/true));
    ReadShareLedger saver{};
    for (int i = 0; i < 1000; ++i) saver.on_decode_wave(100.0, 50.0, floor_tps);
    assert(saver.credit_ms <= ReadShareLedger::kCreditCapMs + 1e-9);
  }

  // 7. A cold read may run on when the box is quiet. The old brake returned 1 chunk a turn
  //    for every cold read for ever, however idle the seat; the writers are the ledger's
  //    job now, so the only reasons left to stop at one are co-arrival lockstep and
  //    holding the ledger's overshoot to a single chunk while writers are active.
  assert(compute_read_chunks_per_turn(/*warm=*/false, /*has_active_decode=*/false, 0) == 4);
  assert(compute_read_chunks_per_turn(/*warm=*/false, /*has_active_decode=*/true, 0) == 1);
  assert(compute_read_chunks_per_turn(/*warm=*/true, /*has_active_decode=*/false, 3) == 1);
  assert(compute_read_chunks_per_turn(/*warm=*/true, /*has_active_decode=*/false, 1) == 4);

  std::printf("[PASS] fair chunked prefill policy (total_new warm gate + warm RR + crowd/backend stride)\n");
}

void test_adaptive_spec_crossover_regime_switching() {
  using namespace kps::keel::muse_pp;
  using namespace kps::keel::muse_tree;

  // 1. Default policy keeps DFlash-2 speculative whenever V_b >= 2 (uncapped on PP),
  //    while opt-in crossover flags ({4, 0} single-GPU, {5, 24} PP=3) cleanly switch regimes.
  const SpecCrossoverPolicy auto_pol{};
  struct StepExpect {
    int32_t c;
    bool pp;
    bool want_auto_tree;
    bool want_optin_tree;
  };
  const std::vector<StepExpect> traj = {
      {8,  false, true,  true},
      {16, false, true,  true},
      {32, false, true,  false},
      {48, false, false, false},  // V_b = 1 < 2 on single-GPU vb=64
      {16, false, true,  true},
      {8,  false, true,  true},
      {12, true,  true,  true},
      {24, true,  true,  true},
      {32, true,  true,  false},
      {48, true,  true,  false},
      {64, true,  true,  false},
      {24, true,  true,  true},
      {12, true,  true,  true},
  };
  for (const auto& s : traj) {
    const int32_t vb = s.pp
        ? plan_pp_dflash2_cohorts(s.c, 3, 32, 64, 32).per_stream_nodes
        : plan_batched_tree_layout(s.c, 32, 64).per_stream_nodes;
    const auto dec_auto = evaluate_dflash2_spec_crossover(s.c, vb, s.pp, auto_pol);
    assert(dec_auto.allow_tree_spec == s.want_auto_tree);
    const SpecCrossoverPolicy optin_pol = s.pp ? SpecCrossoverPolicy{5, 24} : SpecCrossoverPolicy{4, 0};
    const auto dec_optin = evaluate_dflash2_spec_crossover(s.c, vb, s.pp, optin_pol);
    assert(dec_optin.allow_tree_spec == s.want_optin_tree);
  }

  // 2. DFlashFallback coherence across C=1 -> C=32 -> C=1 crossover:
  //    - Sampled wave with --dflash-resume-sampled observes all synced slots even when
  //      allow_tree_spec == false so DFlashTaps::ResumeSampled keeps df_ctx_pos == pos!
  //    - Mixed greedy+sampled wave or unsynced wave refuses resume_sampled (never mixes greedy
  //      ordinary decode with tree verifier arithmetic mid-request).
  {
    ParsedChatRequest sampled_req{};
    sampled_req.sampling.temperature = 0.8;
    MuseJob s_job1("s1", 1, {}, sampled_req, {});
    MuseJob s_job2("s2", 2, {}, sampled_req, {});
    ParsedChatRequest greedy_req{};
    greedy_req.sampling.temperature = 0.0;
    MuseJob g_job("g1", 3, {}, greedy_req, {});

    DFlashFallback crossed_sampled;
    crossed_sampled.observe(s_job1, /*fits=*/true);
    crossed_sampled.observe(s_job2, /*fits=*/true);
    assert(crossed_sampled.can_resume());

    DFlashFallback crossed_mixed;
    crossed_mixed.observe(s_job1, /*fits=*/true);
    crossed_mixed.observe(g_job, /*fits=*/true);
    assert(!crossed_mixed.can_resume());
  }

  std::printf("[PASS] adaptive spec->AR crossover policy (C=1 -> C=32/64 -> C=1 + DFlashFallback coherence)\n");
}

// End-to-end dynamic concurrency burst (C=1 -> C=4 -> C=1) through MuseScheduler on the
// synthetic tiny model verifying bit-exact tokens, stop strings, and KV positions across
// dynamic crossover boundaries.
void test_dynamic_concurrency_crossover_e2e(
    const std::vector<uint8_t>& blob,
    const kps::keel::MuseGlimmerArchConfig& arch,
    const char* hsaco) {
  kps::keel::muse_test::run_isolated([&] {
    kps::keel::MuseInitOptions init{};
    init.max_ctx = 2048;
    init.max_batch = 256;
    init.max_slots = 6;
    if (hsaco) init.hsaco_path = hsaco;
    std::string err;
    kps::keel::MuseGlimmerEngine engine;
    if (!engine.init(init, err) || !engine.load_from_memory(blob, arch, err)) {
      std::fprintf(stderr, "crossover tiny model did not load: %s\n", err.c_str());
      std::exit(1);
    }

    auto make_job = [&](const std::string& json) {
      static uint64_t seq = 9000;
      auto req = parse_openai_chat_request(json, CliOptions{});
      auto enc = encode_prompt(tokenizer(), req);
      auto job = std::make_shared<MuseJob>("xo", ++seq, std::move(enc.toks), std::move(req), MuseToolConstraint{});
      job->first_message_end = enc.first_message_end;
      return job;
    };

    // Reference solo greedy tokens for prompt A and prompt B.
    const std::string json_a = body("XO", {words(80, 31)}, /*max_tokens=*/8);
    const std::string json_b = body("XO", {words(80, 32)}, /*max_tokens=*/8);
    auto ref_a = make_job(json_a);
    auto ref_b = make_job(json_b);
    auto collect_ref = [&](const std::vector<int32_t>& ptoks) {
      std::vector<uint64_t> out;
      int32_t tok = 0, cached = 0;
      assert(engine.prefill_with_reuse(0, ptoks, tok, cached, nullptr, err));
      out.push_back(static_cast<uint64_t>(tok));
      for (int i = 1; i < 8; ++i) {
        int32_t nxt = 0;
        const int32_t one[1] = {tok};
        assert(engine.prefill_slot(0, one, nxt, nullptr, err));
        tok = nxt;
        out.push_back(static_cast<uint64_t>(tok));
      }
      engine.reset_slot(0);
      return out;
    };
    const auto expect_a = collect_ref(ref_a->ptoks);
    const auto expect_b = collect_ref(ref_b->ptoks);

    CliOptions opts{};
    opts.ctx = init.max_ctx;
    opts.max_batch = init.max_batch;
    opts.min_free_ram_mib = 0;
    opts.max_active_decode = 6;
    opts.verify_bucket = 16;
    opts.spec_min_verify_nodes = 8;  // C=1 solo, C=4 (V_b=4 < 8) crosses over to AR, C=1 returns!
    MuseScheduler sched(engine, tokenizer(), opts);

    // Phase 1: C=1 solo.
    auto j_solo1 = make_job(json_a);
    sched.enqueue(j_solo1);
    {
      std::unique_lock<std::mutex> lk(j_solo1->mu);
      j_solo1->cv.wait(lk, [&] { return j_solo1->finished; });
    }
    assert(!j_solo1->failed && j_solo1->gen_ids == expect_a);

    // Phase 2: C=4 concurrent burst (crosses over to batched AR).
    std::vector<std::shared_ptr<MuseJob>> burst;
    for (int i = 0; i < 4; ++i) {
      burst.push_back(make_job(i % 2 == 0 ? json_a : json_b));
    }
    for (auto& j : burst) sched.enqueue(j);
    for (size_t i = 0; i < burst.size(); ++i) {
      std::unique_lock<std::mutex> lk(burst[i]->mu);
      burst[i]->cv.wait(lk, [&] { return burst[i]->finished; });
      assert(!burst[i]->failed);
      assert(burst[i]->gen_ids == (i % 2 == 0 ? expect_a : expect_b));
    }

    // Phase 3: C=1 return (warm KV cache must remain 100% intact and bit-exact!).
    auto j_solo2 = make_job(json_b);
    sched.enqueue(j_solo2);
    {
      std::unique_lock<std::mutex> lk(j_solo2->mu);
      j_solo2->cv.wait(lk, [&] { return j_solo2->finished; });
    }
    assert(!j_solo2->failed && j_solo2->gen_ids == expect_b);
    assert(j_solo2->cached_toks == static_cast<int32_t>(j_solo2->ptoks.size()) - 1);
    std::printf("[PASS] dynamic C=1 -> C=4 -> C=1 crossover e2e stays bit-exact with intact KV\n");
  });
}

void test_biweave_full_tts_and_fail_closed_media() {
  namespace bt = kps::keel::biweave_tts;

  // 1. CLI parsing for all 5 Biweave Track-3 TTS flags + SSRF/validation fail-closed.
  {
    const char* argv_ok[] = {
        "annul_muse_serve",
        "--model", "/tmp/fake-muse",
        "--biweave-tts-url", "http://127.0.0.1:18199",
        "--biweave-tts-backend", "qwen3_tts",
        "--biweave-tts-timeout-ms", "7500",
        "--biweave-tts-default-voice", "kps_house",
        "--biweave-hidden-to-talker", "/tmp/h2t.safetensors",
    };
    CliOptions opts{};
    std::string err;
    assert(parse_cli(static_cast<int>(std::size(argv_ok)), const_cast<char**>(argv_ok), opts, err));
    assert(opts.biweave_tts_url == "http://127.0.0.1:18199");
    assert(opts.biweave_tts_backend == bt::BiweaveTtsBackend::Qwen3Tts12Hz);
    assert(opts.biweave_tts_timeout_ms == 7500);
    assert(opts.biweave_tts_default_voice == "kps_house");
    assert(opts.biweave_hidden_to_talker_path == "/tmp/h2t.safetensors");

    const char* argv_vox[] = {
        "annul_muse_serve", "--model", "/tmp/fake-muse",
        "--biweave-tts-url", "http://[::1]:18200",
        "--biweave-tts-backend", "voxcpm2",
    };
    CliOptions opts_vox{};
    assert(parse_cli(static_cast<int>(std::size(argv_vox)), const_cast<char**>(argv_vox), opts_vox, err));
    assert(opts_vox.biweave_tts_backend == bt::BiweaveTtsBackend::VoxCpm2);

    // SSRF & invalid flag refusals.
    for (const char* bad_url : {"http://example.com:8199", "http://198.51.100.10:8199", "https://127.0.0.1:8199"}) {
      const char* argv_bad[] = {"annul_muse_serve", "--model", "/tmp/fake-muse", "--biweave-tts-url", bad_url};
      CliOptions bad_opts{};
      assert(!parse_cli(static_cast<int>(std::size(argv_bad)), const_cast<char**>(argv_bad), bad_opts, err));
    }
    {
      const char* argv_bad_b[] = {"annul_muse_serve", "--model", "/tmp/fake-muse", "--biweave-tts-backend", "unknown_tts"};
      CliOptions bad_opts{};
      assert(!parse_cli(static_cast<int>(std::size(argv_bad_b)), const_cast<char**>(argv_bad_b), bad_opts, err));
    }
    {
      const char* argv_bad_t[] = {"annul_muse_serve", "--model", "/tmp/fake-muse", "--biweave-tts-timeout-ms", "100"};
      CliOptions bad_opts{};
      assert(!parse_cli(static_cast<int>(std::size(argv_bad_t)), const_cast<char**>(argv_bad_t), bad_opts, err));
    }
  }

  // 2. Chat modalities/audio parsing + pre-decode fail-closed 503/400 gate.
  {
    CliOptions opts{};
    opts.biweave_tts_default_voice = "kps_house";

    const auto plain = parse_openai_chat_request(body("S", {"hello"}), opts);
    assert(!plain.audio_out.want_audio);
    assert(plain.audio_out.voice == "kps_house");

    const auto full = parse_openai_chat_request(
        with(body("S", {"hello"}), R"("modalities":["text","audio"],"audio":{"voice":"annul_v1","format":"wav","speed":1.25})"),
        opts);
    assert(full.audio_out.want_audio);
    assert(full.audio_out.voice == "annul_v1");
    assert(full.audio_out.format == "wav");
    assert(std::fabs(full.audio_out.speed - 1.25) < 1e-6);

    // Pre-decode fail-closed 503 when unconfigured.
    bt::BiweaveTtsSidecarClient unconfigured_tts{};
    int gate_status = 0;
    std::string gate_err;
    assert(check_muse_chat_audio_gate(plain, unconfigured_tts, gate_status, gate_err) && gate_status == 200);
    assert(!check_muse_chat_audio_gate(full, unconfigured_tts, gate_status, gate_err) && gate_status == 503);

    // Unconfigured POST /v1/audio/speech fails closed with 503.
    const auto sp_503 = handle_muse_audio_speech_request(R"({"input":"Hello"})", unconfigured_tts, "kps_house");
    assert(sp_503.status == 503);
  }

  // 3. Live loopback mock TTS sidecar + live HttpEdge /v1/audio/speech & full-duplex chat TTS.
  {
    const int sfd = ::socket(AF_INET, SOCK_STREAM, 0);
    assert(sfd >= 0);
    const int one = 1;
    (void)::setsockopt(sfd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
    sockaddr_in sa{};
    sa.sin_family = AF_INET;
    sa.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    sa.sin_port = 0;
    assert(::bind(sfd, reinterpret_cast<const sockaddr*>(&sa), sizeof(sa)) == 0);
    socklen_t slen = sizeof(sa);
    assert(::getsockname(sfd, reinterpret_cast<sockaddr*>(&sa), &slen) == 0);
    const uint16_t mock_port = ntohs(sa.sin_port);
    assert(::listen(sfd, 16) == 0);

    std::atomic<bool> mock_stop{false};
    std::mutex cap_mu;
    std::vector<std::string> captured_payloads;
    std::thread mock_thr([&]() {
      while (!mock_stop.load(std::memory_order_acquire)) {
        timeval tv{0, 50000};
        fd_set rfds;
        FD_ZERO(&rfds);
        FD_SET(sfd, &rfds);
        if (::select(sfd + 1, &rfds, nullptr, nullptr, &tv) <= 0) continue;
        const int cfd = ::accept(sfd, nullptr, nullptr);
        if (cfd < 0) continue;
        std::string req_raw;
        char buf[4096];
        while (true) {
          const ssize_t n = ::recv(cfd, buf, sizeof(buf), 0);
          if (n <= 0) break;
          req_raw.append(buf, static_cast<size_t>(n));
          const size_t sep = req_raw.find("\r\n\r\n");
          if (sep != std::string::npos) {
            const std::string cl_s = kps::serve::dory2::extract_http_header_value(req_raw, "content-length");
            const size_t cl = cl_s.empty() ? 0u : static_cast<size_t>(std::strtoull(cl_s.c_str(), nullptr, 10));
            if (req_raw.size() >= sep + 4u + cl) break;
          }
        }
        const size_t sep = req_raw.find("\r\n\r\n");
        if (sep != std::string::npos) {
          std::lock_guard<std::mutex> lk(cap_mu);
          captured_payloads.push_back(req_raw.substr(sep + 4u));
        }
        // Return 240 mono PCM16 samples (480 bytes) at 24 kHz.
        std::vector<float> sine(240u, 0.25f);
        const auto pcm = bt::float_pcm_to_pcm16_le(sine);
        std::ostringstream resp;
        resp << "HTTP/1.1 200 OK\r\nContent-Type: audio/pcm\r\nContent-Length: " << pcm.size()
             << "\r\nConnection: close\r\n\r\n";
        const std::string hdr = resp.str();
        (void)::send(cfd, hdr.data(), hdr.size(), 0);
        (void)::send(cfd, pcm.data(), pcm.size(), 0);
        ::close(cfd);
      }
      ::close(sfd);
    });

    bt::BiweaveTtsSidecarClient tts_client{};
    std::string cfg_err;
    assert(tts_client.configure(
        "http://127.0.0.1:" + std::to_string(mock_port),
        bt::BiweaveTtsBackend::Qwen3Tts12Hz, 5000u, cfg_err));

    // Streaming + modalities=["audio"] fails closed with 400 before decode.
    {
      CliOptions opts{};
      const auto st_req = parse_openai_chat_request(
          with(body("S", {"hello"}), R"("stream":true,"modalities":["text","audio"])"), opts);
      int st_status = 0;
      std::string st_err;
      assert(!check_muse_chat_audio_gate(st_req, tts_client, st_status, st_err) && st_status == 400);
    }

    // Wire HttpEdge live on ephemeral loopback port to exercise POST /v1/audio/speech end-to-end.
    kps::serve::HttpEdgeConfig ecfg{};
    ecfg.host = "127.0.0.1";
    ecfg.port = 0;
    ecfg.workers = 2;
    kps::serve::HttpEdge edge(ecfg);
    edge.set_audio_speech_handler([&](kps::serve::HttpRequest&& r) {
      return handle_muse_audio_speech_request(r.body_view(), tts_client, "kps_house");
    });
    std::string edge_err;
    assert(edge.start(&edge_err));
    const uint16_t edge_port = edge.bound_port();
    std::thread edge_thr([&]() { edge.serve_forever(); });

    auto http_call = [&](std::string_view method, std::string_view target, std::string_view body_str) {
      const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
      assert(fd >= 0);
      sockaddr_in sin{};
      sin.sin_family = AF_INET;
      sin.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
      sin.sin_port = htons(edge_port);
      assert(::connect(fd, reinterpret_cast<const sockaddr*>(&sin), sizeof(sin)) == 0);
      std::ostringstream oss;
      oss << method << " " << target << " HTTP/1.1\r\n"
          << "Host: 127.0.0.1:" << edge_port << "\r\n"
          << "Content-Type: application/json\r\n"
          << "Content-Length: " << body_str.size() << "\r\n"
          << "Connection: close\r\n\r\n"
          << body_str;
      const std::string wire = oss.str();
      assert(::send(fd, wire.data(), wire.size(), 0) == static_cast<ssize_t>(wire.size()));
      std::string raw;
      char b[4096];
      while (true) {
        const ssize_t n = ::recv(fd, b, sizeof(b), 0);
        if (n <= 0) break;
        raw.append(b, static_cast<size_t>(n));
      }
      ::close(fd);
      return raw;
    };

    // GET /v1/audio/speech -> 405.
    const std::string r_get = http_call("GET", "/v1/audio/speech", "");
    assert(r_get.find("HTTP/1.1 405") == 0u);

    // POST /v1/audio/speech with <think> block -> 200 valid 24 kHz RIFF WAV + default voice.
    const std::string r_wav = http_call(
        "POST", "/v1/audio/speech",
        R"({"input":"<think>private thought</think>Hello from Muse!"})");
    assert(r_wav.find("HTTP/1.1 200") == 0u);
    assert(r_wav.find("Content-Type: audio/wav") != std::string::npos);
    const size_t wsep = r_wav.find("\r\n\r\n");
    assert(wsep != std::string::npos);
    const std::string wav_body = r_wav.substr(wsep + 4u);
    assert(wav_body.size() == 44u + 480u);
    assert(wav_body.substr(0, 4) == "RIFF" && wav_body.substr(8, 4) == "WAVE");
    {
      std::lock_guard<std::mutex> lk(cap_mu);
      assert(!captured_payloads.empty());
      assert(captured_payloads.back().find("Hello from Muse!") != std::string::npos);
      assert(captured_payloads.back().find("private thought") == std::string::npos);
      assert(captured_payloads.back().find(R"("voice":"kps_house")") != std::string::npos);
    }

    // POST /v1/audio/speech with pcm format -> 200 audio/pcm raw bytes.
    const std::string r_pcm = http_call(
        "POST", "/v1/audio/speech",
        R"({"input":"Raw PCM test.","response_format":"pcm"})");
    assert(r_pcm.find("HTTP/1.1 200") == 0u);
    assert(r_pcm.find("Content-Type: audio/pcm") != std::string::npos);
    const size_t psep = r_pcm.find("\r\n\r\n");
    assert(psep != std::string::npos && r_pcm.substr(psep + 4u).size() == 480u);

    // Full-duplex chat completion with <think> + Muse to=self reasoning stripped + 0-diff text-only proof!
    MuseParsedOutput parsed{};
    parsed.reasoning = "internal muse self reasoning";
    parsed.content = "<think>never speak this</think>Spoken answer ready.";

    kps::serve::dory2::Dory2ChatAudioOutputSpec text_only_spec{};
    text_only_spec.want_audio = false;
    const std::string baseline_json = format_muse_chat_completion_json(
        "chatcmpl-text", 7, "muse-glimmer-1.5", parsed, "stop", 12, 8, 2, 3, false);
    const auto res_text = format_muse_chat_completion_with_tts(
        tts_client, text_only_spec, "chatcmpl-text", 7, "muse-glimmer-1.5",
        parsed, "stop", 12, 8, 2, 3, false);
    assert(res_text.http_status == 200);
    assert(res_text.body == baseline_json);  // Strictly 0-diff byte-identical!
    assert(res_text.body.find(R"("audio":)") == std::string::npos);

    kps::serve::dory2::Dory2ChatAudioOutputSpec voice_spec{};
    voice_spec.want_audio = true;
    voice_spec.voice = "kps_house";
    voice_spec.format = "wav";
    voice_spec.speed = 1.0;
    const auto res_voice = format_muse_chat_completion_with_tts(
        tts_client, voice_spec, "chatcmpl-voice", 8, "muse-glimmer-1.5",
        parsed, "stop", 12, 8, 2, 3, false);
    assert(res_voice.http_status == 200);
    assert(res_voice.body.find(R"("audio":{"id":"audio_muse","data":")") != std::string::npos);
    assert(res_voice.body.find(R"("transcript":"Spoken answer ready.")") != std::string::npos);
    assert(res_voice.body.find(R"("sample_rate_hz":24000)") != std::string::npos);
    {
      std::lock_guard<std::mutex> lk(cap_mu);
      assert(captured_payloads.back().find("Spoken answer ready.") != std::string::npos);
      assert(captured_payloads.back().find("never speak this") == std::string::npos);
      assert(captured_payloads.back().find("internal muse self reasoning") == std::string::npos);
    }

    edge.stop();
    edge_thr.join();
    mock_stop.store(true, std::memory_order_release);
    mock_thr.join();
  }

  // 4. GET /health exposes biweave_tts_ready, biweave_tts_backend, biweave_voice_loop_ready.
  {
    kps::keel::MuseGlimmerEngine eng;
    CliOptions opts{};
    opts.biweave_tts_backend = bt::BiweaveTtsBackend::VoxCpm2;
    MuseScheduler sched_off(eng, tokenizer(), opts, nullptr, /*biweave_tts_ready=*/false);
    const std::string h_off = sched_off.health_json();
    assert(h_off.find(R"("biweave_tts_ready":false)") != std::string::npos);
    assert(h_off.find(R"("biweave_tts_backend":"voxcpm2")") != std::string::npos);
    assert(h_off.find(R"("biweave_voice_loop_ready":false)") != std::string::npos);
    sched_off.stop();

    opts.biweave_tts_backend = bt::BiweaveTtsBackend::Qwen3Tts12Hz;
    MuseScheduler sched_on(eng, tokenizer(), opts, nullptr, /*biweave_tts_ready=*/true);
    const std::string h_on = sched_on.health_json();
    assert(h_on.find(R"("biweave_tts_ready":true)") != std::string::npos);
    assert(h_on.find(R"("biweave_tts_backend":"qwen3_tts_12hz")") != std::string::npos);
    assert(h_on.find(R"("biweave_voice_loop_ready":false)") != std::string::npos);  // audio trunk not loaded
    sched_on.stop();
  }

  // 5. Fail-closed media verification: image/audio/video requests MUST fail closed (never silently dropped)
  //    when vision/audio is not loaded, across Today and Welcome/Maker frames, typed and untyped!
  {
    const std::array<const char*, 5> media_bodies = {
        R"({"messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"data:image/png;base64,AA=="}},{"type":"text","text":"what is in this image?"}]}]})",
        R"({"messages":[{"role":"user","content":[{"image_url":{"url":"data:image/png;base64,AA=="}},{"type":"text","text":"untyped image"}]}]})",
        R"({"messages":[{"role":"user","content":[{"type":"input_audio","input_audio":{"data":"UklGRg==","format":"wav"}},{"type":"text","text":"transcribe"}]}]})",
        R"({"messages":[{"role":"user","content":[{"input_audio":{"data":"UklGRg==","format":"wav"}},{"type":"text","text":"untyped audio"}]}]})",
        R"({"messages":[{"role":"user","content":[{"type":"video_url","video_url":{"url":"data:video/mp4;base64,AA=="}}]}]})",
    };
    for (kps::serve::MuseFrame fr : {kps::serve::MuseFrame::Today, kps::serve::MuseFrame::Welcome}) {
      CliOptions opts{};
      opts.frame = fr;
      for (const char* jb : media_bodies) {
        bool refused = false;
        try {
          (void)parse_openai_chat_request(jb, opts, /*allow_images=*/false, /*allow_audio=*/false);
        } catch (const std::exception&) {
          refused = true;
        }
        assert(refused);
      }
    }
  }

  std::printf("[PASS] Biweave Full Track-3 TTS (CLI, /v1/audio/speech, modalities:[text,audio], 0-diff text-only, /health, fail-closed media)\n");
}

}  // namespace

int main() {
  test_the_fields_are_read_from_the_body();
  test_reasoning_request_and_response_formatting();
  test_biweave_full_tts_and_fail_closed_media();
  test_ferry_weight_identity_signature();
  test_the_word_map_keeps_owners_apart();
  test_the_idle_switch_means_one_thing();
  test_a_silent_stream_says_it_is_alive();
  test_what_cannot_be_answered_is_refused();
  test_the_first_message_ends_where_the_tokenizer_says();
  test_only_an_allocator_means_memory();
  test_fair_chunked_prefill_policy();
  test_adaptive_spec_crossover_regime_switching();
  assert(test_pp_ring_pending_admission_guard());
  std::printf("[PASS] PP cohort ring pending admission guard keeps full waves unbroken\n");
  // Discrete-VRAM KV must not be evicted by host MemAvailable pressure (evicting
  // device-VRAM slots frees 0 bytes of host RAM and wipes 100% of cached slots on
  // low-RAM multi-GPU rigs), while TTL reclamation and UMA pressure eviction remain intact.
  {
    using kps::keel::MuseGlimmerEngine;
    assert(MuseGlimmerEngine::effective_host_ram_reclaim_mib(256, false) == 0);
    assert(MuseGlimmerEngine::effective_host_ram_reclaim_mib(256, true) == 256);
    assert(MuseGlimmerEngine::effective_host_ram_reclaim_mib(0, true) == 0);

    struct FakeSlot {
      int32_t id = 0;
      bool in_use = false;
      bool touched = true;
      size_t kv_resident_bytes = 64u << 20;
      std::chrono::steady_clock::time_point last_used{};
      uint64_t last_used_seq = 0;
    };
    struct Ptr {
      using element_type = FakeSlot;
      FakeSlot* p = nullptr;
      FakeSlot& operator*() const noexcept { return *p; }
    };

    // This clock starts with the box, and one just started has no 400 s behind it.
    const auto now = std::chrono::steady_clock::now() + std::chrono::hours(1);
    // Discrete VRAM: host MemAvailable (64 MiB) < 256 MiB keeps fresh slots and only TTL-evicts expired slot 0.
    {
      std::vector<FakeSlot> slots{
          FakeSlot{0, false, true, 64u << 20, now - std::chrono::seconds(400), 1},
          FakeSlot{1, false, true, 64u << 20, now - std::chrono::seconds(10), 2},
          FakeSlot{2, false, true, 64u << 20, now - std::chrono::seconds(5), 3},
      };
      std::vector<Ptr> ptrs{Ptr{&slots[0]}, Ptr{&slots[1]}, Ptr{&slots[2]}};
      const auto rr = kps::serve::run_idle_reclaim(
          ptrs,
          /*slot_idle_ttl_s=*/300,
          MuseGlimmerEngine::effective_host_ram_reclaim_mib(256, /*kv_in_host_ram=*/false),
          now,
          [](const FakeSlot& s) { return !s.in_use && (s.touched || s.kv_resident_bytes > 0); },
          [](const FakeSlot& s) { return s.last_used; },
          [](const FakeSlot& s) { return s.last_used_seq; },
          [](FakeSlot& s) {
            s.touched = false;
            s.kv_resident_bytes = 0;
            return true;
          },
          []() noexcept -> uint64_t { return 64ull << 20; });
      assert(rr.ttl_evictions == 1);
      assert(rr.pressure_evictions == 0);
      assert(!slots[0].touched && slots[1].touched && slots[2].touched);
    }
    // UMA / host-backed KV: host MemAvailable (64 MiB) < 256 MiB still evicts oldest idle slots.
    {
      std::vector<FakeSlot> slots{
          FakeSlot{0, false, true, 64u << 20, now - std::chrono::seconds(20), 1},
          FakeSlot{1, false, true, 64u << 20, now - std::chrono::seconds(10), 2},
      };
      std::vector<Ptr> ptrs{Ptr{&slots[0]}, Ptr{&slots[1]}};
      uint64_t avail = 64ull << 20;
      const auto rr = kps::serve::run_idle_reclaim(
          ptrs,
          /*slot_idle_ttl_s=*/300,
          MuseGlimmerEngine::effective_host_ram_reclaim_mib(256, /*kv_in_host_ram=*/true),
          now,
          [](const FakeSlot& s) { return !s.in_use && (s.touched || s.kv_resident_bytes > 0); },
          [](const FakeSlot& s) { return s.last_used; },
          [](const FakeSlot& s) { return s.last_used_seq; },
          [&](FakeSlot& s) {
            s.touched = false;
            s.kv_resident_bytes = 0;
            avail += (256ull << 20);
            return true;
          },
          [&]() noexcept -> uint64_t { return avail; });
      assert(rr.ttl_evictions == 0);
      assert(rr.pressure_evictions == 1);
      assert(!slots[0].touched && slots[1].touched);
    }
    std::printf("[PASS] discrete-VRAM idle reclaim ignores host MemAvailable pressure\n");
  }
  const char* hsaco = std::getenv("ANNUL_MUSE_TEST_HSACO");
#if (defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL) || \
    (defined(ANNUL_HAS_CATALYST_ZE) && ANNUL_HAS_CATALYST_ZE)
  if (!hsaco || hsaco[0] == '\0') {
    std::printf("[SKIP] ANNUL_MUSE_TEST_HSACO not set; skipping live GPU test\n");
    return 0;
  }
#endif
  kps::keel::MuseGlimmerArchConfig arch;
  std::vector<uint8_t> blob;
  kps::keel::muse_test::build_synthetic_muse(arch, blob, 512);
  kps::keel::MuseInitOptions init{};
  init.max_ctx = 2048;
  init.max_batch = 320;
  init.max_slots = 4;
  init.kv_standby_idle_s = 0;  // standby has a seat of its own below
  if (hsaco) init.hsaco_path = hsaco;
  CliOptions opts{};
  opts.ctx = init.max_ctx;
  opts.min_free_ram_mib = 0;
  const auto fresh_seat = [&](auto&& test) {
    kps::keel::muse_test::on_its_own([&] {
      std::string err;
      kps::keel::MuseGlimmerEngine engine;
      if (!engine.init(init, err) || !engine.load_from_memory(blob, arch, err)) {
        std::fprintf(stderr, "tiny model did not load: %s\n", err.c_str());
        std::exit(1);
      }
      MuseScheduler sched(engine, tokenizer(), opts);
      test(sched);
    });
  };
  fresh_seat(test_a_warm_page_meets_strangers);
  fresh_seat(test_what_continues_a_page);
  fresh_seat(test_a_page_meets_only_its_owner_here);
  fresh_seat(test_a_page_goes_when_its_own_time_is_up);
  fresh_seat(test_a_stopped_call_keeps_the_page);
  fresh_seat([&](MuseScheduler& s) { test_a_full_seat_gives_its_oldest_page(s, init.max_slots); });
  kps::keel::muse_test::on_its_own([&] {
    auto idle = init;
    idle.kv_standby_idle_s = 1;
    idle.kv_standby_from_pct = 0;  // by the clock alone
    idle.min_free_ram_mib = 64;
    std::string err;
    kps::keel::MuseGlimmerEngine engine;
    if (!engine.init(idle, err) || !engine.load_from_memory(blob, arch, err)) {
      std::fprintf(stderr, "tiny model did not load: %s\n", err.c_str());
      std::exit(1);
    }
    if (engine.standby_idle_s() == 0) {
      std::printf("[SKIP] no card for an idle page to leave\n");
      return;
    }
    MuseScheduler sched(engine, tokenizer(), opts);
    test_an_idle_page_waits_in_standby(engine, sched, idle.max_slots);
  });
  struct { int32_t from_pct; size_t room; bool stay; } const rooms[] = {  // six talks take nearly 6 MB
      {75, size_t{64} << 20, true}, {75, size_t{6} << 20, false}, {0, size_t{64} << 20, false}, {75, 0u, false}};  // 0: nobody said how much
  for (const auto& room : rooms) {
    kps::keel::muse_test::on_its_own([&] {
      auto seat = init;
      seat.kv_standby_idle_s = 1;
      seat.kv_standby_from_pct = room.from_pct;
      seat.kv_pool_bytes = room.room;
      seat.max_slots = 8;
      seat.min_free_ram_mib = 64;
      std::string err;
      kps::keel::MuseGlimmerEngine engine;
      if (!engine.init(seat, err) || !engine.load_from_memory(blob, arch, err)) {
        std::fprintf(stderr, "tiny model did not load: %s\n", err.c_str());
        std::exit(1);
      }
      if (engine.standby_idle_s() == 0) {
        std::printf("[SKIP] no card for an idle page to leave\n");
        return;
      }
      auto how = opts;
      how.ctx = seat.max_ctx;
      MuseScheduler sched(engine, tokenizer(), how);
      test_talks_stay_on_a_card_with_room(engine, sched, room.stay);
    });
  }
  struct { const char* where; int32_t idle_s, lanes; bool parked; } const homes[] = {
      {"in its lane, no standby", 0, 4, false}, {"in its lane", 3600, 4, false}, {"parked", 120, 4, true}, {"only its lane is free", 3600, 1, false}};
  for (const auto& home : homes) {
    kps::keel::muse_test::on_its_own([&] {
      auto seat = init;
      seat.kv_standby_idle_s = home.idle_s;
      seat.kv_standby_from_pct = 0;
      seat.max_slots = home.lanes;
      seat.slot_idle_ttl_s = 104400;
      seat.min_free_ram_mib = 64;
      std::string err;
      kps::keel::MuseGlimmerEngine engine;
      if (!engine.init(seat, err) || !engine.load_from_memory(blob, arch, err)) {
        std::fprintf(stderr, "tiny model did not load: %s\n", err.c_str());
        std::exit(1);
      }
      if (home.idle_s > 0 && engine.standby_idle_s() == 0) {
        std::printf("[SKIP] no card for an idle page to leave\n");
        return;
      }
      auto long_time = opts;
      long_time.slot_idle_ttl_s = 104400;
      MuseScheduler sched(engine, tokenizer(), long_time);
      test_his_talk_outlives_those_who_start_from_it(engine, sched, home.parked, home.where);
    });
  }
  kps::keel::muse_test::on_its_own([&] {
    auto seat = init;
    seat.kv_standby_idle_s = seat.max_slots = 1;
    seat.kv_standby_from_pct = 0;
    seat.max_ctx = 16384;
    seat.slot_idle_ttl_s = 104400;
    seat.min_free_ram_mib = 64;
    std::string err;
    kps::keel::MuseGlimmerEngine engine;
    if (!engine.init(seat, err) || !engine.load_from_memory(blob, arch, err)) {
      std::fprintf(stderr, "tiny model did not load: %s\n", err.c_str());
      std::exit(1);
    }
    if (engine.standby_idle_s() == 0) {
      std::printf("[SKIP] no card for an idle page to leave\n");
      return;
    }
    auto long_time = opts;
    long_time.slot_idle_ttl_s = 104400;
    long_time.ctx = seat.max_ctx;
    MuseScheduler sched(engine, tokenizer(), long_time);
    test_no_page_runs_out_while_its_caller_waits(engine, sched);
  });
  for (const int32_t unnamed : {0, 1800}) {
    kps::keel::muse_test::on_its_own([&] {
      auto seat = init;
      auto how = opts;
      seat.kv_standby_idle_s = 0;
      seat.max_slots = 4;
      seat.slot_idle_ttl_s = how.slot_idle_ttl_s = 104400;
      seat.min_free_ram_mib = 64;
      how.slot_idle_default_s = unnamed;
      std::string err;
      kps::keel::MuseGlimmerEngine engine;
      if (!engine.init(seat, err) || !engine.load_from_memory(blob, arch, err)) {
        std::fprintf(stderr, "tiny model did not load: %s\n", err.c_str());
        std::exit(1);
      }
      MuseScheduler sched(engine, tokenizer(), how);
      test_who_names_no_time_gets_the_default(sched, how, seat.max_slots);
    });
  }
  for (const int32_t limit : {0, kps::keel::kNeverIdleS}) {
    kps::keel::muse_test::on_its_own([&] {
      auto seat = init;
      auto how = opts;
      seat.slot_idle_ttl_s = how.slot_idle_ttl_s = limit;
      std::string err;
      kps::keel::MuseGlimmerEngine engine;
      if (!engine.init(seat, err) || !engine.load_from_memory(blob, arch, err)) {
        std::fprintf(stderr, "tiny model did not load: %s\n", err.c_str());
        std::exit(1);
      }
      MuseScheduler sched(engine, tokenizer(), how);
      test_nothing_kept_or_never_given_up(engine, sched, how);
    });
  }
  for (const int32_t idle_s : {0, 3600}) {
    kps::keel::muse_test::on_its_own([&] {
      auto seat = init;
      seat.kv_standby_idle_s = idle_s;
      seat.min_free_ram_mib = 64;
      std::string err;
      kps::keel::MuseGlimmerEngine engine;
      if (!engine.init(seat, err) || !engine.load_from_memory(blob, arch, err)) {
        std::fprintf(stderr, "tiny model did not load: %s\n", err.c_str());
        std::exit(1);
      }
      auto learns = opts;
      learns.ngram_map_k_mode = 1;
      MuseScheduler sched(engine, tokenizer(), learns);
      test_a_call_that_keeps_nothing_here(engine, sched);
      test_a_step_that_fails_empties_its_lane(engine, sched, seat.max_ctx);
    });
  }
  kps::keel::muse_test::on_its_own([&] { test_chunked_prefill_interleaves_sjf_cancel_and_short_page(blob, arch, hsaco); });
  kps::keel::muse_test::on_its_own([&] { test_prefill_layer_groups_parity_and_interleave(blob, arch, hsaco); });
  kps::keel::muse_test::on_its_own([&] { test_dynamic_concurrency_crossover_e2e(blob, arch, hsaco); });
  kps::keel::muse_test::on_its_own([&] { test_one_oom_slot_does_not_fail_its_wave(blob, arch, hsaco); });
  kps::keel::muse_test::on_its_own([&] { test_memory_that_runs_out_costs_no_page(blob, arch, hsaco); });
  {
    using E = kps::keel::MuseGlimmerEngine;
    // Batched graphs (single_slot_id=-1, kv_generation=0) and live-gen / peer-slot graphs stay intact.
    assert(!E::is_stale_slot_graph_key(-1, 0, 0, 2));
    assert(!E::is_stale_slot_graph_key(1, 1, 0, 2));
    assert(!E::is_stale_slot_graph_key(0, 2, 0, 2));
    assert(!E::is_stale_slot_graph_key(0, 0, 0, 2));
    // Old kv_generation for the same slot is permanently unreachable and MUST be purged.
    assert(E::is_stale_slot_graph_key(0, 1, 0, 2));
    assert(E::is_stale_slot_graph_key(3, 5, 3, 6));
    // Tight discrete CUDA GPUs (<=16 GiB) cap graph cache at 24; >16 GiB & UMA keep 256.
    assert(E::compute_cuda_graph_cache_cap(false, 10ull << 30) == 24u);
    assert(E::compute_cuda_graph_cache_cap(false, 12ull << 30) == 24u);
    assert(E::compute_cuda_graph_cache_cap(false, 16ull << 30) == 24u);
    assert(E::compute_cuda_graph_cache_cap(false, 24ull << 30) == 256u);
    assert(E::compute_cuda_graph_cache_cap(true, 16ull << 30) == 256u);
    assert(E::compute_cuda_graph_cache_cap(true, 128ull << 30) == 256u);
    std::printf("[PASS] stale single-slot graph purge predicate and <=16 GiB CUDA graph cache cap\n");
  }
  {
    // Wave 2: shared kps::serve::effective_thinking_answer_room + CLI/request parsing + forced to=self->to=user closure
    assert(kps::serve::effective_thinking_answer_room(-1, 0, 512) == 0);
    assert(kps::serve::effective_thinking_answer_room(-1, 256, 2) == 0);
    assert(kps::serve::effective_thinking_answer_room(-1, 256, 400) == 200);
    assert(kps::serve::effective_thinking_answer_room(-1, 256, 1024) == 256);
    assert(kps::serve::effective_thinking_answer_room(0, 256, 1024) == 0);
    assert(kps::serve::effective_thinking_answer_room(128, 256, 1024) == 128);

    CliOptions cli{};
    std::string cli_err;
    char a0[] = "annul_muse_serve";
    char am[] = "--model";
    char mv[] = "dummy";
    char a1[] = "--thinking-answer-room";
    char a2[] = "256";
    char* argv_ok[] = {a0, am, mv, a1, a2};
    assert(parse_cli(5, argv_ok, cli, cli_err) && cli.thinking_answer_room == 256);

    char a_bad[] = "70000";
    char* argv_bad[] = {a0, am, mv, a1, a_bad};
    assert(!parse_cli(5, argv_bad, cli, cli_err));

    const auto r_top = parse_openai_chat_request(
        R"({"messages":[{"role":"user","content":"hi"}],"max_tokens":512,"thinking_answer_room":128})", cli);
    assert(r_top.thinking_answer_room == 128);
    const auto r_kw = parse_openai_chat_request(
        R"({"messages":[{"role":"user","content":"hi"}],"max_tokens":512,"chat_template_kwargs":{"thinking_answer_room":64}})", cli);
    assert(r_kw.thinking_answer_room == 64);
    const auto r_off = parse_openai_chat_request(
        R"({"messages":[{"role":"user","content":"hi"}],"max_tokens":512,"thinking_answer_room":0})", cli);
    assert(r_off.thinking_answer_room == 0);

    // Forced channel closure from to=self -> <|eom|><|start|>assistant to=user<|message|>
    // must flush buffered kGuard reasoning without leaking <|eom|>, keep reasoning_tokens exact,
    // honor exclude_reasoning, and deliver non-empty answer content.
    MuseStreamChannelParser p;
    std::string reasoning_acc, content_acc;
    auto feed_and_acc = [&](std::string_view chunk) {
      const auto d = p.feed(chunk);
      reasoning_acc += d.reasoning;
      content_acc += d.content;
    };
    feed_and_acc("<|start|>assistant to=self<|message|>");
    assert(p.in_self_body());
    feed_and_acc("4");
    feed_and_acc(" + ");
    feed_and_acc("4");
    assert(p.in_self_body());
    // Inject forced close sequence
    feed_and_acc("<|eom|>");
    assert(!p.in_self_body());
    feed_and_acc("<|start|>");
    feed_and_acc("assistant");
    feed_and_acc(" to=user");
    feed_and_acc("<|message|>");
    assert(!p.in_self_body());
    feed_and_acc("The answer is 8.");
    const auto fin = p.finish(false);
    reasoning_acc += fin.reasoning;
    content_acc += fin.content;
    assert(reasoning_acc == "4 + 4");
    assert(content_acc == "The answer is 8.");
    assert(content_acc.find("<|eom|>") == std::string::npos);
    assert(content_acc.find("<|message|>") == std::string::npos);
    assert(p.reasoning_tokens() == 3);
    std::printf("[PASS] Wave 2 shared thinking-answer-room math, CLI/JSON parsing, and forced to=self->to=user closure\n");
  }
  {
    // Wave 6 P0-B: heterogeneous per-slot sampling inside ONE Coupled Gumbel-Max DFlash-2 tree wave.
    SamplingConfig s_greedy{};
    s_greedy.temperature = 0.0;
    s_greedy.top_p = 1.0;
    s_greedy.min_p = 0.0;
    s_greedy.top_k = 0;

    SamplingConfig s_code{};
    s_code.temperature = 0.7;
    s_code.top_p = 0.95;
    s_code.min_p = 0.0;
    s_code.top_k = 64;

    SamplingConfig s_chat{};
    s_chat.temperature = 1.0;
    s_chat.top_p = 1.0;
    s_chat.min_p = 0.05;
    s_chat.top_k = 128;

    assert(!tree_sampling_compatible(s_greedy, s_code));
    assert(!tree_sampling_compatible(s_code, s_chat));
    assert(!tree_sampling_compatible(s_greedy, s_chat));

    const std::array<int32_t, 4> sids{10, 20, 30, 40};
    const std::array<const SamplingConfig*, 3> mixed3{&s_greedy, &s_code, &s_chat};

    // Coupled Gumbel-Max DFlash-2 (allow_heterogeneous_sampling=true): all 3 join ONE unified wave.tree
    // with wave.n_plain == 0 even when allow_split=false (--mixed-tree off).
    const auto w_unified = plan_muse_tree_wave(
        std::span(sids).first(3), mixed3, /*allow_split=*/false, /*allow_heterogeneous_sampling=*/true);
    assert(w_unified.n_tree == 3u && w_unified.n_plain == 0u);
    assert(w_unified.tree[0] == 10 && w_unified.tree[1] == 20 && w_unified.tree[2] == 30);

    // With a 4th ineligible slot (nullptr): allow_split=false falls back cleanly; allow_split=true keeps all 3
    // heterogeneous slots together in wave.tree and isolates only the ineligible slot in wave.plain.
    const std::array<const SamplingConfig*, 4> mixed4{&s_greedy, &s_code, nullptr, &s_chat};
    const auto w_nosplit = plan_muse_tree_wave(
        sids, mixed4, /*allow_split=*/false, /*allow_heterogeneous_sampling=*/true);
    assert(w_nosplit.n_tree == 0u && w_nosplit.n_plain == 0u);
    const auto w_split = plan_muse_tree_wave(
        sids, mixed4, /*allow_split=*/true, /*allow_heterogeneous_sampling=*/true);
    assert(w_split.n_tree == 3u && w_split.n_plain == 1u);
    assert(w_split.tree[0] == 10 && w_split.tree[1] == 20 && w_split.tree[2] == 40 && w_split.plain[0] == 30);

    // SoloSpec / legacy !coupled_gumbel (allow_heterogeneous_sampling=false): tree_sampling_compatible stays strict!
    const auto w_legacy_nosplit = plan_muse_tree_wave(
        std::span(sids).first(3), mixed3, /*allow_split=*/false, /*allow_heterogeneous_sampling=*/false);
    assert(w_legacy_nosplit.n_tree == 0u && w_legacy_nosplit.n_plain == 0u);
    const auto w_legacy_split = plan_muse_tree_wave(
        std::span(sids).first(3), mixed3, /*allow_split=*/true, /*allow_heterogeneous_sampling=*/false);
    assert(w_legacy_split.n_tree == 1u && w_legacy_split.n_plain == 2u);
    std::printf("[PASS] Wave 6 P0-B heterogeneous Coupled Gumbel-Max wave planning (unified T=0.0 + T=0.7 + T=1.0, strict legacy/SoloSpec)\n");
  }
  {
    // Wave 6 P1: --dflash-tree-nodes auto / --dflash-sam-hybrid CLI, Dense 32<->16 hysteresis,
    // and MuseToolConstraint::propose_forced_prefix in InHeader + InAtemName.
    {
      CliOptions o{};
      std::string e;
      const char* argv[] = {"annul_muse_serve", "--self-test", "--dflash-tree-nodes", "auto", "--no-dflash-sam-hybrid"};
      assert(parse_cli(5, const_cast<char**>(argv), o, e));
      assert(o.dflash_tree_auto() && o.dflash_tree_max_nodes() == 32 && !o.dflash_sam_hybrid);
    }
    {
      CliOptions o{};
      std::string e;
      const char* argv[] = {"annul_muse_serve", "--self-test", "--assistant", "a",
                            "--dflash-tree-nodes", "auto", "--dflash-resume-sampled", "--dflash-sam-hybrid"};
      assert(parse_cli(8, const_cast<char**>(argv), o, e));
      assert(o.dflash_tree_auto() && o.dflash_sam_hybrid && o.dflash_resume_sampled);
    }
    {
      CliOptions o{};
      std::string e;
      const char* argv[] = {"annul_muse_serve", "--self-test", "--dflash-tree-nodes", "16"};
      assert(parse_cli(4, const_cast<char**>(argv), o, e));
      assert(!o.dflash_tree_auto() && o.dflash_tree_nodes == 16 && o.dflash_tree_max_nodes() == 16 && o.dflash_sam_hybrid);
    }
    for (const char* bad : {"1", "-1", "65", "bogus"}) {
      CliOptions o{};
      std::string e;
      const char* argv[] = {"annul_muse_serve", "--self-test", "--dflash-tree-nodes", bad};
      assert(!parse_cli(4, const_cast<char**>(argv), o, e));
    }

    // Dense 30B 2-bucket (32 <-> 16) hysteresis transitions & deadband (strictly {16, 32}).
    {
      DenseTreeHysteresisState hs{};
      assert(hs.select_nodes(1024, false) == 32);
      // Deadband [3.2, 3.8): EMA=3.5 keeps 32.
      hs.df_al_ema = 3.5;
      assert(hs.select_nodes(1024, false) == 32);
      // Drop below 3.2 -> downshift 32 -> 16.
      hs.df_al_ema = 3.1;
      assert(hs.select_nodes(1024, false) == 16);
      // Deadband [3.2, 3.8): EMA=3.5 stays 16 (no oscillation).
      hs.df_al_ema = 3.5;
      assert(hs.select_nodes(1024, false) == 16);
      // Rise >= 3.8 with pos < 65536 -> upshift 16 -> 32.
      hs.df_al_ema = 3.85;
      assert(hs.select_nodes(1024, false) == 32);
      // Long context pos >= 65536 ALWAYS selects 16 even with high EMA and structured transition.
      hs.df_al_ema = 6.0;
      assert(hs.select_nodes(65536, true) == 16);
      assert(hs.select_nodes(70000, false) == 16);
      // Short context, downshifted in to=self (ema=2.5), then transition into to=user/tool -> immediate upshift 16 -> 32.
      hs.df_al_ema = 2.5;
      assert(hs.select_nodes(4096, false) == 16);
      assert(hs.select_nodes(4096, true) == 32);
      // Next step still in structured stays 32 without oscillating.
      assert(hs.select_nodes(4100, true) == 32);
      // Observe low acceptance steps drives EMA below 3.2 and cleanly downshifts to 16.
      for (int i = 0; i < 6; ++i) hs.observe_step(2);
      assert(hs.df_al_ema < 3.2);
      assert(hs.select_nodes(4120, true) == 16);
      // Stays 16 on next step (no ping-pong while still in structured).
      assert(hs.select_nodes(4122, true) == 16);
    }

    // MuseToolConstraint::propose_forced_prefix in State::InHeader and State::InAtemName.
    {
      const auto& tok = tokenizer();
      const auto special = MuseSpecialTokens::resolve(tok, kps::keel::MuseGlimmerArchConfig{});
      ParsedChatRequest req{};
      req.tool_choice = ToolChoiceMode::Required;
      req.offered_tool_names = {"get_weather_forecast"};
      MuseToolConstraint tc{};
      std::string terr;
      assert(tc.init(tok, special, req, terr) && tc.active());

      auto enc = [&](std::string_view s, bool parse_special) {
        auto u64 = kps::keel::tokenize(tok, std::string(s), false, parse_special);
        std::vector<int32_t> out;
        out.reserve(u64.size());
        for (auto id : u64) out.push_back(static_cast<int32_t>(id));
        return out;
      };

      // At trie root (branching across " to=" and "to="), forced prefix is 0.
      int32_t spine[15]{};
      assert(tc.propose_forced_prefix(15, spine) == 0);

      // Step " to=g" -> unique suffix "et_weather_forecast<|message|>" is forced!
      const auto hdr_prefix = enc(" to=g", true);
      for (int32_t id : hdr_prefix) assert(tc.take_drafted(id, tok));
      const auto expected_rem = enc("et_weather_forecast<|message|>", true);
      const int32_t n_hdr = tc.propose_forced_prefix(15, spine);
      assert(n_hdr == std::min<int32_t>(15, static_cast<int32_t>(expected_rem.size())));
      for (int32_t i = 0; i < n_hdr; ++i) assert(spine[i] == expected_rem[static_cast<size_t>(i)]);

      // Feed entire forced remainder to transition into State::InBody -> propose_forced_prefix returns 0.
      for (int32_t id : expected_rem) assert(tc.take_drafted(id, tok));
      assert(tc.propose_forced_prefix(15, spine) == 0);

      // Trigger <atem:invoke name -> State::InAtemName, step "=\"" -> unique tool name prefix is forced!
      const auto trig = enc("<atem:invoke name", false);
      for (int32_t id : trig) assert(tc.take_drafted(id, tok));
      const auto eq_quote = enc("=\"", false);
      for (int32_t id : eq_quote) assert(tc.take_drafted(id, tok));
      const auto expected_name = enc("get_weather_forecast", false);
      const int32_t n_atem = tc.propose_forced_prefix(15, spine);
      assert(n_atem == std::min<int32_t>(15, static_cast<int32_t>(expected_name.size())));
      for (int32_t i = 0; i < n_atem; ++i) assert(spine[i] == expected_name[static_cast<size_t>(i)]);
    }

    // Per-slot SuffixAutomaton lazy init (Wave 6.1 Rec B) and isolation inside MuseJob (zero cross-tenant sharing).
    {
      ParsedChatRequest req{};
      std::vector<int32_t> p1{10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 10, 11, 12, 13, 14, 15};
      std::vector<int32_t> p2{50, 51, 52, 53, 54, 55, 56, 57};
      MuseJob j1("j1", 1, p1, req, MuseToolConstraint{}, false, false, /*dflash_sam_hybrid=*/true);
      MuseJob j2("j2", 2, p2, req, MuseToolConstraint{}, false, false, /*dflash_sam_hybrid=*/true);
      // Lazy init: HTTP-thread MuseJob construction must NOT eagerly build the SAM before admission.
      assert(j1.local_sam.size() == 0u && j2.local_sam.size() == 0u);
      j1.local_sam.sync_history(j1.history);
      j2.local_sam.sync_history(j2.history);
      std::vector<int32_t> d1, d2;
      int32_t ml1 = 0, ml2 = 0;
      const int32_t n1 = j1.local_sam.propose_self_suffix(6, 10, 256, d1, &ml1);
      assert(n1 == 10);
      assert(ml1 == 6 && d1[0] == 16 && d1[1] == 17 && d1[2] == 18 && d1[3] == 19);
      assert(j2.local_sam.propose_self_suffix(6, 10, 256, d2, &ml2) == 0);
      // turn_to() resets synced state lazily without eagerly rebuilding SAM before decode begins.
      MuseDayPage alt_day{};
      alt_day.day = 2;
      alt_day.toks = {10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 10, 11, 12, 13, 14, 15};
      j1.turn_to(alt_day);
      assert(j1.local_sam.size() == 0u);
      j1.local_sam.sync_history(j1.history);
      assert(j1.local_sam.size() == alt_day.toks.size());
    }

    // Wave 6.1 Rec A: B >= 2 concurrent masked tool-constraint slots in wave.plain under --mixed-tree
    // keep DFlash-2 context taps synchronized so they immediately resume tree drafting once sample_next clears refused_.
    {
      const auto& tok = tokenizer();
      const auto special = MuseSpecialTokens::resolve(tok, kps::keel::MuseGlimmerArchConfig{});
      ParsedChatRequest tool_req{};
      tool_req.tool_choice = ToolChoiceMode::Required;
      tool_req.offered_tool_names = {"get_weather_forecast"};
      tool_req.sampling.temperature = 0.0;
      MuseToolConstraint tc0{}, tc1{};
      std::string terr;
      assert(tc0.init(tok, special, tool_req, terr) && tc0.active());
      assert(tc1.init(tok, special, tool_req, terr) && tc1.active());
      // Simulate both concurrent tool callers hitting a 1-token refused_ header step on the same tick.
      const auto bad_tok = static_cast<int32_t>(kps::keel::tokenize(tok, "hello", false, false).front());
      assert(!tc0.take_drafted(bad_tok, tok) && !tc0.may_draft());
      assert(!tc1.take_drafted(bad_tok, tok) && !tc1.may_draft());
      MuseJob tj0("t0", 1, {1, 2, 3}, tool_req, std::move(tc0), false, false, true);
      MuseJob tj1("t1", 2, {1, 2, 3}, tool_req, std::move(tc1), false, false, true);
      assert(tree_job_fits(tj0, false) && !tree_job_eligible(tj0, false));
      assert(tree_job_fits(tj1, false) && !tree_job_eligible(tj1, false));

      const std::array<int32_t, 2> pair_sids{0, 1};
      const std::array<const MuseJob*, 2> pair_jobs{&tj0, &tj1};
      const auto is_masked_pause = [&](int32_t sid) noexcept {
        const auto& j = *pair_jobs[static_cast<size_t>(sid)];
        return j.constraint.active() && !j.constraint.may_draft() && tree_job_fits(j, false);
      };
      // Under --mixed-tree (fallback_can_resume=false), B=2 concurrent masked tool slots keep DFlash-2 taps synced!
      assert(should_resume_plain_dflash_taps(false, true, pair_sids, is_masked_pause));
      // B=1 delegates to prefill_slot directly (returns false here so only B>=2 triggers batched ResumeSampled).
      assert(!should_resume_plain_dflash_taps(false, true, std::span(pair_sids).first(1), is_masked_pause));
      // If a peer is NOT a masked tool pause (e.g. greedy AR crossover or stop_seqs), refuse to avoid extra tap cost.
      ParsedChatRequest greedy_req{};
      greedy_req.sampling.temperature = 0.0;
      MuseJob gj("g0", 3, {1, 2, 3}, greedy_req, MuseToolConstraint{}, false, false, true);
      const std::array<const MuseJob*, 2> mixed_plain{&tj0, &gj};
      assert(!should_resume_plain_dflash_taps(false, true, pair_sids, [&](int32_t sid) noexcept {
        const auto& j = *mixed_plain[static_cast<size_t>(sid)];
        return j.constraint.active() && !j.constraint.may_draft() && tree_job_fits(j, false);
      }));
      // Fallback resume_sampled=true always stays honored.
      assert(should_resume_plain_dflash_taps(true, false, std::span(pair_sids).first(1), [&](int32_t) noexcept {
        return false;
      }));
      // PP plain cohort ring round clamp: an all-masked-tool-pause wave (wave.n_tree == 0, !mixed_tree, B >= pp_stages)
      // runs 1 pipelined masked round and immediately returns to run_pp_dflash2_cohort_ring, while crossover waves keep 64.
      assert(clamp_pp_plain_ring_rounds(64, /*all_masked_tool_pause=*/true) == 1);
      assert(clamp_pp_plain_ring_rounds(16, /*all_masked_tool_pause=*/true) == 1);
      assert(clamp_pp_plain_ring_rounds(0, /*all_masked_tool_pause=*/true) == 0);
      assert(clamp_pp_plain_ring_rounds(64, /*all_masked_tool_pause=*/false) == 64);
      // Never sleep 1s when active_sids is empty because maybe_force_answer_transition stepped all decoding slots.
      assert(scheduler_should_idle_wait(/*active_sids=*/0u, /*prefilling=*/0, /*decoding=*/0));
      assert(!scheduler_should_idle_wait(/*active_sids=*/0u, /*prefilling=*/0, /*decoding=*/1));
      assert(!scheduler_should_idle_wait(/*active_sids=*/0u, /*prefilling=*/1, /*decoding=*/0));
      assert(!scheduler_should_idle_wait(/*active_sids=*/1u, /*prefilling=*/0, /*decoding=*/1));
    }

    std::printf("[PASS] Wave 6 P1 + 6.1: --dflash-tree-nodes auto, 32<->16 hysteresis, tool-trie forced spine, lazy per-slot SAM, B>=2 masked tool tap sync\n");
  }
  return kps::keel::muse_test::all_tests_ran();
}
