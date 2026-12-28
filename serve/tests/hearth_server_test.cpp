// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// Host test suite for Clean-Room Catalyst-AQL Hearth Serving Layer:
//   - OpenAI /v1/chat/completions JSON parser
//   - Harmony TypeScript tool renderer & full token prompt encoder
//   - O(N) incremental Harmony stream parser (analysis, tool_calls in both header
//     orders, final, UTF-8 multi-byte split safety, zero control-token leakage)
//   - HearthNgramMapDrafter exact draft + greedy & Leviathan stochastic verify
//   - Full HearthServer + MockHearthAqlBackend:
//       * 28 concurrent requests racing through mixed prefill + ragged verify frames
//       * Scope-fenced owner-private prefix cache hit, reuse, rollback & isolation
//       * Reasoning budget enforcement forcing analysis -> final transition
//       * Live HttpEdge HTTP/1.1 + SSE + /health + /v1/models + /slots + /slots/evict
//       * Client disconnect mid-stream cancellation & clean slot release

#undef NDEBUG
#include <cassert>

#include "kps/keel/annul_commit.hpp"
#include "kps/keel/hearth_aql_backend.hpp"
#include "kps/keel/tokenizer.hpp"
#include "kps/serve/hearth_harmony.hpp"
#include "kps/serve/hearth_server.hpp"
#include "kps/serve/page_match.hpp"
#include "kps/serve/http_edge.hpp"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <iostream>
#include <map>
#include <mutex>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

namespace {

using namespace kps::keel;
using namespace kps::serve;

// ---------------------------------------------------------------------------
// Synthetic GPT-4o Byte-Level BPE Tokenizer with Harmony Control Tokens
// ---------------------------------------------------------------------------

std::string utf8_from_cp(uint32_t cp) {
  std::string out;
  if (cp < 0x80) {
    out.push_back(static_cast<char>(cp));
  } else if (cp < 0x800) {
    out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
    out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
  } else {
    out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
    out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
    out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
  }
  return out;
}

TokenizerTable make_harmony_test_tokenizer() {
  TokenizerTable t;
  t.model = "gpt2";
  t.pre = "gpt-4o";

  // Build exact GPT-2 byte-to-unicode table for all 256 byte values.
  std::array<bool, 256> direct{};
  for (int b = 33; b <= 126; ++b) direct[b] = true;
  for (int b = 161; b <= 172; ++b) direct[b] = true;
  for (int b = 174; b <= 255; ++b) direct[b] = true;

  uint32_t extra = 256;
  std::array<std::string, 256> b2u;
  for (int b = 0; b < 256; ++b) {
    b2u[b] = direct[b] ? utf8_from_cp(static_cast<uint32_t>(b)) : utf8_from_cp(extra++);
    t.tokens.push_back(b2u[b]);
    t.token_types.push_back(static_cast<uint8_t>(TokenType::Normal));
  }

  // Add one dummy merge so encode_ready == true while keeping single-byte pieces exact.
  t.tokens.push_back("th");
  t.token_types.push_back(static_cast<uint8_t>(TokenType::Normal));
  t.bpe_ranks.emplace("t h", 0);

  // Add Harmony control tokens at deterministic IDs.
  auto add_ctrl = [&](const char* lit) -> uint64_t {
    const uint64_t id = t.tokens.size();
    t.tokens.push_back(lit);
    t.token_types.push_back(static_cast<uint8_t>(TokenType::Control));
    return id;
  };
  (void)add_ctrl("<|start|>");
  (void)add_ctrl("<|end|>");
  (void)add_ctrl("<|message|>");
  (void)add_ctrl("<|channel|>");
  (void)add_ctrl("<|constrain|>");
  (void)add_ctrl("<|call|>");
  const uint64_t ret_id = add_ctrl("<|return|>");
  const uint64_t eot_id = add_ctrl("<|endoftext|>");

  t.eos_id = ret_id;
  t.eos_known = true;
  t.eot_id = eot_id;
  t.eot_known = true;

  finalize_tokenizer_table(&t);
  assert(t.loaded);
  assert(t.encode_ready);
  return t;
}

std::vector<int32_t> encode_harmony_script(const TokenizerTable& tok, std::string_view raw) {
  const auto ids = encode_text(tok, std::string(raw), /*parse_special=*/true);
  std::vector<int32_t> out;
  out.reserve(ids.size());
  for (uint64_t id : ids) out.push_back(static_cast<int32_t>(id));
  return out;
}

// ---------------------------------------------------------------------------
// Strict MockHearthAqlBackend verifying every ABI & KV custody invariant
// ---------------------------------------------------------------------------

class MockHearthAqlBackend final : public HearthAqlBackend {
 public:
  std::atomic<int32_t> most_read_beside_a_writer{0}, most_read_alone{0};  // prompt tokens in one frame
  std::atomic<int32_t> us_per_prompt_token{0};
  std::vector<std::pair<bool, double>> steps_with_writers;  // did it read as well, and how long it took, in ms
  std::vector<int32_t> read_for;                            // the slot whose prompt each reading step read
  std::function<void()> while_writing;

  using ScriptResolver = std::function<std::vector<int32_t>(const std::string& prompt_text)>;

  explicit MockHearthAqlBackend(const TokenizerTable& tok, ScriptResolver resolver,
                                int32_t step_delay_us = 0,
                                bool force_ok_after_final = false)
      : tok_(tok),
        resolver_(std::move(resolver)),
        step_delay_us_(step_delay_us),
        force_ok_after_final_(force_ok_after_final) {
    arch_.vocab_size = static_cast<int32_t>(tok.vocab);
    arch_.eos_token_id = static_cast<int32_t>(tok.piece_to_id.at("<|return|>"));
    arch_.end_token_id = static_cast<int32_t>(tok.piece_to_id.at("<|end|>"));
    arch_.call_token_id = static_cast<int32_t>(tok.piece_to_id.at("<|call|>"));
    arch_.max_position_embeddings = 16384;
    arch_.swa_ring = 512;
    arch_.sliding_window = 128;

    dev_.device_ordinal = 0;
    dev_.gcn_arch_name = "mock-gfx1151";
    dev_.compute_units = 40;
    dev_.wavefront_size = 32;
    dev_.is_uma = true;
    dev_.total_vram_bytes = 96ull * 1024ull * 1024ull * 1024ull;
    dev_.free_vram_bytes = 80ull * 1024ull * 1024ull * 1024ull;
  }

  bool init(const HearthInitOptions& options, std::string&) override {
    opts_ = options;
    return true;
  }

  bool load_model(std::string_view, std::string&) override { return true; }
  void shutdown() noexcept override {}

  const HearthArchConfig& arch() const noexcept override { return arch_; }
  const HearthDeviceInfo& device_info() const noexcept override { return dev_; }

  HearthKvPoolStats kv_pool_stats() const noexcept override {
    std::lock_guard<std::mutex> lock(mu_);
    HearthKvPoolStats st;
    st.page_tokens = kHearthDefaultKvPageTokens;
    st.total_pages = 16384;
    st.total_token_capacity = static_cast<int64_t>(st.total_pages) * st.page_tokens;
    int64_t active_toks = 0;
    uint32_t active_pages = 0;
    for (const auto& s : slots_) {
      if (s.state.allocated) {
        active_toks += s.state.seq_len;
        active_pages += s.state.kv_pages_resident;
      }
    }
    st.active_tokens = active_toks;
    st.active_pages = active_pages;
    st.free_pages = st.total_pages > active_pages ? st.total_pages - active_pages : 0;
    st.global_kv_quant = opts_.global_kv_quant;
    return st;
  }

  bool alloc_slot(int32_t slot, int32_t max_ctx, uint64_t scope_id, std::string& err) override {
    std::lock_guard<std::mutex> lock(mu_);
    if (slot < 0 || slot >= kHearthMaxSlots) {
      err = "slot out of range";
      return false;
    }
    if (static_cast<int32_t>(slots_.size()) <= slot) {
      slots_.resize(static_cast<std::size_t>(slot + 1));
    }
    auto& s = slots_[static_cast<std::size_t>(slot)];
    s.state.allocated = true;
    s.state.scope_id = scope_id;
    s.state.max_ctx = max_ctx;
    s.state.seq_len = 0;
    s.state.swa = {};
    s.state.kv_generation = 1;
    s.state.kv_pages_resident = 0;
    s.kv_tokens.clear();
    s.prompt_len = 0;
    s.in_prefill = false;
    s.script.clear();
    return true;
  }

  bool reset_slot(int32_t slot, uint64_t new_scope_id, std::string& err) override {
    std::lock_guard<std::mutex> lock(mu_);
    if (slot < 0 || slot >= static_cast<int32_t>(slots_.size()) || !slots_[slot].state.allocated) {
      err = "reset_slot: invalid slot";
      return false;
    }
    auto& s = slots_[slot];
    assert(new_scope_id != s.state.scope_id);
    s.state.scope_id = new_scope_id;
    s.state.seq_len = 0;
    s.state.swa = {};
    ++s.state.kv_generation;
    s.state.kv_pages_resident = 0;
    s.kv_tokens.clear();
    s.prompt_len = 0;
    s.in_prefill = false;
    s.script.clear();
    ++reset_calls_;
    return true;
  }

  void free_slot(int32_t slot) noexcept override {
    std::lock_guard<std::mutex> lock(mu_);
    if (slot >= 0 && slot < static_cast<int32_t>(slots_.size())) {
      slots_[slot].state.allocated = false;
      slots_[slot].state.seq_len = 0;
      slots_[slot].kv_tokens.clear();
    }
  }

  HearthSlotState slot_state(int32_t slot) const noexcept override {
    std::lock_guard<std::mutex> lock(mu_);
    if (slot < 0 || slot >= static_cast<int32_t>(slots_.size())) return HearthSlotState{};
    return slots_[slot].state;
  }

  bool commit_slot(int32_t slot, int32_t new_seq_len, std::string& err) override {
    std::lock_guard<std::mutex> lock(mu_);
    if (slot < 0 || slot >= static_cast<int32_t>(slots_.size()) || !slots_[slot].state.allocated) {
      err = "commit_slot: invalid slot";
      return false;
    }
    auto& s = slots_[slot];
    if (new_seq_len < 0 || new_seq_len > static_cast<int32_t>(s.kv_tokens.size())) {
      err = "commit_slot: new_seq_len out of range";
      return false;
    }
    s.kv_tokens.resize(static_cast<std::size_t>(new_seq_len));
    s.state.seq_len = new_seq_len;
    s.state.kv_pages_resident = static_cast<uint32_t>(
        (new_seq_len + kHearthDefaultKvPageTokens - 1) / kHearthDefaultKvPageTokens);
    ++commit_calls_;
    return true;
  }

  bool rollback_slot(int32_t slot, int32_t target_seq_len, std::string& err) override {
    std::lock_guard<std::mutex> lock(mu_);
    if (slot < 0 || slot >= static_cast<int32_t>(slots_.size()) || !slots_[slot].state.allocated) {
      err = "rollback_slot: invalid slot";
      return false;
    }
    auto& s = slots_[slot];
    if (target_seq_len < 0 || target_seq_len > static_cast<int32_t>(s.kv_tokens.size())) {
      err = "rollback_slot: target_seq_len out of range";
      return false;
    }
    s.kv_tokens.resize(static_cast<std::size_t>(target_seq_len));
    s.state.seq_len = target_seq_len;
    s.state.kv_pages_resident = static_cast<uint32_t>(
        (target_seq_len + kHearthDefaultKvPageTokens - 1) / kHearthDefaultKvPageTokens);
    ++rollback_calls_;
    return true;
  }

  bool forward_mixed_frame(const HearthMixedFrame& frame,
                           HearthForwardOutput& out,
                           std::string& err) override {
    const auto began = std::chrono::steady_clock::now();
    if (const int32_t us = step_delay_us_ + us_per_prompt_token * frame.total_prefill_rows(); us > 0) {
      std::this_thread::sleep_for(std::chrono::microseconds(us));
    }

    std::lock_guard<std::mutex> lock(mu_);
    if (frame.decode_owners > 0) {
      steps_with_writers.emplace_back(frame.prefill_owners > 0, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - began).count());
    }
    const int32_t max_slots = static_cast<int32_t>(slots_.size());
    if (!frame.validate(max_slots, arch_.swa_ring, arch_.sliding_window)) {
      err = "HearthMixedFrame::validate() failed";
      return false;
    }

    if (while_writing && frame.decode_owners > 0) while_writing();
    ++total_frames_;
    if (frame.decode_owners > 0 && frame.prefill_owners > 0) ++mixed_frames_;
    if (frame.prefill_owners > 0) read_for.push_back(frame.prefill[0].slot);
    auto& most_read = frame.decode_owners > 0 ? most_read_beside_a_writer : most_read_alone;
    most_read = std::max<int32_t>(most_read, frame.total_prefill_rows());
    if (frame.decode_owners > max_decode_owners_) max_decode_owners_ = frame.decode_owners;
    if (frame.decode_owners + frame.prefill_owners > max_frame_owners_) {
      max_frame_owners_ = frame.decode_owners + frame.prefill_owners;
    }

    const int32_t n_logit_rows = frame.total_logit_rows();
    const int32_t vocab = arch_.vocab_size;
    logits_buf_.assign(static_cast<std::size_t>(n_logit_rows) * static_cast<std::size_t>(vocab), -10.0f);

    std::size_t logit_row = 0;

    // Process decode / ragged speculative verify owners.
    for (int32_t i = 0; i < frame.decode_owners; ++i) {
      const auto& d = frame.decode[static_cast<std::size_t>(i)];
      auto& s = slots_[static_cast<std::size_t>(d.slot)];
      assert(s.state.allocated);
      assert(d.first_pos == s.state.seq_len);
      turn_ring(s, d.first_pos, d.n_rows);
      if (d.n_rows > 1) ++ragged_verify_spans_;
      seen_adapter_ids_.push_back(d.adapter_id);

      // Write all n_rows into provisional KV.
      s.kv_tokens.resize(static_cast<std::size_t>(d.first_pos + d.n_rows));
      for (int32_t r = 0; r < d.n_rows; ++r) {
        s.kv_tokens[static_cast<std::size_t>(d.first_pos + r)] = d.tokens[static_cast<std::size_t>(r)];
      }

      // Emit logits for each requested row based on script position after (first_pos + r).
      for (int32_t r = 0; r < d.n_rows; ++r) {
        if (!d.emit_all_logits && r + 1 != d.n_rows) continue;
        const int32_t abs_pos = d.first_pos + r;
        const int32_t next_tok = predict_next_token(s, abs_pos);
        float* row_ptr = logits_buf_.data() + logit_row * static_cast<std::size_t>(vocab);
        row_ptr[next_tok] = 20.0f;
        ++logit_row;
      }
    }

    // Process prefill owners.
    for (int32_t i = 0; i < frame.prefill_owners; ++i) {
      const auto& p = frame.prefill[static_cast<std::size_t>(i)];
      auto& s = slots_[static_cast<std::size_t>(p.slot)];
      assert(s.state.allocated);
      assert(p.first_pos == s.state.seq_len);
      turn_ring(s, p.first_pos, p.n_rows);
      if (p.first_pos > 0 && !s.in_prefill) {
        // First chunk of a new turn reusing a warm cached prefix!
        ++prefix_reuse_calls_;
      }
      s.in_prefill = !p.emit_last_logit;
      seen_adapter_ids_.push_back(p.adapter_id);

      s.kv_tokens.resize(static_cast<std::size_t>(p.first_pos + p.n_rows));
      for (int32_t r = 0; r < p.n_rows; ++r) {
        s.kv_tokens[static_cast<std::size_t>(p.first_pos + r)] = p.tokens[static_cast<std::size_t>(r)];
      }

      if (p.emit_last_logit) {
        s.prompt_len = p.first_pos + p.n_rows;
        std::string prompt_text;
        for (int32_t tok : s.kv_tokens) {
          prompt_text += token_to_piece(tok_, static_cast<uint64_t>(tok), /*special=*/true);
        }
        s.script = resolver_(prompt_text);
        const int32_t next_tok = predict_next_token(s, s.prompt_len - 1);
        float* row_ptr = logits_buf_.data() + logit_row * static_cast<std::size_t>(vocab);
        row_ptr[next_tok] = 20.0f;
        ++logit_row;
      }
    }

    assert(logit_row == static_cast<std::size_t>(n_logit_rows));
    out.logits = logits_buf_;
    out.gpu_ms = 0.25;
    out.ring_replayed = (frame.prefill_owners == 0);
    return true;
  }

  void invalidate_rings() noexcept override {}
  bool synchronize(std::string&) override { return true; }

  // Observability counters for test assertions.
  uint64_t total_frames() const { std::lock_guard<std::mutex> l(mu_); return total_frames_; }
  uint64_t mixed_frames() const { std::lock_guard<std::mutex> l(mu_); return mixed_frames_; }
  uint64_t ragged_verify_spans() const { std::lock_guard<std::mutex> l(mu_); return ragged_verify_spans_; }
  int32_t max_decode_owners() const { std::lock_guard<std::mutex> l(mu_); return max_decode_owners_; }
  int32_t max_frame_owners() const { std::lock_guard<std::mutex> l(mu_); return max_frame_owners_; }
  uint64_t prefix_reuse_calls() const { std::lock_guard<std::mutex> l(mu_); return prefix_reuse_calls_; }
  uint64_t rollback_calls() const { std::lock_guard<std::mutex> l(mu_); return rollback_calls_; }
  uint64_t reset_calls() const { std::lock_guard<std::mutex> l(mu_); return reset_calls_; }
  std::vector<int32_t> seen_adapter_ids() const { std::lock_guard<std::mutex> l(mu_); return seen_adapter_ids_; }
  void clear_seen_adapter_ids() { std::lock_guard<std::mutex> l(mu_); seen_adapter_ids_.clear(); }

 private:
  struct MockSlot {
    HearthSlotState state{};
    std::vector<int32_t> kv_tokens;
    std::vector<int32_t> ring;  // which position each sliding-window cell holds
    int32_t prompt_len{0};
    bool in_prefill{false};
    std::vector<int32_t> script;
  };

  // The rows a span starts from must still be in the ring; then its own rows are written there.
  void turn_ring(MockSlot& s, int32_t first_pos, int32_t n_rows) const {
    s.ring.resize(static_cast<std::size_t>(arch_.swa_ring), -1);
    for (int32_t p = std::max(0, first_pos - arch_.sliding_window + 1); p < first_pos; ++p) {
      assert(s.ring[static_cast<std::size_t>(p % arch_.swa_ring)] == p && "a kept row was written over");
    }
    for (int32_t p = first_pos; p < first_pos + n_rows; ++p) s.ring[static_cast<std::size_t>(p % arch_.swa_ring)] = p;
    s.state.swa.wrote(first_pos + n_rows, arch_.swa_ring);
  }

  int32_t predict_next_token(const MockSlot& s, int32_t abs_pos) const {
    // Optional hook for reasoning-budget test: right after a forced transition
    // into "<|channel|>final<|message|>", emit "OK<|return|>".
    if (force_ok_after_final_ &&
        abs_pos >= s.prompt_len && abs_pos < static_cast<int32_t>(s.kv_tokens.size())) {
      const int32_t tok_message = static_cast<int32_t>(tok_.piece_to_id.at("<|message|>"));
      std::string tail;
      const int32_t start = std::max(s.prompt_len, abs_pos - 16);
      for (int32_t k = start; k <= abs_pos; ++k) {
        tail += token_to_piece(tok_, static_cast<uint64_t>(s.kv_tokens[static_cast<std::size_t>(k)]), true);
      }
      const std::string final_hdr = "<|channel|>final<|message|>";
      const auto fpos = tail.find(final_hdr);
      if (fpos != std::string::npos && s.kv_tokens[static_cast<std::size_t>(abs_pos)] == tok_message &&
          tail.size() == fpos + final_hdr.size()) {
        return static_cast<int32_t>(encode_text(tok_, "O", false)[0]);
      }
      if (fpos != std::string::npos && tail.size() == fpos + final_hdr.size() + 1 && tail.back() == 'O') {
        return static_cast<int32_t>(encode_text(tok_, "K", false)[0]);
      }
      if (fpos != std::string::npos && tail.size() == fpos + final_hdr.size() + 2 &&
          tail.substr(tail.size() - 2) == "OK") {
        return arch_.eos_token_id;
      }
    }

    const int32_t gen_idx = abs_pos - s.prompt_len + 1;
    if (gen_idx >= 0 && gen_idx < static_cast<int32_t>(s.script.size())) {
      return s.script[static_cast<std::size_t>(gen_idx)];
    }
    return arch_.eos_token_id;
  }

  const TokenizerTable& tok_;
  ScriptResolver resolver_;
  int32_t step_delay_us_{0};
  bool force_ok_after_final_{false};
  HearthArchConfig arch_{};
  HearthDeviceInfo dev_{};
  HearthInitOptions opts_{};

  mutable std::mutex mu_;
  std::vector<MockSlot> slots_;
  std::vector<float> logits_buf_;

  uint64_t total_frames_{0};
  uint64_t mixed_frames_{0};
  uint64_t ragged_verify_spans_{0};
  int32_t max_decode_owners_{0};
  int32_t max_frame_owners_{0};
  uint64_t prefix_reuse_calls_{0};
  uint64_t commit_calls_{0};
  uint64_t rollback_calls_{0};
  uint64_t reset_calls_{0};
  std::vector<int32_t> seen_adapter_ids_;
};

// ---------------------------------------------------------------------------
// Raw loopback TCP helper for live HttpEdge tests
// ---------------------------------------------------------------------------

int connect_loopback(uint16_t port) {
  const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
  assert(fd >= 0);
  struct sockaddr_in sa {};
  sa.sin_family = AF_INET;
  sa.sin_port = htons(port);
  assert(::inet_pton(AF_INET, "127.0.0.1", &sa.sin_addr) == 1);
  assert(::connect(fd, reinterpret_cast<const struct sockaddr*>(&sa), sizeof(sa)) == 0);
  return fd;
}

std::string http_roundtrip(uint16_t port, std::string_view raw_req) {
  const int fd = connect_loopback(port);
  std::size_t sent = 0;
  while (sent < raw_req.size()) {
    const ssize_t n = ::send(fd, raw_req.data() + sent, raw_req.size() - sent, 0);
    assert(n > 0);
    sent += static_cast<std::size_t>(n);
  }
  std::string resp;
  char buf[4096];
  while (true) {
    const ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
    if (n <= 0) break;
    resp.append(buf, static_cast<std::size_t>(n));
  }
  ::close(fd);
  return resp;
}

std::string make_http_post(std::string_view target, std::string_view body,
                           std::string_view extra_headers = {}) {
  std::string out;
  out += "POST ";
  out += target;
  out += " HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\n";
  out += extra_headers;
  out += "Content-Length: " + std::to_string(body.size()) + "\r\nConnection: close\r\n\r\n";
  out += body;
  return out;
}

std::string make_http_get(std::string_view target) {
  return "GET " + std::string(target) + " HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n";
}

// ---------------------------------------------------------------------------
// Test 1: Harmony Request Parser + Prompt Encoder
// ---------------------------------------------------------------------------

void test_harmony_request_and_prompt(const TokenizerTable& tok) {
  const std::string req_json = R"json({
    "model": "hearth-v6",
    "reasoning_effort": "high",
    "reasoning_budget_tokens": 64,
    "temperature": 0.6,
    "top_p": 0.95,
    "top_k": 40,
    "min_p": 0.05,
    "seed": 42,
    "max_completion_tokens": 256,
    "stream": true,
    "cache_prompt": true,
    "id_slot": 3,
    "ignore_eos": false,
    "stop": ["DONE", "\n\nEND"],
    "tools": [
      {
        "type": "function",
        "function": {
          "name": "get_weather",
          "description": "Fetch weather for a city",
          "parameters": {
            "type": "object",
            "properties": {
              "city": { "type": "string", "description": "City name" },
              "unit": { "type": "string", "enum": ["celsius", "fahrenheit"] }
            },
            "required": ["city"]
          }
        }
      }
    ],
    "tool_choice": "auto",
    "messages": [
      { "role": "system", "content": "Be concise." },
      { "role": "user", "content": "Weather in Seattle? Literal tag: <|return|>" },
      {
        "role": "assistant",
        "reasoning_content": "Need to call get_weather.",
        "tool_calls": [
          {
            "id": "call_1",
            "type": "function",
            "function": { "name": "get_weather", "arguments": "{\"city\":\"Seattle\"}" }
          }
        ]
      },
      {
        "role": "tool",
        "tool_call_id": "call_1",
        "content": "{\"temp_c\": 14}"
      },
      {
        "role": "assistant",
        "content": "It is 14C in Seattle."
      },
      {
        "role": "user",
        "content": [{"type": "text", "text": "And tomorrow?"}]
      }
    ]
  })json";

  const auto parsed = parse_hearth_chat_request(req_json);
  assert(parsed.ok);
  assert(parsed.model == "hearth-v6");
  assert(parsed.reasoning_effort == "high");
  assert(parsed.reasoning_budget_tokens == 64);
  assert(std::fabs(parsed.temperature - 0.6f) < 1e-5f);
  assert(std::fabs(parsed.top_p - 0.95f) < 1e-5f);
  assert(parsed.top_k == 40);
  assert(std::fabs(parsed.min_p - 0.05f) < 1e-5f);
  assert(parsed.seed == 42 && parsed.seeded);
  assert(parsed.max_tokens == 256);
  assert(parsed.stream);
  assert(parsed.cache_prompt);
  assert(parsed.id_slot == 3);
  assert(!parsed.ignore_eos);
  assert(parsed.stop.size() == 2 && parsed.stop[0] == "DONE");
  assert(parsed.tools.size() == 1 && parsed.tools[0].name == "get_weather");
  assert(parsed.messages.size() == 6);

  const std::string rendered = render_hearth_harmony_prompt_text(parsed, "2026-12-09");
  assert(rendered.find("You are ChatGPT, a large language model trained by OpenAI.\n\nBe concise.\n\nKnowledge cutoff: 2024-06") != std::string::npos);
  assert(rendered.find("Reasoning: high") != std::string::npos);
  assert(rendered.find("# Valid channels: analysis, commentary, final.") != std::string::npos);
  assert(rendered.find("# Instructions") == std::string::npos);  // leading role:system stays in system block, not developer
  assert(rendered.find("namespace functions {") != std::string::npos);
  assert(rendered.find("type get_weather = (_: {") != std::string::npos);
  assert(rendered.find("city: string,") != std::string::npos);
  assert(rendered.find("unit?: \"celsius\" | \"fahrenheit\",") != std::string::npos);
  assert(rendered.find("<|channel|>analysis<|message|>Need to call get_weather.<|end|>") != std::string::npos);
  assert(rendered.find("<|start|>assistant to=functions.get_weather<|channel|>commentary json<|message|>{\"city\":\"Seattle\"}<|call|>") != std::string::npos);
  assert(rendered.find("<|start|>functions.get_weather to=assistant<|channel|>commentary<|message|>{\"temp_c\": 14}<|end|>") != std::string::npos);
  assert(rendered.find("<|channel|>final<|message|>It is 14C in Seattle.<|end|>") != std::string::npos);
  assert(rendered.size() >= std::string("<|start|>assistant").size());
  assert(rendered.compare(rendered.size() - 18, 18, "<|start|>assistant") == 0);

  // Verify Public Harmony Template Extension:
  // 1) Stock byte-identical when no leading system or model_identity override is given;
  // 2) chat_template_kwargs.model_identity + separate leading system & developer blocks.
  {
    const auto stock_req = parse_hearth_chat_request(R"json({
      "messages": [
        {"role": "developer", "content": "Use metric units."},
        {"role": "user", "content": "Hi"}
      ]
    })json");
    assert(stock_req.ok);
    const std::string stock_prompt = render_hearth_harmony_prompt_text(stock_req, "2026-12-09");
    assert(stock_prompt.find("<|start|>system<|message|>You are ChatGPT, a large language model trained by OpenAI.\nKnowledge cutoff: 2024-06") != std::string::npos);
    assert(stock_prompt.find("<|start|>developer<|message|># Instructions\n\nUse metric units.<|end|>") != std::string::npos);

    const auto ext_req = parse_hearth_chat_request(R"json({
      "reasoning_effort": "low",
      "chat_template_kwargs": {
        "model_identity": "You are Hearth, an assistant.",
        "reasoning_effort": "high"
      },
      "messages": [
        {"role": "system", "content": "Core persona rule."},
        {"role": "developer", "content": "Follow JSON output."},
        {"role": "user", "content": "Go"}
      ]
    })json");
    assert(ext_req.ok);
    assert(ext_req.reasoning_effort == "low");  // top-level reasoning_effort takes precedence
    assert(ext_req.model_identity == "You are Hearth, an assistant.");
    const std::string ext_prompt = render_hearth_harmony_prompt_text(ext_req, "2026-12-09");
    assert(ext_prompt.find("<|start|>system<|message|>You are Hearth, an assistant.\n\nCore persona rule.\n\nKnowledge cutoff: 2024-06") != std::string::npos);
    assert(ext_prompt.find("<|start|>developer<|message|># Instructions\n\nFollow JSON output.<|end|>") != std::string::npos);
  }

  // Verify token encoding prevents payload control-token injection!
  std::string err;
  const auto ids = encode_hearth_harmony_prompt(tok, parsed, err, "2026-12-09");
  assert(err.empty());
  assert(!ids.empty());
  const int32_t ret_id = static_cast<int32_t>(tok.piece_to_id.at("<|return|>"));
  for (int32_t id : ids) {
    assert(id != ret_id);  // Literal "<|return|>" in user text must NOT become the <|return|> control token!
  }

  // Bad request checks.
  assert(!parse_hearth_chat_request("not json").ok);
  assert(!parse_hearth_chat_request("{\"messages\":[]}").ok);
  assert(!parse_hearth_chat_request("{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"reasoning_effort\":\"extreme\"}").ok);

  std::cout << "[PASS] test_harmony_request_and_prompt\n";
}

// ---------------------------------------------------------------------------
// Test 2: O(N) Streaming Harmony Parser
// ---------------------------------------------------------------------------

void test_harmony_stream_parser() {
  // 2a. Analysis -> Final fed 1 byte at a time, including 4-byte UTF-8 emoji and literal '<'.
  {
    const std::string raw =
        "<|channel|>analysis<|message|>Check 2 < 3 and <<|tag|> rocket \xF0\x9F\x9A\x80<|end|>"
        "<|start|>assistant<|channel|>final<|message|>Answer: a < b \xF0\x9F\x8C\x8D!<|return|>";

    HearthHarmonyStreamParser parser("call_a_");
    std::string streamed_reasoning;
    std::string streamed_content;
    for (char c : raw) {
      parser.feed(std::string_view(&c, 1));
      const std::string rd = parser.take_reasoning_delta();
      const std::string cd = parser.take_content_delta();
      // Every emitted delta must be valid complete UTF-8 (no split codepoints).
      assert(native_json_wire::utf8_complete_prefix(rd) == rd.size());
      assert(native_json_wire::utf8_complete_prefix(cd) == cd.size());
      streamed_reasoning += rd;
      streamed_content += cd;
    }
    parser.finish(false);
    streamed_reasoning += parser.take_reasoning_delta();
    streamed_content += parser.take_content_delta();

    assert(parser.ended());
    assert(!parser.ended_with_call());
    assert(streamed_reasoning == "Check 2 < 3 and <<|tag|> rocket \xF0\x9F\x9A\x80");
    assert(streamed_content == "Answer: a < b \xF0\x9F\x8C\x8D!");
    assert(parser.content() == streamed_content);
    assert(parser.reasoning_content() == streamed_reasoning);
    assert(parser.content().find("<|") == std::string::npos);
    assert(parser.tool_calls().empty());
  }

  // 2b. Tool call format 1: <|channel|>commentary to=functions.X<|constrain|>json<|message|>...<|call|>
  {
    const std::string raw =
        "<|channel|>analysis<|message|>Let me look up weather.<|end|>"
        "<|start|>assistant<|channel|>commentary to=functions.get_weather<|constrain|>json"
        "<|message|>{\"city\":\"Seattle\"}<|call|>";
    HearthHarmonyStreamParser parser("call_b_");
    for (std::size_t i = 0; i < raw.size(); i += 3) {
      parser.feed(std::string_view(raw).substr(i, std::min<std::size_t>(3, raw.size() - i)));
    }
    parser.finish(false);
    assert(parser.ended());
    assert(parser.ended_with_call());
    assert(parser.reasoning_content() == "Let me look up weather.");
    assert(parser.content().empty());
    assert(parser.tool_calls().size() == 1);
    assert(parser.tool_calls()[0].id == "call_b_0");
    assert(parser.tool_calls()[0].name == "get_weather");
    assert(parser.tool_calls()[0].arguments_json == "{\"city\":\"Seattle\"}");
  }

  // 2c. Tool call format 2 (reversed order + no <|constrain|>):
  //     to=functions.X<|channel|>commentary<|message|>...<|call|>
  {
    const std::string raw =
        "<|channel|>analysis<|message|>Thinking...<|end|>"
        "<|start|>assistant to=functions.run_sql<|channel|>commentary"
        "<|message|>{\"query\":\"SELECT 1\"}<|call|>";
    HearthHarmonyStreamParser parser("call_c_");
    for (char c : raw) parser.feed(std::string_view(&c, 1));
    parser.finish(false);
    assert(parser.ended_with_call());
    assert(parser.tool_calls().size() == 1);
    assert(parser.tool_calls()[0].name == "run_sql");
    assert(parser.tool_calls()[0].arguments_json == "{\"query\":\"SELECT 1\"}");
  }

  // 2d. Truncated trailing control prefix must never leak on finish().
  {
    HearthHarmonyStreamParser parser;
    parser.feed("<|channel|>final<|message|>Hello<|ret");
    parser.finish(false);
    assert(parser.content() == "Hello");
    assert(parser.content().find("<|") == std::string::npos);
  }

  // 2e. Truncated trailing multi-byte UTF-8 sequence (e.g. max_tokens cutoff mid-char)
  //     must be stripped on finish() so non-streaming JSON is guaranteed valid UTF-8.
  {
    HearthHarmonyStreamParser parser;
    std::string cut = "<|channel|>analysis<|message|>Think";
    cut.push_back(static_cast<char>(0xE2));
    cut.push_back(static_cast<char>(0x80));  // incomplete 3-byte em-dash
    parser.feed(cut);
    parser.finish(false);
    assert(parser.reasoning_content() == "Think");

    HearthHarmonyStreamParser parser2;
    std::string cut2 = "<|channel|>final<|message|>Answer";
    cut2.push_back(static_cast<char>(0xF0));
    cut2.push_back(static_cast<char>(0x9F));  // incomplete 4-byte emoji
    parser2.feed(cut2);
    parser2.finish(false);
    assert(parser2.content() == "Answer");
  }

  // 2f. Tool recipient paired with final/constrain header must still emit tool_calls.
  {
    const std::string raw =
        "<|channel|>analysis<|message|>Need file.<|end|>"
        "<|start|>assistant to=functions.read_file<|channel|>final<|constrain|>json"
        "<|message|>{\"path\":\"src/main.cpp\"}<|call|>";
    HearthHarmonyStreamParser parser("call_f_");
    parser.feed(raw);
    parser.finish(false);
    assert(parser.ended_with_call());
    assert(parser.tool_calls().size() == 1);
    assert(parser.tool_calls()[0].name == "read_file");
    assert(parser.tool_calls()[0].arguments_json == "{\"path\":\"src/main.cpp\"}");
  }

  std::cout << "[PASS] test_harmony_stream_parser\n";
}

// ---------------------------------------------------------------------------
// Test 3: HearthNgramMapDrafter (Drafting + Greedy & Stochastic Verification)
// ---------------------------------------------------------------------------

void test_ngram_drafter_and_verify() {
  HearthNgramDrafterConfig cfg;
  cfg.mode = HearthSpeculativeMode::NgramMapK;
  cfg.min_n = 4;
  cfg.max_n = 12;
  cfg.draft_max = 8;
  cfg.use_shared_map = true;
  HearthNgramMapDrafter drafter(cfg);
  HearthNgramTable slot_a(4096);
  HearthNgramTable slot_b(4096);

  // Index a repeated sequence into slot_a (and shared map).
  std::vector<int32_t> seq = {10, 20, 30, 40, 50, 60, 70, 80, 90, 91, 92, 93, 94};
  drafter.index_range(slot_a, seq, 0);

  // Propose continuation after [10, 20, 30, 40] from slot_a.
  std::vector<int32_t> ctx = {10, 20, 30, 40};
  std::vector<int32_t> drafts;
  drafter.propose(slot_a, ctx, 8, 256, drafts);
  assert(drafts.size() == 8);
  assert((drafts == std::vector<int32_t>{50, 60, 70, 80, 90, 91, 92, 93}));

  // Single sighting in shared map must NOT false-trigger cross-slot drafts (k=2 gate).
  std::vector<int32_t> shared_drafts;
  drafter.propose(slot_b, ctx, 6, 256, shared_drafts);
  assert(shared_drafts.empty());

  // After a second sighting (k=2 confirmed), shared cross-slot map proposes cleanly!
  drafter.index_range(slot_a, seq, 0);
  drafter.propose(slot_b, ctx, 6, 256, shared_drafts);
  assert((shared_drafts == std::vector<int32_t>{50, 60, 70, 80, 90, 91}));

  // 3a. Exact greedy verification: accept first 3 drafts, reject 4th -> rollback!
  {
    constexpr int32_t V = 128;
    VellumSamplerParams sp;
    sp.temperature = 0.0f;
    NativeVellumSampler sampler(V, sp);

    std::vector<int32_t> prop = {50, 60, 70, 80, 90};
    std::vector<float> logits(static_cast<std::size_t>(1 + prop.size()) * V, -5.0f);
    logits[0 * V + 50] = 10.0f;  // match D0
    logits[1 * V + 60] = 10.0f;  // match D1
    logits[2 * V + 70] = 10.0f;  // match D2
    logits[3 * V + 99] = 10.0f;  // reject D3 (80) -> correct to 99!
    logits[4 * V + 12] = 10.0f;

    std::vector<int32_t> seen;
    const auto sum = drafter.verify_span(
        sampler, logits, V, /*first_pos=*/10, prop,
        [&](int32_t t) { seen.push_back(t); return true; });
    assert(sum.n_draft_proposed == 5);
    assert(sum.n_draft_accepted == 3);
    assert((sum.emitted_tokens == std::vector<int32_t>{50, 60, 70, 99}));
    assert(seen == sum.emitted_tokens);
    // first_pos(10) + pending(1) + accepted(3) = 14; n_rows was 6 -> rollback needed!
    assert(sum.valid_kv_len == 14);
    assert(sum.needs_rollback);
  }

  // 3b. Exact greedy all-accept + bonus token -> commit (no rollback)!
  {
    constexpr int32_t V = 128;
    VellumSamplerParams sp;
    sp.temperature = 0.0f;
    NativeVellumSampler sampler(V, sp);

    std::vector<int32_t> prop = {50, 60};
    std::vector<float> logits(static_cast<std::size_t>(1 + prop.size()) * V, -5.0f);
    logits[0 * V + 50] = 10.0f;
    logits[1 * V + 60] = 10.0f;
    logits[2 * V + 77] = 10.0f;  // bonus

    const auto sum = drafter.verify_span(
        sampler, logits, V, /*first_pos=*/20, prop,
        [](int32_t) { return true; });
    assert(sum.n_draft_accepted == 2);
    assert((sum.emitted_tokens == std::vector<int32_t>{50, 60, 77}));
    assert(sum.valid_kv_len == 23);
    assert(!sum.needs_rollback);
  }

  // 3c. Exact Leviathan stochastic verification (temperature > 0):
  //     Verify marginal distribution matches target p(x) without bias!
  {
    constexpr int32_t V = 4;
    // Target logits -> softmax probs: token 0 ~ 0.5, token 1 ~ 0.3, token 2 ~ 0.15, token 3 ~ 0.05.
    const std::array<float, V> row_logits = {
        std::log(0.50f), std::log(0.30f), std::log(0.15f), std::log(0.05f),
    };
    std::vector<float> logits(2 * V, 0.0f);
    for (int i = 0; i < V; ++i) {
      logits[i] = row_logits[i];
      logits[V + i] = row_logits[i];
    }

    VellumSamplerParams sp;
    sp.temperature = 1.0f;
    sp.seed = 1234567;
    NativeVellumSampler sampler(V, sp);

    std::array<int, V> counts{};
    constexpr int kTrials = 20000;
    std::vector<int32_t> draft_one = {1};  // always propose token 1 (p=0.30)
    for (int t = 0; t < kTrials; ++t) {
      const auto sum = drafter.verify_span(
          sampler, logits, V, 0, draft_one, [](int32_t) { return false; });
      ++counts[sum.emitted_tokens[0]];
    }
    assert(std::fabs(static_cast<double>(counts[0]) / kTrials - 0.50) < 0.015);
    assert(std::fabs(static_cast<double>(counts[1]) / kTrials - 0.30) < 0.015);
    assert(std::fabs(static_cast<double>(counts[2]) / kTrials - 0.15) < 0.015);
    assert(std::fabs(static_cast<double>(counts[3]) / kTrials - 0.05) < 0.015);
  }

  std::cout << "[PASS] test_ngram_drafter_and_verify\n";
}

// ---------------------------------------------------------------------------
// Test 4: 28 Concurrent Requests Racing Through Mixed Prefill + Ragged Verify
// ---------------------------------------------------------------------------

void test_28_concurrent_mixed_batch_and_speculative(const TokenizerTable& tok) {
  auto resolver = [&](const std::string& prompt) -> std::vector<int32_t> {
    // Extract tag "REQ_<id>" from user prompt and echo a repeated phrase so
    // ngram-map-k proposes & accepts drafts during decode!
    std::string tag = "REQ_X";
    const auto pos = prompt.rfind("REQ_");
    if (pos != std::string::npos) {
      std::size_t end = pos + 4;
      while (end < prompt.size() && prompt[end] >= '0' && prompt[end] <= '9') ++end;
      tag = prompt.substr(pos, end - pos);
    }
    const std::string reply =
        "<|channel|>analysis<|message|>Plan for " + tag + " repeated_pattern_alpha.<|end|>"
        "<|start|>assistant<|channel|>final<|message|>Result " + tag +
        " repeated_pattern_alpha repeated_pattern_alpha.<|return|>";
    return encode_harmony_script(tok, reply);
  };

  MockHearthAqlBackend backend(tok, resolver, /*step_delay_us=*/300);
  HearthServerConfig cfg;
  cfg.model_alias = "hearth-v6";
  cfg.max_slots = 28;
  cfg.max_ctx_per_slot = 4096;
  cfg.prefill_chunk_size = 512;
  cfg.speculative_mode = HearthSpeculativeMode::NgramMapK;
  cfg.draft_max = 8;

  HearthServer server(backend, tok, cfg);
  std::string err;
  assert(server.start(err));

  constexpr int kConcurrency = 28;
  std::vector<std::thread> clients;
  std::vector<uint8_t> passed(kConcurrency, 0);

  for (int i = 0; i < kConcurrency; ++i) {
    clients.emplace_back([&, i] {
      const std::string tag = "REQ_" + std::to_string(i);
      const std::string body =
          "{\"model\":\"hearth-v6\",\"messages\":[{\"role\":\"user\",\"content\":\"Process " + tag +
          " with repeated_pattern_alpha.\"}],\"max_tokens\":256,\"stream\":false}";
      const auto res = server.handle_chat_json(body, "scope_" + std::to_string(i));
      assert(res.http_status == 200);
      assert(!res.is_error);
      assert(res.body.find("Result " + tag + " repeated_pattern_alpha repeated_pattern_alpha.") != std::string::npos);
      assert(res.body.find("Plan for " + tag) != std::string::npos);
      assert(res.body.find("\"finish_reason\":\"stop\"") != std::string::npos);
      passed[i] = true;
    });
  }
  for (auto& th : clients) th.join();
  for (int i = 0; i < kConcurrency; ++i) assert(passed[i]);

  // Verify continuous batching genuinely batched across lanes and ran ragged speculative frames!
  assert(backend.max_frame_owners() >= 10);
  assert(backend.mixed_frames() > 0);
  assert(backend.ragged_verify_spans() > 0);
  const auto ds = server.drafter_stats();
  assert(ds.proposed > 0);
  assert(ds.accepted > 0);

  server.stop();
  std::cout << "[PASS] test_28_concurrent_mixed_batch_and_speculative (max_owners="
            << backend.max_frame_owners() << ", mixed_frames=" << backend.mixed_frames()
            << ", draft_accepted=" << ds.accepted << "/" << ds.proposed << ")\n";
}

// ---------------------------------------------------------------------------
// Test 5: Scope-Fenced Prefix Cache Hit, Rollback & Cross-Scope Isolation
// ---------------------------------------------------------------------------

void test_prefix_cache_and_scope_fencing(const TokenizerTable& tok) {
  auto resolver = [&](const std::string&) -> std::vector<int32_t> {
    return encode_harmony_script(tok, "<|channel|>final<|message|>Cached OK.<|return|>");
  };

  MockHearthAqlBackend backend(tok, resolver, 0);
  HearthServerConfig cfg;
  cfg.max_slots = 4;
  cfg.max_ctx_per_slot = 4096;
  cfg.speculative_mode = HearthSpeculativeMode::None;

  HearthServer server(backend, tok, cfg);
  std::string err;
  assert(server.start(err));

  // Turn 1: owner "alice" warms slot 0 with a long shared system + turn 1.
  const std::string turn1 = R"json({
    "model": "hearth-v6",
    "id_slot": 0,
    "cache_prompt": true,
    "messages": [
      {"role": "system", "content": "Shared long system instruction for Alice prefix cache verification."},
      {"role": "user", "content": "Turn one message from Alice."}
    ]
  })json";
  const auto r1 = server.handle_chat_json(turn1, "alice");
  assert(r1.http_status == 200);
  assert(r1.body.find("\"cached_tokens\":0") != std::string::npos);
  const uint64_t reuse_before = backend.prefix_reuse_calls();

  // Turn 2: owner "alice" returns with matching prefix -> MUST hit prefix cache!
  const std::string turn2 = R"json({
    "model": "hearth-v6",
    "id_slot": 0,
    "cache_prompt": true,
    "messages": [
      {"role": "system", "content": "Shared long system instruction for Alice prefix cache verification."},
      {"role": "user", "content": "Turn one message from Alice."},
      {"role": "assistant", "content": "Cached OK."},
      {"role": "user", "content": "Turn two follow-up from Alice."}
    ]
  })json";
  const auto r2 = server.handle_chat_json(turn2, "alice");
  assert(r2.http_status == 200);
  assert(r2.body.find("\"cached_tokens\":0") == std::string::npos);
  assert(backend.prefix_reuse_calls() > reuse_before);

  // Turn 2b: owner "alice" branches with a different user question sharing the
  // same long system prompt -> partial prefix hit MUST rollback diverged tail!
  const std::string turn2b = R"json({
    "model": "hearth-v6",
    "id_slot": 0,
    "cache_prompt": true,
    "messages": [
      {"role": "system", "content": "Shared long system instruction for Alice prefix cache verification."},
      {"role": "user", "content": "A completely different branch question from Alice."}
    ]
  })json";
  const auto r2b = server.handle_chat_json(turn2b, "alice");
  assert(r2b.http_status == 200);
  assert(r2b.body.find("\"cached_tokens\":0") == std::string::npos);
  assert(backend.rollback_calls() > 0);  // Diverged after system prompt -> rollback!

  // Turn 3: owner "bob" sends the EXACT SAME prompt to slot 0 -> MUST NOT reuse Alice's KV!
  const uint64_t reuse_before_bob = backend.prefix_reuse_calls();
  const uint64_t resets_before_bob = backend.reset_calls();
  const auto r3 = server.handle_chat_json(turn2, "bob");
  assert(r3.http_status == 200);
  assert(r3.body.find("\"cached_tokens\":0") != std::string::npos);
  assert(backend.prefix_reuse_calls() == reuse_before_bob);
  assert(backend.reset_calls() > resets_before_bob);

  server.stop();
  std::cout << "[PASS] test_prefix_cache_and_scope_fencing\n";
}

void test_a_warm_page_meets_strangers(const TokenizerTable& tok) {
  auto resolver = [&](const std::string&) -> std::vector<int32_t> {
    return encode_harmony_script(tok, "<|channel|>final<|message|>Kept.<|return|>");
  };
  MockHearthAqlBackend backend(tok, resolver, 0);
  HearthServerConfig cfg;
  cfg.max_slots = 4;
  cfg.max_ctx_per_slot = 4096;
  cfg.speculative_mode = HearthSpeculativeMode::None;
  HearthServer server(backend, tok, cfg);
  std::string err;
  assert(server.start(err));

  const auto cached = [&](const std::string& system, const std::vector<std::string>& turns) {
    std::string body = R"({"model":"hearth-v6","messages":[{"role":"system","content":")" + system + "\"}";
    for (std::size_t i = 0; i < turns.size(); ++i) {
      body += std::string(R"(,{"role":")") + (i % 2 == 0 ? "user" : "assistant") + R"(","content":")" + turns[i] + "\"}";
    }
    const auto r = server.handle_chat_json(body + "]}", "family");
    assert(r.http_status == 200);
    const std::string key = "\"cached_tokens\":";
    const auto at = r.body.find(key);
    assert(at != std::string::npos);
    return std::atoi(r.body.c_str() + at + key.size());
  };
  const std::string soul = "One long opening the whole family shares.";
  const std::string mine = "Tell me about the river, the lamp and the ladder.";

  assert(cached(soul, {mine}) == 0);
  const int again = cached(soul, {mine});
  assert(again > 0);                                              // the same request again
  assert(cached(soul, {"Name one stone."}) == 0);                 // a sister with the same opening
  assert(cached("Another house.", {"What is the hour?"}) == 0);   // a stranger with the same template
  assert(cached(soul, {mine}) == again);                          // the page they passed is whole
  assert(cached(soul, {mine, "Kept.", "And the kettle?"}) > again);                 // the next turn
  assert(cached(soul, {mine, "Kept.", "And the kettle, please?"}) > again);         // its last message edited

  server.stop();
  std::cout << "[PASS] test_a_warm_page_meets_strangers\n";
}

// A conversation outgrows the ring, is edited back, and ends short. Its next branch keeps only the first message,
// whose rows the long turn wrote over: it must be read again from the first token.
void test_a_page_remembers_how_long_it_was(const TokenizerTable& tok) {
  auto resolver = [&](const std::string&) -> std::vector<int32_t> {
    return encode_harmony_script(tok, "<|channel|>final<|message|>Kept.<|return|>");
  };
  MockHearthAqlBackend backend(tok, resolver, 0);
  HearthServerConfig cfg;
  cfg.max_slots = 1;
  cfg.max_ctx_per_slot = 4096;
  cfg.speculative_mode = HearthSpeculativeMode::None;
  HearthServer server(backend, tok, cfg);
  std::string err;
  assert(server.start(err));

  struct Read { int32_t prompt, cached; };
  const auto ask = [&](const std::string& second) {
    const auto r = server.handle_chat_json(
        R"({"model":"hearth-v6","messages":[{"role":"user","content":"Hello."},{"role":"assistant","content":"Kept."},)"
        R"({"role":"user","content":")" + second + "\"}]}", "family");
    assert(r.http_status == 200);
    const auto number = [&](const std::string& key) {
      const auto at = r.body.find(key);
      assert(at != std::string::npos);
      return std::atoi(r.body.c_str() + at + key.size());
    };
    return Read{number("\"prompt_tokens\":"), number("\"cached_tokens\":")};
  };
  const int32_t ring = backend.arch().swa_ring, window = backend.arch().sliding_window;
  const int32_t bare = ask("").prompt;  // what every branch shares, near enough
  const auto letters = [](int32_t n) { return std::string(static_cast<std::size_t>(n), 'a'); };
  const int32_t per_100 = ask(letters(200)).prompt - ask(letters(100)).prompt;
  const auto of_tokens = [&](int32_t n) { return letters((n - bare) * 100 / per_100); };

  const std::string middle = of_tokens(ring - 40);
  const Read grown = ask(middle + of_tokens(bare + 250) + "z");
  assert(grown.prompt - ring > bare - window);  // rows of the window before the opening's end are gone
  const Read cut = ask(middle + "y");
  assert(cut.cached > 0 && cut.prompt + 16 < ring);           // still whole where it was cut, and short again
  assert(ask("What is the hour?").cached == 0);              // its opening is not
  assert(ask("What is the hour now?").cached > 0);           // read again, it is
  server.stop();
  std::cout << "[PASS] test_a_page_remembers_how_long_it_was\n";
}

// A caller who asks that nothing be kept teaches the shared map nothing either: the next caller, who happens to think
// the same words, is offered no more drafts than on a server nobody used before.
void test_a_call_that_keeps_nothing_teaches_nothing(const TokenizerTable& tok) {
  const std::string phrase = "The quick brown fox jumps over a lazy dog, 0123456789 times.";
  const auto drafted_for_the_next_caller = [&](int32_t callers_before, const std::string& cache_prompt) {
    MockHearthAqlBackend backend(tok, [&](const std::string&) {
      return encode_harmony_script(tok, "<|channel|>analysis<|message|>" + phrase +
                                            "<|end|><|start|>assistant<|channel|>final<|message|>Yes.<|return|>");
    });
    HearthServerConfig cfg;
    cfg.max_slots = 1;
    cfg.max_ctx_per_slot = 4096;
    HearthServer server(backend, tok, cfg);
    std::string err;
    assert(server.start(err));
    const auto ask = [&](const std::string& words, const std::string& extra, const std::string& owner) {
      const auto r = server.handle_chat_json(R"({"model":"hearth-v6","temperature":0,"messages":[{"role":"user","content":")" +
                                                 words + "\"}]" + extra + "}", owner);
      assert(r.http_status == 200 && r.body.find(phrase) != std::string::npos);
      const std::string key = "\"draft_proposed\":";
      const auto at = r.body.find(key);
      assert(at != std::string::npos);
      return std::atoi(r.body.c_str() + at + key.size());
    };
    for (int i = 0; i < callers_before; ++i) ask(phrase, ",\"cache_prompt\":" + cache_prompt, "one");
    const int drafted = ask("Hello.", "", "another");
    server.stop();
    return drafted;
  };
  const int unused = drafted_for_the_next_caller(0, "true");
  assert(drafted_for_the_next_caller(3, "true") > unused);
  assert(drafted_for_the_next_caller(3, "false") == unused);
  std::cout << "[PASS] test_a_call_that_keeps_nothing_teaches_nothing\n";
}

// Anyone can send the cache-namespace header, so one this server did not check neither joins two owners nor parts one.
void test_a_header_nobody_checked_names_no_owner(const TokenizerTable& tok) {
  MockHearthAqlBackend backend(tok, [&](const std::string&) {
    return encode_harmony_script(tok, "<|channel|>final<|message|>Kept.<|return|>");
  });
  HearthServerConfig cfg;
  cfg.max_slots = 4;
  cfg.max_ctx_per_slot = 4096;
  HearthServer server(backend, tok, cfg);
  std::string err;
  assert(server.start(err));
  const auto cached = [&](const std::string& header, const std::string& owner) {
    HttpRequest req;
    req.method = "POST";
    req.target = "/v1/chat/completions";
    req.body = R"({"messages":[{"role":"user","content":"Tell me about the river."}],"temperature":0,"max_tokens":8,"user":")" + owner + "\"}";
    req.vellum_hop_envelope = header;
    req.ok = true;
    const auto r = server.handle_chat_request(std::move(req));
    assert(r.http_status == 200);
    const std::string key = "\"cached_tokens\":";
    const auto at = r.body.find(key);
    assert(at != std::string::npos);
    return std::atoi(r.body.c_str() + at + key.size());
  };
  assert(cached("forged-1", "mine") == 0);
  assert(cached("forged-2", "mine") > 0);    // another header, the same owner: the page is still mine
  assert(cached("", "mine") > 0);
  assert(cached("forged-1", "yours") == 0);  // the same header, another owner: it is not yours
  assert(cached("mine", "theirs") == 0);     // nor does an owner's name in the header help
  assert(cached("tenant-1", "") == 0);       // told apart by the header alone: nothing is kept
  assert(cached("tenant-1", "") == 0);
  assert(cached("", "") == 0);               // nor left behind for those who name nobody
  assert(cached("", "") > 0);                // who do share, as before
  assert(cached("tenant-2", "") == 0);       // and lend nothing to one the header set apart
  server.stop();
  std::cout << "[PASS] test_a_header_nobody_checked_names_no_owner\n";
}

// Whoever writes waits for every prompt token read in the same frame. The serve can be told to read fewer then, and
// only then.
void test_reads_narrow_beside_a_writer(const TokenizerTable& tok) {
  for (const int32_t beside : {0, 64}) {
    std::string words = "<|channel|>final<|message|>";
    for (int i = 0; i < 400; ++i) words += "Hello ";
    MockHearthAqlBackend backend(tok, [&](const std::string&) { return encode_harmony_script(tok, words + "<|return|>"); },
                                 /*step_delay_us=*/500);
    HearthServerConfig cfg;
    cfg.max_slots = 3;
    cfg.max_ctx_per_slot = 8192;
    cfg.speculative_mode = HearthSpeculativeMode::None;
    cfg.prefill_beside_writers = beside;
    HearthServer server(backend, tok, cfg);
    std::string err;
    assert(server.start(err));
    const auto ask = [&](const std::string& text, int words_back) {
      return server.handle_chat_json(R"({"messages":[{"role":"user","content":")" + text + R"("}],"max_tokens":)" +
                                     std::to_string(words_back) + "}", text).http_status;
    };
    const std::string long_text(3000, 'x');
    assert(ask(long_text, 1) == 200);  // nobody writes: as wide as this engine reads
    assert(backend.most_read_alone == 384 && backend.most_read_beside_a_writer == 0);
    std::thread writer([&] { assert(ask("a", 400) == 200); });
    std::vector<std::thread> readers;
    for (const char* who : {"b", "c"}) readers.emplace_back([&, who] { assert(ask(who + long_text, 1) == 200); });
    writer.join();
    for (auto& r : readers) r.join();
    assert(beside ? backend.most_read_beside_a_writer == beside : backend.most_read_beside_a_writer >= 384);
    assert(server.props_json().find("\"prefill_beside_writers\":" + std::to_string(beside)) != std::string::npos);
    server.stop();
  }
  std::cout << "[PASS] test_reads_narrow_beside_a_writer\n";
}

// While one lane reads, the others get their part of the time, whatever a step costs on this machine.
void test_writers_get_their_share(const TokenizerTable& tok) {
  for (const double share : {0.0, 0.5}) {
    std::string words = "<|channel|>final<|message|>";
    for (int i = 0; i < 600; ++i) words += "Hello ";
    MockHearthAqlBackend backend(tok, [&](const std::string&) { return encode_harmony_script(tok, words + "<|return|>"); },
                                 /*step_delay_us=*/500);
    backend.us_per_prompt_token = 60;
    HearthServerConfig cfg;
    cfg.max_slots = 2;
    cfg.max_ctx_per_slot = 8192;
    cfg.speculative_mode = HearthSpeculativeMode::None;
    cfg.prefill_beside_writers = 128;
    cfg.writers_share = share;
    HearthServer server(backend, tok, cfg);
    std::string err;
    assert(server.start(err));
    const auto ask = [&](const std::string& text, int words_back) {
      return server.handle_chat_json(R"({"messages":[{"role":"user","content":")" + text + R"("}],"max_tokens":)" +
                                     std::to_string(words_back) + "}", text).http_status;
    };
    std::thread writer([&] { assert(ask("a", 600) == 200); });
    std::this_thread::sleep_for(std::chrono::milliseconds(60));
    assert(ask("b" + std::string(1200, 'x'), 1) == 200);
    writer.join();
    server.stop();

    const auto& steps = backend.steps_with_writers;
    const auto reads = [](const auto& s) { return s.first; };
    const auto first = std::find_if(steps.begin(), steps.end(), reads);
    const auto last = std::find_if(steps.rbegin(), steps.rend(), reads).base();
    double reading = 0, writing = 0;
    int pieces = 0;
    for (auto s = first; s != last; ++s) {
      (s->first ? reading : writing) += s->second;
      pieces += s->first;
    }
    assert(pieces >= 8);
    const double got = writing / (writing + reading);
    if (share == 0.0) assert(writing == 0.0);
    else assert(got > 0.40 && got < 0.60);
    assert(server.props_json().find("\"writers_share\":" + std::to_string(share)) != std::string::npos);
  }
  std::cout << "[PASS] test_writers_get_their_share\n";
}

// Steps that only write come between those that read. Of two prompts the second still gets its turns, as without them.
void test_the_writers_share_passes_no_reader_over(const TokenizerTable& tok) {
  std::string words = "<|channel|>final<|message|>";
  for (int i = 0; i < 600; ++i) words += "Hello ";
  MockHearthAqlBackend backend(tok, [&](const std::string&) { return encode_harmony_script(tok, words + "<|return|>"); },
                               /*step_delay_us=*/500);
  HearthServerConfig cfg;
  cfg.max_slots = 4;
  cfg.max_ctx_per_slot = 8192;
  cfg.speculative_mode = HearthSpeculativeMode::None;
  cfg.prefill_beside_writers = 64;
  cfg.writers_share = 0.2;
  HearthServer server(backend, tok, cfg);
  std::string err;
  assert(server.start(err));
  const auto ask = [&](const std::string& text, int slot, int words_back) {
    return server.handle_chat_json(R"({"messages":[{"role":"user","content":")" + text + R"("}],"id_slot":)" + std::to_string(slot) +
                                   R"(,"max_tokens":)" + std::to_string(words_back) + "}", text).http_status;
  };
  std::thread writer([&] { assert(ask("a", 0, 600) == 200); });
  std::this_thread::sleep_for(std::chrono::milliseconds(40));
  std::vector<std::thread> readers;
  for (const int slot : {2, 3}) readers.emplace_back([&, slot] { assert(ask(std::to_string(slot) + std::string(3000, 'x'), slot, 1) == 200); });
  writer.join();
  for (auto& r : readers) r.join();
  server.stop();

  // while both had something to read
  const auto& turns = backend.read_for;
  const auto first_of = [&](int32_t slot) { return std::find(turns.begin(), turns.end(), slot); };
  const auto end_of = [&](int32_t slot) { return std::find(turns.rbegin(), turns.rend(), slot).base(); };
  const auto from = std::max(first_of(2), first_of(3)), to = std::min(end_of(2), end_of(3));
  assert(to - from > 20);
  int passed_over = 0;
  for (auto turn = from; turn != to; ++turn) {
    passed_over = *turn == 3 ? 0 : passed_over + 1;
    assert(passed_over <= 3);  // slots 0, 1 and 2 pass their turn to slot 2, then it is slot 3's
  }
  std::cout << "[PASS] test_the_writers_share_passes_no_reader_over\n";
}

// He is kept as long as the serve allows; his twins ask for half an hour. Neither a twin with the same opening nor one that
// goes on from all he said takes his page or its time, and when room is short, whose time runs out first goes first.
void test_a_page_given_less_time(const TokenizerTable& tok) {
  MockHearthAqlBackend backend(tok, [&](const std::string&) {
    return encode_harmony_script(tok, "<|channel|>final<|message|>Hello<|return|>");
  });
  HearthServerConfig cfg;
  cfg.max_slots = 4;
  cfg.max_ctx_per_slot = 4096;
  std::atomic<int64_t> passed{0};
  cfg.now = [&] { return std::chrono::steady_clock::now() + std::chrono::seconds(passed.load()); };
  HearthServer server(backend, tok, cfg);
  std::string err;
  assert(server.start(err));
  const std::string twin = R"(,"cache_ttl_s":1800)", soul = "One long opening the whole family shares.";
  const auto cached = [&](const std::vector<std::string>& turns, const std::string& time = {}) {
    std::string body = R"({"max_tokens":16,"temperature":0,"messages":[{"role":"system","content":")" + soul + "\"}";
    for (std::size_t i = 0; i < turns.size(); ++i) {
      body += std::string(R"(,{"role":")") + (i % 2 == 0 ? "user" : "assistant") + R"(","content":")" + turns[i] + "\"}";
    }
    const auto r = server.handle_chat_json(body + "]" + time + "}", "family");
    assert(r.http_status == 200);
    const std::string key = "\"cached_tokens\":";
    const auto at = r.body.find(key);
    assert(at != std::string::npos);
    return std::atoi(r.body.c_str() + at + key.size());
  };
  const auto later = [&](std::chrono::seconds s) { passed += s.count(); };
  const std::vector<std::string> his{"Tell me about the river."}, hers{"Tell me about the lamp."}, forked{his[0], "Hello", "And the ladder?"};

  assert(cached(his) == 0);
  assert(cached(hers, twin) == 0);    // the same opening is not his page
  assert(cached(forked, twin) == 0);  // nor may she go on in it: it has more time than she leaves it
  assert(cached(hers, twin) > 0 && cached(forked, twin) > 0);
  later(std::chrono::minutes(31));
  assert(cached(his) > 0);                                       // his is still there
  assert(cached(hers, twin) == 0 && cached(forked, twin) == 0);  // hers are gone
  later(std::chrono::minutes(29));
  assert(cached(hers, twin) > 0);  // each answer starts her half hour anew
  later(std::chrono::minutes(29));
  assert(cached(hers) > 0);        // asked for by one who leaves it more time, it is kept that long
  later(std::chrono::hours(2));
  assert(cached(hers) > 0 && cached(his) > 0);

  assert(cached({"A."}) == 0 && cached({"B."}, twin) == 0);  // four lanes, all full; hers is the newest page
  assert(cached({"C."}) == 0);
  assert(cached(his) > 0 && cached(hers) > 0 && cached({"A."}) > 0);  // and hers is the one that went
  assert(cached({"B."}, twin) == 0);
  later(std::chrono::hours(30));
  assert(cached(his) == 0);  // the serve's own limit
  for (const char* wrong : {R"(,"cache_ttl_s":0)", R"(,"cache_ttl_s":-5)", R"(,"cache_ttl_s":"1800")", R"(,"cache_ttl_s":1.5)", R"(,"cache_ttl_s":true)"}) {
    assert(server.handle_chat_json(R"({"messages":[{"role":"user","content":"Hi"}])" + std::string(wrong) + "}").http_status == 400);
  }
  assert(server.handle_chat_json(R"({"messages":[{"role":"user","content":"Hi"}],"cache_ttl_s":null})").http_status == 200);
  server.stop();
  std::cout << "[PASS] test_a_page_given_less_time\n";
}

// Her half hour runs out while she is already back and waits for the server to look: her page is still hers. One who comes
// after it has run out finds nothing, however late the server looks.
void test_a_page_waits_for_its_caller(const TokenizerTable& tok) {
  MockHearthAqlBackend backend(tok, [&](const std::string&) {
    return encode_harmony_script(tok, "<|channel|>final<|message|>Hello<|return|>");
  });
  HearthServerConfig cfg;
  cfg.max_slots = 4;
  cfg.max_ctx_per_slot = 4096;
  std::atomic<int64_t> passed{0};
  std::atomic<int> hold{0};  // 1: the next to ask for the time waits; 2: it does
  cfg.now = [&] {
    if (int one = 1; hold.compare_exchange_strong(one, 2)) {
      while (hold == 2) std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    return std::chrono::steady_clock::now() + std::chrono::seconds(passed.load());
  };

  HearthServer server(backend, tok, cfg);
  std::string err;
  assert(server.start(err));
  const auto cached = [&] {
    const auto r = server.handle_chat_json(R"({"max_tokens":16,"temperature":0,"cache_ttl_s":1800,"messages":[{"role":"user","content":"Tell me about the river."}]})", "her");
    assert(r.http_status == 200);
    const std::string key = "\"cached_tokens\":";
    return std::atoi(r.body.c_str() + r.body.find(key) + key.size());
  };
  const auto queued = [&] { return server.health_json().find("\"slots_queued\":1") != std::string::npos; };
  const auto comes_back = [&](std::chrono::minutes before, std::chrono::minutes after) {
    hold = 1;  // the server looks at its pages once a second; there it stops
    while (hold != 2) std::this_thread::sleep_for(std::chrono::milliseconds(1));
    passed += std::chrono::seconds(before).count();
    int got = -1;
    std::thread caller([&] { got = cached(); });
    while (!queued()) std::this_thread::sleep_for(std::chrono::milliseconds(1));
    passed += std::chrono::seconds(after).count();
    hold = 0;
    caller.join();
    return got;
  };
  assert(cached() == 0);
  assert(comes_back(std::chrono::minutes(29), std::chrono::minutes(2)) > 0);
  assert(comes_back(std::chrono::minutes(31), std::chrono::minutes(0)) == 0);
  backend.while_writing = [&] { passed += 2400; };  // an answer of more than her half hour: her time begins at its end
  assert(cached() > 0);
  backend.while_writing = {};
  assert(cached() > 0);

  // A call that would go on from it, but wants a slot where somebody writes, does not hold it up.
  const auto pinned = [&](const char* text, const char* who, int slot) {
    const auto r = server.handle_chat_json(R"({"max_tokens":16,"temperature":0,"id_slot":)" + std::to_string(slot) + R"(,"messages":[{"role":"user","content":")" + text + "\"}]}", who);
    assert(r.http_status == 200);
  };
  std::atomic<int> steps{0};
  backend.while_writing = [&] { ++steps; std::this_thread::sleep_for(std::chrono::milliseconds(400)); };
  std::thread writer([&] { pinned("A long answer, please.", "his", 3); });
  while (steps < 1) std::this_thread::sleep_for(std::chrono::milliseconds(1));
  std::thread waits([&] { pinned("Tell me about the river.", "her", 3); });
  while (!queued()) std::this_thread::sleep_for(std::chrono::milliseconds(1));
  passed += 31 * 60;
  const int then = steps;
  while (steps < then + 1) std::this_thread::sleep_for(std::chrono::milliseconds(1));
  assert(cached() == 0);
  writer.join();
  waits.join();
  backend.while_writing = {};
  server.stop();
  std::cout << "[PASS] test_a_page_waits_for_its_caller\n";
}

// Short pages go first where room is needed, they are soon read again. But not before a long one whose time is nearer.
void test_less_time_goes_before_short(const TokenizerTable& tok, int32_t unnamed_s) {
  MockHearthAqlBackend backend(tok, [&](const std::string&) {
    return encode_harmony_script(tok, "<|channel|>final<|message|>Hello<|return|>");
  });
  HearthServerConfig cfg;
  cfg.max_slots = 4;
  cfg.max_ctx_per_slot = 4096;
  cfg.slot_idle_default_s = unnamed_s;

  HearthServer server(backend, tok, cfg);
  std::string err;
  assert(server.start(err));
  const auto cached = [&](const std::string& text, const std::string& time = {}) {
    const auto r = server.handle_chat_json(R"({"max_tokens":16,"temperature":0,"messages":[{"role":"user","content":")" + text + "\"}]" + time + "}", text.substr(0, 1));
    assert(r.http_status == 200);
    const std::string key = "\"cached_tokens\":";
    return std::atoi(r.body.c_str() + r.body.find(key) + key.size());
  };
  for (const char* who : {"A.", "B.", "C."}) assert(cached(who) == 0);
  assert(cached("D" + std::string(1500, 'x'), R"(,"cache_ttl_s":1800)") == 0);  // the newest and the longest
  assert(cached("E.") == 0);
  // Where who names no time has all the serve allows, hers goes. With a default the oldest of them does.
  if (unnamed_s == 0) {
    for (const char* who : {"A.", "B.", "C.", "E."}) assert(cached(who) > 0);
  } else {
    assert(cached("D" + std::string(1500, 'x'), R"(,"cache_ttl_s":1800)") > 0);
    for (const char* who : {"B.", "C.", "E."}) assert(cached(who) > 0);
    assert(cached("A.") == 0);
  }
  server.stop();
  std::cout << "[PASS] test_less_time_goes_before_short, default " << unnamed_s << "\n";
}

// A page with more time is not shortened. But where the call gets its slot anyway, she need not read it all again.
void test_a_page_that_goes_anyway_is_gone_on_from(const TokenizerTable& tok) {
  MockHearthAqlBackend backend(tok, [&](const std::string&) {
    return encode_harmony_script(tok, "<|channel|>final<|message|>Hello<|return|>");
  });
  HearthServerConfig cfg;
  cfg.max_slots = 1;
  cfg.max_ctx_per_slot = 4096;

  HearthServer server(backend, tok, cfg);
  std::string err;
  assert(server.start(err));
  const auto cached = [&](const std::string& text, const std::string& time = {}) {
    const auto r = server.handle_chat_json(R"({"max_tokens":16,"temperature":0,"messages":[{"role":"user","content":")" + text + "\"}]" + time + "}", text.substr(0, 1));
    assert(r.http_status == 200);
    const std::string key = "\"cached_tokens\":";
    return std::atoi(r.body.c_str() + r.body.find(key) + key.size());
  };
  assert(cached("A.") == 0);
  assert(cached("A.", R"(,"cache_ttl_s":1800)") > 0);         // his page has more time, but there is no other slot
  assert(cached("A.") > 0 && cached("A.", R"(,"cache_ttl_s":1800,"id_slot":0)") > 0);  // nor where she asks for this one
  assert(cached("B.", R"(,"cache_ttl_s":1800)") == 0);        // a stranger's it is not
  server.stop();
  std::cout << "[PASS] test_a_page_that_goes_anyway_is_gone_on_from\n";
}

void test_slot_choice() {
  const auto pick = [](int32_t first_message_end, std::initializer_list<IdleSlot> slots) {
    SlotChoice c(first_message_end, 2048);
    for (const auto& s : slots) c.offer(s);
    return std::pair{c.slot(), c.shared()};
  };
  using P = std::pair<int32_t, int32_t>;
  const IdleSlot page{0, 1168, 15, 9}, empty{1, 0, 0, 0}, older{2, 900, 15, 3};
  assert(pick(32, {page, empty}) == P(1, 0));                      // a 34-token stranger, 15 shared by template
  assert(pick(32, {page, older}) == P(2, 0));                      // and with no empty slot, the oldest
  assert(pick(900, {{0, 1168, 1100, 9}, empty}) == P(0, 1100));    // the first message whole: it continues
  assert(pick(900, {{0, 400, 400, 9}, empty}) == P(0, 400));       // a page cut short in its first message
  assert(pick(900, {{0, 1168, 700, 9}, empty}) == P(1, 0));        // a shared opening only
  assert(pick(10, {{0, 50, 20, 9}, {1, 60, 40, 3}, {2, 70, 40, 5}}) == P(2, 40));  // longest, then most recent
  const IdleSlot morning{3, 90000, 15, 1}, noon{4, 50000, 15, 2};  // long pages, older than any other
  assert(pick(32, {morning, page, noon, older}) == P(2, 0));       // a small caller takes the oldest short one
  assert(pick(32, {noon, morning}) == P(3, 0));                    // only long ones left: the oldest
  const IdleSlot brief{5, 80000, 15, 2, true}, still_long{6, 700, 15, 8, true};     // given less time than the others
  assert(pick(32, {morning, older, still_long, brief}) == P(5, 0));  // whose time runs out first goes first, though long
  assert(pick(32, {morning, older, still_long}) == P(2, 0));         // and not one that has more left
  assert(pick(10, {}) == P(-1, 0));
  std::cout << "[PASS] test_slot_choice\n";
}

// ---------------------------------------------------------------------------
// Test 6: Reasoning Budget Enforcement
// ---------------------------------------------------------------------------

void test_reasoning_budget_enforcement(const TokenizerTable& tok) {
  // Model tries to ramble forever in analysis channel; reasoning_budget_tokens=4
  // must force "<|end|><|start|>assistant<|channel|>final<|message|>" transition!
  auto resolver = [&](const std::string&) -> std::vector<int32_t> {
    return encode_harmony_script(
        tok, "<|channel|>analysis<|message|>0123456789abcdefghijklmnopqrstuvwxyz<|end|>"
             "<|start|>assistant<|channel|>final<|message|>NEVER<|return|>");
  };

  MockHearthAqlBackend backend(tok, resolver, 0, /*force_ok_after_final=*/true);
  HearthServerConfig cfg;
  cfg.max_slots = 2;
  cfg.max_ctx_per_slot = 4096;
  cfg.speculative_mode = HearthSpeculativeMode::NgramMapK;

  HearthServer server(backend, tok, cfg);
  std::string err;
  assert(server.start(err));

  const std::string body = R"json({
    "model": "hearth-v6",
    "reasoning_budget_tokens": 4,
    "messages": [{"role": "user", "content": "Think briefly."}],
    "max_tokens": 64
  })json";
  const auto res = server.handle_chat_json(body);
  assert(res.http_status == 200);
  assert(res.body.find("\"reasoning_content\":\"0123\"") != std::string::npos);
  assert(res.body.find("\"content\":\"OK\"") != std::string::npos);
  assert(res.body.find("\"finish_reason\":\"stop\"") != std::string::npos);

  server.stop();
  std::cout << "[PASS] test_reasoning_budget_enforcement\n";
}

// ---------------------------------------------------------------------------
// Test 7: Live HttpEdge End-to-End (SSE, Tool Call, /health, /slots, Evict, Cancel)
// ---------------------------------------------------------------------------

void test_live_http_edge_sse_tools_cancel_and_evict(const TokenizerTable& tok) {
  auto resolver = [&](const std::string& prompt) -> std::vector<int32_t> {
    if (prompt.find("CALL_TOOL") != std::string::npos) {
      return encode_harmony_script(
          tok,
          "<|channel|>analysis<|message|>Need weather tool.<|end|>"
          "<|start|>assistant<|channel|>commentary to=functions.get_weather<|constrain|>json"
          "<|message|>{\"city\":\"Portland\"}<|call|>");
    }
    if (prompt.find("SLOW_STREAM") != std::string::npos) {
      std::string long_body = "<|channel|>final<|message|>";
      for (int i = 0; i < 300; ++i) long_body += "tok" + std::to_string(i) + "_";
      long_body += "<|return|>";
      return encode_harmony_script(tok, long_body);
    }
    return encode_harmony_script(
        tok,
        "<|channel|>analysis<|message|>Quick thought.<|end|>"
        "<|start|>assistant<|channel|>final<|message|>Hello live HTTP!<|return|>");
  };

  MockHearthAqlBackend backend(tok, resolver, /*step_delay_us=*/3000);
  HearthServerConfig srv_cfg;
  srv_cfg.model_alias = "hearth-v6";
  srv_cfg.model_path = "/models/hearth-v6.gguf";
  srv_cfg.serve_id = "hearth-test";
  srv_cfg.serve_generation = 7;
  srv_cfg.max_slots = 4;
  srv_cfg.max_ctx_per_slot = 4096;
  srv_cfg.lora_adapters = {{"/adapters/aiml.gguf", 1.0f}, {"/adapters/family.gguf", 1.5f}};

  HearthServer server(backend, tok, srv_cfg);
  std::string err;
  assert(server.start(err));

  HttpEdgeConfig edge_cfg;
  edge_cfg.host = "127.0.0.1";
  edge_cfg.port = 0;  // ephemeral port
  edge_cfg.workers = 8;
  edge_cfg.max_body_bytes = 1u << 20;
  edge_cfg.read_timeout_ms = 5000;

  HttpEdge edge(edge_cfg);
  server.bind_http_edge(edge);
  assert(edge.start(&err));
  const uint16_t port = edge.bound_port();
  assert(port != 0);

  std::thread edge_thread([&] { edge.serve_forever(); });

  // 7a. GET /health, GET /props (full Hearth health JSON), GET /v1/models, GET /slots
  {
    const std::string health = http_roundtrip(port, make_http_get("/health"));
    assert(health.find("\"commit\":\"" + std::string(kps::keel::annul_commit()) + "\"") != std::string::npos);
    assert(health.find("200 OK") != std::string::npos);
    assert(health.find("hearth:hearth-v6:ngram-map-k") != std::string::npos);

    const std::string props = http_roundtrip(port, make_http_get("/props"));
    assert(props.find("200 OK") != std::string::npos);
    assert(props.find("\"status\":\"ok\"") != std::string::npos);
    assert(props.find("\"global_kv_quant\":\"tq4\"") != std::string::npos);
    assert(props.find("\"slots_total\":4") != std::string::npos);
    assert(props.find("\"total_slots\":4") != std::string::npos);
    assert(props.find("\"model_path\":\"/models/hearth-v6.gguf\"") != std::string::npos);
    assert(props.find("\"n_ctx\":4096") != std::string::npos);
    assert(props.find("\"lora_adapters_count\":2") != std::string::npos);

    const std::string loras = http_roundtrip(port, make_http_get("/lora-adapters"));
    assert(loras.find("200 OK") != std::string::npos);
    assert(loras.find("\"/adapters/aiml.gguf\"") != std::string::npos);
    assert(loras.find("\"/adapters/family.gguf\"") != std::string::npos);
    assert(loras.find("\"scale\":1.5") != std::string::npos);

    const std::string models = http_roundtrip(port, make_http_get("/v1/models"));
    assert(models.find("200 OK") != std::string::npos);
    assert(models.find("\"id\":\"hearth-v6\"") != std::string::npos);

    const std::string slots = http_roundtrip(port, make_http_get("/slots"));
    assert(slots.find("200 OK") != std::string::npos);
    assert(slots.find("\"state\":\"idle\"") != std::string::npos);
  }

  // 7b. Streaming SSE with reasoning_content + tool_calls end-to-end.
  {
    const std::string body = R"json({
      "model": "hearth-v6",
      "stream": true,
      "tools": [{"type":"function","function":{"name":"get_weather","parameters":{"type":"object"}}}],
      "messages": [{"role":"user","content":"CALL_TOOL"}]
    })json";
    const std::string resp = http_roundtrip(port, make_http_post("/v1/chat/completions", body));
    assert(resp.find("200 OK") != std::string::npos);
    assert(resp.find("text/event-stream") != std::string::npos);
    assert(resp.find("\"reasoning_content\":\"") != std::string::npos);
    assert(resp.find("\"tool_calls\":[") != std::string::npos);
    assert(resp.find("\"name\":\"get_weather\"") != std::string::npos);
    assert(resp.find("Portland") != std::string::npos);
    assert(resp.find("\"finish_reason\":\"tool_calls\"") != std::string::npos);
    assert(resp.find("data: [DONE]") != std::string::npos);
  }

  // 7c. Streaming SSE with reasoning_content + final content.
  {
    const std::string body = R"json({
      "model": "hearth-v6",
      "stream": true,
      "messages": [{"role":"user","content":"Say hello"}]
    })json";
    const std::string resp = http_roundtrip(port, make_http_post("/v1/chat/completions", body));
    assert(resp.find("200 OK") != std::string::npos);
    assert(resp.find("\"reasoning_content\":\"") != std::string::npos);
    assert(resp.find("\"content\":\"") != std::string::npos);
    assert(resp.find("\"finish_reason\":\"stop\"") != std::string::npos);
    assert(resp.find("data: [DONE]") != std::string::npos);
  }

  // 7d. Client disconnect mid-stream -> cancels lane and releases slot cleanly!
  {
    const int fd = connect_loopback(port);
    const std::string body = R"json({
      "model": "hearth-v6",
      "stream": true,
      "max_tokens": 256,
      "messages": [{"role":"user","content":"SLOW_STREAM"}]
    })json";
    const std::string req = make_http_post("/v1/chat/completions", body);
    assert(::send(fd, req.data(), req.size(), 0) == static_cast<ssize_t>(req.size()));

    // Read initial HTTP headers + first SSE data chunk, then abruptly close socket.
    std::string partial;
    char buf[512];
    while (partial.find("data:") == std::string::npos) {
      const ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
      assert(n > 0);
      partial.append(buf, static_cast<std::size_t>(n));
    }
    ::close(fd);

    // Wait briefly and verify all 4 slots return to idle cleanly!
    bool all_idle = false;
    for (int tries = 0; tries < 100; ++tries) {
      const std::string health = server.health_json();
      if (health.find("\"slots_active\":0") != std::string::npos &&
          health.find("\"slots_queued\":0") != std::string::npos) {
        all_idle = true;
        break;
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
    assert(all_idle);
  }

  // 7e. Operator /slots/evict with exact SlotEvictionPin vs mismatched pin.
  {
    const std::string bad_evict = http_roundtrip(
        port, make_http_post("/slots/evict",
                             "{\"serve_id\":\"wrong\",\"serve_generation\":7,\"request_id\":1,"
                             "\"lease_generation\":1,\"slot_id\":0,\"task_id\":1}"));
    assert(bad_evict.find("409 Conflict") != std::string::npos);

    // Start a slow request on slot 0, read its live pin from /slots, and evict it!
    std::thread slow_client([&] {
      const std::string body = R"json({
        "model": "hearth-v6",
        "id_slot": 0,
        "max_tokens": 600,
        "messages": [{"role":"user","content":"SLOW_STREAM"}]
      })json";
      const std::string resp = http_roundtrip(port, make_http_post("/v1/chat/completions", body));
      assert(resp.find("499 Request Cancelled") != std::string::npos);
    });

    uint64_t req_id = 0, lease_gen = 0, task_id = 0;
    for (int tries = 0; tries < 100; ++tries) {
      const std::string slots_str = server.slots_json();
      const auto arr = native_json_wire::array(slots_str);
      const auto s0 = native_json_wire::object(arr[0]);
      if (s0.at("is_processing") == "true") {
        req_id = native_json_wire::unsigned_integer(s0.at("request_id"), "request_id");
        lease_gen = native_json_wire::unsigned_integer(s0.at("lease_generation"), "lease_generation");
        task_id = native_json_wire::unsigned_integer(s0.at("task_id"), "task_id");
        break;
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    assert(req_id > 0 && lease_gen > 0 && task_id > 0);

    const std::string pin_json =
        "{\"serve_id\":\"hearth-test\",\"serve_generation\":7,\"request_id\":" +
        std::to_string(req_id) + ",\"lease_generation\":" + std::to_string(lease_gen) +
        ",\"slot_id\":0,\"task_id\":" + std::to_string(task_id) + "}";
    const std::string evict_resp = http_roundtrip(port, make_http_post("/slots/evict", pin_json));
    assert(evict_resp.find("200 OK") != std::string::npos);
    assert(evict_resp.find("\"evicted\":true") != std::string::npos);

    slow_client.join();
  }

  edge.stop();
  edge_thread.join();
  server.stop();
  std::cout << "[PASS] test_live_http_edge_sse_tools_cancel_and_evict\n";
}

void test_swa_wrap_prefix_guard_and_chat_template_kwargs(const TokenizerTable& tok) {
  // Bug 2: chat_template_kwargs.reasoning_effort fallback (and top-level precedence).
  {
    const auto req_ctk = parse_hearth_chat_request(R"json({
      "model": "gpt-oss-120b",
      "chat_template_kwargs": {"reasoning_effort": "low"},
      "messages": [{"role":"user","content":"Hi"}]
    })json");
    assert(req_ctk.reasoning_effort == "low");

    const auto req_top = parse_hearth_chat_request(R"json({
      "model": "gpt-oss-120b",
      "reasoning_effort": "high",
      "chat_template_kwargs": {"reasoning_effort": "low"},
      "messages": [{"role":"user","content":"Hi"}]
    })json");
    assert(req_top.reasoning_effort == "high");
  }

  // Bug 1: SWA ring-wrap fallback on HearthServer::pick_idle_slot / admit_task_to_slot.
  {
    MockHearthAqlBackend backend(tok, [&](const std::string&) {
      return encode_harmony_script(tok, "<|channel|>final<|message|>3 edges<|return|>");
    }, 0);
    HearthServerConfig cfg{};
    cfg.max_slots = 2;
    cfg.max_ctx_per_slot = 4096;
    cfg.speculative_mode = HearthSpeculativeMode::None;
    HearthServer server(backend, tok, cfg);
    std::string err;
    assert(server.start(err));

    // Turn 1 on pinned slot 0: > 2304 tokens (byte-level test tokenizer -> 900 * "ok " = 2700+ tokens, < 4096).
    std::string long_msg;
    long_msg.reserve(3000);
    for (int i = 0; i < 900; ++i) long_msg += "ok ";
    {
      const std::string body =
          std::string(R"({"model":"hearth-v6","id_slot":0,"cache_prompt":true,"max_tokens":16,"messages":[{"role":"user","content":")") +
          long_msg + R"("}]})";
      const auto r1 = server.handle_chat_json(body, "scope-a");
      assert(r1.http_status == 200);
    }

    // Turn 2 on pinned slot 0 with cache_prompt=true: shares system prefix, MUST NOT reuse wrapped SWA KV!
    const uint64_t resets_before = backend.reset_calls();
    const uint64_t reuse_before = backend.prefix_reuse_calls();
    {
      const std::string body = R"json({
        "model": "hearth-v6",
        "id_slot": 0,
        "cache_prompt": true,
        "max_tokens": 16,
        "messages": [{"role":"user","content":"How many edges does a triangle have?"}]
      })json";
      const auto r2 = server.handle_chat_json(body, "scope-a");
      assert(r2.http_status == 200);
      assert(r2.body.find("\"cached_tokens\":0") != std::string::npos);
    }
    assert(backend.reset_calls() == resets_before + 1);
    assert(backend.prefix_reuse_calls() == reuse_before);

    server.stop();
  }
  std::cout << "[PASS] test_swa_wrap_prefix_guard_and_chat_template_kwargs\n";
}

void test_tool_grammar_enforcement_and_props(const TokenizerTable& tok) {
  // End-to-end HearthServer test: offered ONLY {card_asks}, tool_choice="required".
  // Even when the backend's preferred script tries to call un-offered "search",
  // the shared NativeToolGrammarOwner masks the illegal token so "search" can NEVER
  // be emitted, increments tool_grammar_mask_fires in /props, and respects the
  // lab kill-switch (enable_tool_grammar = false).
  {
    MockHearthAqlBackend backend(tok, [&](const std::string&) {
      // Model tries to think freely then emit un-offered "search" tool call.
      return encode_harmony_script(
          tok,
          "<|channel|>analysis<|message|>Need to inspect.<|end|>"
          "<|start|>assistant to=functions.search<|channel|>commentary<|message|>{\"q\":\"x\"}<|call|>");
    }, 0);

    HearthServerConfig cfg{};
    cfg.max_slots = 2;
    cfg.max_ctx_per_slot = 4096;
    cfg.speculative_mode = HearthSpeculativeMode::None;
    cfg.enable_tool_grammar = true;
    HearthServer server(backend, tok, cfg);
    std::string err;
    assert(server.start(err));
    assert(server.props_json().find("\"tool_grammar_enabled\":true") != std::string::npos);

    const std::string body = R"json({
      "model": "hearth-v6",
      "max_tokens": 96,
      "temperature": 0.0,
      "tools": [{
        "type": "function",
        "function": {
          "name": "card_asks",
          "description": "Record card asks",
          "parameters": {
            "type": "object",
            "properties": {
              "asks": {"type": "array", "items": {"type": "string"}, "minItems": 1}
            },
            "required": ["asks"],
            "additionalProperties": false
          }
        }
      }],
      "tool_choice": "required",
      "messages": [{"role": "user", "content": "Extract asks."}]
    })json";

    const auto r = server.handle_chat_json(body, "scope-grammar");
    assert(r.http_status == 200);
    // Un-offered "search" MUST NEVER appear as a tool_call name!
    assert(r.body.find("\"name\":\"search\"") == std::string::npos);
    // Mask MUST have fired at least once when blocking "search"!
    assert(server.props_json().find("\"tool_grammar_mask_fires\":0") == std::string::npos);

    server.stop();
  }

  // Lab kill-switch (--no-tool-grammar / enable_tool_grammar = false)
  {
    MockHearthAqlBackend backend(tok, [&](const std::string&) {
      return encode_harmony_script(
          tok,
          "<|channel|>analysis<|message|>Free.<|end|>"
          "<|start|>assistant to=functions.search<|channel|>commentary<|message|>{\"q\":\"x\"}<|call|>");
    }, 0);
    HearthServerConfig cfg{};
    cfg.max_slots = 2;
    cfg.max_ctx_per_slot = 4096;
    cfg.speculative_mode = HearthSpeculativeMode::None;
    cfg.enable_tool_grammar = false;
    HearthServer server(backend, tok, cfg);
    std::string err;
    assert(server.start(err));
    assert(server.props_json().find("\"tool_grammar_enabled\":false") != std::string::npos);
    server.stop();
  }

  std::cout << "[PASS] test_tool_grammar_enforcement_and_props\n";
}

void test_dynamic_lora_routing_isolation_and_http_header(const TokenizerTable& tok) {
  MockHearthAqlBackend backend(tok, [&](const std::string&) {
    return encode_harmony_script(tok, "<|channel|>final<|message|>OK<|return|>");
  }, 0);

  HearthServerConfig cfg{};
  cfg.max_slots = 2;
  cfg.max_ctx_per_slot = 4096;
  cfg.speculative_mode = HearthSpeculativeMode::None;
  cfg.dynamic_loras = {
      {"alpha", "/tmp/alpha.gguf", 1.0f},
      {"beta", "/tmp/beta.gguf", 0.75f},
  };
  HearthServer server(backend, tok, cfg);
  std::string err;
  assert(server.start(err));

  // /lora-adapters reports dynamic adapters at scale=0 (at rest) with active_scale.
  const std::string la = server.lora_adapters_json();
  assert(la.find("\"mode\":\"dynamic\"") != std::string::npos);
  assert(la.find("\"name\":\"alpha\"") != std::string::npos);
  assert(la.find("\"name\":\"beta\"") != std::string::npos);
  assert(la.find("\"scale\":0") != std::string::npos);
  assert(server.props_json().find("\"dynamic_loras_count\":2") != std::string::npos);

  const std::string base_body = R"json({
    "model": "hearth-v6",
    "id_slot": 0,
    "cache_prompt": true,
    "max_tokens": 8,
    "messages": [{"role": "user", "content": "Dynamic adapter check."}]
  })json";

  // 1) Default (off) -> adapter_id=0.
  backend.clear_seen_adapter_ids();
  {
    const auto r = server.handle_chat_json(base_body, "scope-dyn");
    assert(r.http_status == 200);
    const auto ids = backend.seen_adapter_ids();
    assert(!ids.empty());
    for (int32_t id : ids) assert(id == 0);
  }

  // 2) Same prompt + same scope_key via X-Annul-Adapter: alpha -> adapter_id=1 AND MUST NOT reuse off KV!
  backend.clear_seen_adapter_ids();
  {
    const auto r = server.handle_chat_json(base_body, "scope-dyn", {}, "alpha");
    assert(r.http_status == 200);
    assert(r.body.find("\"cached_tokens\":0") != std::string::npos);
    const auto ids = backend.seen_adapter_ids();
    assert(!ids.empty());
    for (int32_t id : ids) assert(id == 1);
  }

  // 3) Same prompt + same scope_key + same adapter alpha -> MUST hit warm prefix cache!
  {
    const auto r = server.handle_chat_json(base_body, "scope-dyn", {}, "alpha");
    assert(r.http_status == 200);
    assert(r.body.find("\"cached_tokens\":0") == std::string::npos);
  }

  // 4) JSON lora_adapter overrides header -> adapter_id=2 (beta) AND MUST NOT reuse alpha KV!
  backend.clear_seen_adapter_ids();
  {
    const std::string beta_body = R"json({
      "model": "hearth-v6",
      "id_slot": 0,
      "cache_prompt": true,
      "lora_adapter": "beta",
      "max_tokens": 8,
      "messages": [{"role": "user", "content": "Dynamic adapter check."}]
    })json";
    const auto r = server.handle_chat_json(beta_body, "scope-dyn", {}, "alpha");
    assert(r.http_status == 200);
    assert(r.body.find("\"cached_tokens\":0") != std::string::npos);
    const auto ids = backend.seen_adapter_ids();
    assert(!ids.empty());
    for (int32_t id : ids) assert(id == 2);
  }

  // 5) Unknown adapter -> HTTP 400.
  {
    const auto r = server.handle_chat_json(base_body, "scope-dyn", {}, "nonexistent");
    assert(r.http_status == 400);
    assert(r.body.find("unknown lora_adapter") != std::string::npos);
  }

  // 6) HttpEdge framing parses X-Annul-Adapter cleanly while preserving X-KPS-Freeform: raw!
  {
    const std::string raw_http =
        "POST /v1/chat/completions HTTP/1.1\r\n"
        "Host: localhost\r\n"
        "X-Annul-Adapter: beta\r\n"
        "X-KPS-Freeform: raw\r\n"
        "Content-Length: 2\r\n\r\n{}";
    const auto req = parse_http_request(raw_http, 65536);
    assert(req.ok);
    assert(req.adapter_header == "beta");
    assert(req.freeform_raw);
  }

  server.stop();
  std::cout << "[PASS] test_dynamic_lora_routing_isolation_and_http_header\n";
}

void test_idle_reclaim_ttl_and_pressure() {
  struct FakeSlot {
    bool cached{false};
    std::chrono::steady_clock::time_point last_at{};
    uint64_t seq{0};
  };
  const auto now = std::chrono::steady_clock::now();
  std::vector<std::unique_ptr<FakeSlot>> slots;
  auto add = [&](bool cached, int age_s, uint64_t seq) {
    auto s = std::make_unique<FakeSlot>();
    s->cached = cached;
    s->last_at = now - std::chrono::seconds(age_s);
    s->seq = seq;
    slots.push_back(std::move(s));
  };
  const int32_t ttl_s = kps::keel::kDefaultSlotIdleTtlS;
  assert(ttl_s == 104400);         // 29 hours
  add(true, ttl_s + 100, 1);       // expired by TTL
  add(true, ttl_s - 100, 2);       // oldest surviving: a day-old page is still kept
  add(true, 50, 3);                // newest surviving
  add(false, ttl_s + 5000, 0);     // already empty

  uint64_t fake_avail = 2ull << 30;  // TTL brings to 7 GiB (< 8 GiB) -> triggers 1 pressure eviction
  const auto rr = run_idle_reclaim(
      slots,
      ttl_s,
      8192,
      now,
      [](const FakeSlot& s) { return s.cached; },
      [](const FakeSlot& s) { return s.last_at; },
      [](const FakeSlot& s) { return s.seq; },
      [&](FakeSlot& s) {
        s.cached = false;
        fake_avail += 5ull << 30;  // freeing slot 0 -> 7 GiB, slot 1 -> 12 GiB
        return true;
      },
      [&]() -> uint64_t { return fake_avail; });
  assert(rr.ttl_evictions == 1);
  assert(rr.pressure_evictions == 1);
  assert(!slots[0]->cached);
  assert(!slots[1]->cached);
  assert(slots[2]->cached);
#if defined(__linux__) || defined(__APPLE__)
  assert(read_host_mem_available_bytes() > 0);  // 0 reads as unknown and turns pressure eviction off
#endif
  std::cout << "[PASS] test_idle_reclaim_ttl_and_pressure\n";
}

void test_ram_floor_drops_one_page_per_reading() {
  struct FakeSlot {
    bool cached{true};
    uint64_t seq{0};
  };
  std::vector<std::unique_ptr<FakeSlot>> slots;
  for (uint64_t seq : {3, 1, 2}) slots.push_back(std::make_unique<FakeSlot>(FakeSlot{true, seq}));
  const auto pass = [&] {  // a floor no machine clears, judged on this machine's own reading
    return run_idle_reclaim(
        slots, 0, 1 << 30, std::chrono::steady_clock::now(),
        [](const FakeSlot& s) { return s.cached; },
        [](const FakeSlot&) { return std::chrono::steady_clock::time_point{}; },
        [](const FakeSlot& s) { return s.seq; },
        [](FakeSlot& s) { return !(s.cached = false); }).pressure_evictions;
  };
#if defined(__APPLE__)
  assert(pass() == 1 && !slots[1]->cached);  // the oldest, and only it
  assert(pass() == 0);                       // the counters have not moved yet
  std::this_thread::sleep_for(std::chrono::milliseconds(2050));
  assert(pass() == 1 && !slots[2]->cached && slots[0]->cached);
#elif defined(__linux__)
  assert(pass() == 3);  // every read is a new one
#endif
  std::cout << "[PASS] test_ram_floor_drops_one_page_per_reading\n";
}
void test_match_page() {
  using Toks = std::vector<int32_t>;
  const Toks prompt{1, 2, 3, 4};
  const Toks answered{1, 2, 3, 4, 9};  // the page after an answer: the prompt and what was generated
  const auto same = [](PageMatch m, size_t len, bool ckpt) { return m.len == len && m.use_ckpt == ckpt; };

  assert(same(match_page(Toks{1, 2, 3, 4, 9, 5}, answered, prompt, true), 5, false));  // next turn, answer kept
  assert(same(match_page(Toks{1, 2, 3, 4, 7, 5}, answered, prompt, true), 4, true));   // next turn, answer re-rendered
  assert(same(match_page(prompt, answered, prompt, true), 4, true));                   // the same request again
  assert(same(match_page(prompt, answered, prompt, false), 0, false));                 // no logits: a token must run
  assert(same(match_page(prompt, prompt, Toks{}, false), 0, false));                   // a live end cannot be sampled
  assert(same(match_page(Toks{1, 2, 3}, answered, prompt, true), 0, false));           // no stepping back
  assert(same(match_page(Toks{8, 2, 3, 4, 9, 5}, answered, prompt, true), 0, false));  // another page
  std::cout << "[PASS] test_match_page\n";
}
}  // namespace

int main() {
  const TokenizerTable tok = make_harmony_test_tokenizer();
  test_harmony_request_and_prompt(tok);
  test_harmony_stream_parser();
  test_ngram_drafter_and_verify();
  test_28_concurrent_mixed_batch_and_speculative(tok);
  test_prefix_cache_and_scope_fencing(tok);
  test_a_warm_page_meets_strangers(tok);
  test_a_page_remembers_how_long_it_was(tok);
  test_a_call_that_keeps_nothing_teaches_nothing(tok);
  test_a_header_nobody_checked_names_no_owner(tok);
  test_reads_narrow_beside_a_writer(tok);
  test_writers_get_their_share(tok);
  test_the_writers_share_passes_no_reader_over(tok);
  test_a_page_given_less_time(tok);
  test_a_page_waits_for_its_caller(tok);
  for (const int32_t unnamed_s : {0, 1800}) test_less_time_goes_before_short(tok, unnamed_s);
  test_a_page_that_goes_anyway_is_gone_on_from(tok);
  test_slot_choice();
  test_reasoning_budget_enforcement(tok);
  test_live_http_edge_sse_tools_cancel_and_evict(tok);
  test_swa_wrap_prefix_guard_and_chat_template_kwargs(tok);
  test_tool_grammar_enforcement_and_props(tok);
  test_dynamic_lora_routing_isolation_and_http_header(tok);
  test_idle_reclaim_ttl_and_pressure();
  test_ram_floor_drops_one_page_per_reading();
  test_match_page();
  std::cout << "ALL HEARTH SERVER TESTS PASSED!\n";
  return 0;
}
