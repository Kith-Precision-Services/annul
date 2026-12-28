// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// Clean-room Apache-2.0 unit & loopback HTTP/SSE tests for VellumServer
// (unified single-process Vellum / Inkwell / Nano serving engine):
//   1. Request parsing (chat + tools + tool_choice + reasoning_effort + raw completions)
//   2. Non-streaming + streaming SSE chat completions over real loopback HttpEdge
//   3. Batched multi-owner DSpark speculative verification + rollback/commit accounting
//   4. Inkling NativeToolGrammarOwner enforcement (required / auto / named / none)
//   5. Scope-fenced prefix cache reuse (seal checkpoint rollback + multi-turn full hit)
//   6. Concurrent multi-lane C=4 & C=8 batching with anti-starvation short-prompt scheduling
//   7. /health, /props, /slots, /v1/models, /tokenize, /apply-template, /cache/reclaim

#include "kps/keel/annul_commit.hpp"
#include "kps/serve/vellum_server.hpp"
#include "kps/keel/vellum_hip_backend.hpp"
#include "kps/serve/http_edge.hpp"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include <atomic>
#include <cassert>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <mutex>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <vector>

namespace {

using namespace kps::keel;
using namespace kps::serve;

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

// Build a clean deterministic GPT-2 byte-level BPE Inkling-2 tokenizer for testing.
TokenizerTable make_test_tokenizer() {
  TokenizerTable t;
  t.model = "gpt2";
  t.pre = "inkling2";

  // Exact GPT-2 byte-to-unicode table for all 256 byte values.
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

  // Helper converting UTF-8 literal to GPT-2 byte-encoded piece string.
  auto encode_b2u = [&](std::string_view raw) {
    std::string out;
    for (unsigned char c : raw) out += b2u[c];
    return out;
  };

  auto add_normal = [&](std::string_view raw) -> uint64_t {
    const uint64_t id = t.tokens.size();
    t.tokens.push_back(encode_b2u(raw));
    t.token_types.push_back(static_cast<uint8_t>(TokenType::Normal));
    return id;
  };
  auto add_ctrl = [&](const char* lit) -> uint64_t {
    const uint64_t id = t.tokens.size();
    t.tokens.push_back(lit);
    t.token_types.push_back(static_cast<uint8_t>(TokenType::Control));
    return id;
  };

  // Dummy merge so encode_ready == true.
  t.tokens.push_back("th");
  t.token_types.push_back(static_cast<uint8_t>(TokenType::Normal));
  t.bpe_ranks.emplace("t h", 0);

  // Core Inkling control tokens.
  (void)add_ctrl("<|message_user|>");
  (void)add_ctrl("<|message_model|>");
  (void)add_ctrl("<|message_system|>");
  (void)add_ctrl("<|message_tool|>");
  (void)add_ctrl("<|content_text|>");
  (void)add_ctrl("<|content_thinking|>");
  (void)add_ctrl("<|content_xml|>");
  (void)add_ctrl("<|content_invoke_tool_json|>");
  const uint64_t end_msg_id = add_ctrl("<|end_message|>");
  const uint64_t eos_id = add_ctrl("<|content_model_end_sampling|>");

  // Multi-byte word pieces for richer token tests (using GPT-2 byte encoding).
  (void)add_normal("Hello");
  (void)add_normal(" world");
  (void)add_normal("Thinking");
  (void)add_normal(" ok");
  (void)add_normal("{\"name\":\"");
  (void)add_normal("get_weather");
  (void)add_normal("\",\"args\":{");
  (void)add_normal("\"city\":\"");
  (void)add_normal("Tokyo");
  (void)add_normal("\"}}");

  t.vocab = t.tokens.size();
  t.eos_id = eos_id;
  t.eos_known = true;
  t.eot_id = eos_id;
  t.eot_known = true;
  t.loaded = true;
  finalize_tokenizer_table(&t);
  t.eog_ids.insert(end_msg_id);  // Verify VellumServer NEVER treats <|end_message|> as EOG!
  return t;
}

int32_t find_piece_id(const TokenizerTable& t, std::string_view raw) {
  auto it = t.piece_to_id.find(std::string(raw));
  if (it != t.piece_to_id.end()) return static_cast<int32_t>(it->second);
  // Match decoded piece via token_to_piece (handles GPT-2 Ġ leading space).
  for (std::size_t i = 0; i < t.tokens.size(); ++i) {
    if (token_to_piece(t, i, true) == raw) return static_cast<int32_t>(i);
  }
  assert(false && "test piece not found in tokenizer");
  return -1;
}

// Deterministic scripted mock VellumHipBackend supporting:
//   - Padded vocab stride testing (vocab_size = vocab_unpadded + 8)
//   - Speculative snapshot / commit_slot / rollback_slot verification
//   - Batched dspark_draft_many (with configurable accept/reject mismatches)
//   - save_seal_checkpoint + exact rollback accounting
//   - Multi-owner mixed prefill + decode frame validation
class ScriptedVellumBackend final : public VellumHipBackend {
 public:
  std::function<void()> while_writing;

  ScriptedVellumBackend(int32_t vocab_unpadded, int32_t eos_id, int32_t vocab_pad = 8) {
    arch_.vocab_unpadded = vocab_unpadded;
    arch_.vocab_padded = vocab_unpadded + vocab_pad;
    arch_.vocab_size = arch_.vocab_padded;
    arch_.swa_window = 1024;
    arch_.swa_ring = 2048;
    arch_.is_looped = true;
    arch_.eos_token_id = eos_id;
  }

  void set_script(std::vector<int32_t> target_seq, std::vector<int32_t> draft_override = {}) {
    std::lock_guard<std::mutex> lk(mu_);
    target_seq_ = std::move(target_seq);
    draft_override_ = std::move(draft_override);
  }

  void set_dspark_enabled(bool on) { dspark_loaded_ = on; }
  void set_looped(bool on) { arch_.is_looped = on; }
  void set_swa(int32_t window, int32_t ring) {
    arch_.swa_window = window;
    arch_.swa_ring = ring;
  }
  void set_solospec_enabled(bool on) { solospec_loaded_ = on; }
  void set_solospec_decoy_branch(bool on) { solospec_decoy_branch_ = on; }
  void set_solospec_weak_draft(bool on) { solospec_weak_draft_ = on; }
  void set_gpu_argmax_mode(bool on) {
    std::lock_guard<std::mutex> lk(mu_);
    gpu_argmax_mode_ = on;
  }

  bool init(const VellumHipInitOptions& options, std::string& err) override {
    (void)err;
    max_slots_ = options.max_slots;
    slots_.assign(static_cast<std::size_t>(max_slots_), SlotData{});
    return true;
  }
  bool load_model(std::string_view, std::string&) override { return true; }
  bool load_dspark(std::string_view, std::string&) override {
    dspark_loaded_ = true;
    return true;
  }
  void shutdown() noexcept override {}

  const VellumArchConfig& arch() const noexcept override { return arch_; }
  const VellumDSparkConfig& dspark_arch() const noexcept override { return dspark_arch_; }
  const VellumHipDeviceInfo& device_info() const noexcept override { return dev_info_; }
  bool dspark_ready() const noexcept override { return dspark_loaded_; }
  bool solospec_ready() const noexcept override { return solospec_loaded_; }

  bool alloc_slot(int32_t slot, int32_t max_ctx, uint64_t scope_id, std::string& err) override {
    std::lock_guard<std::mutex> lk(mu_);
    if (slot < 0 || slot >= max_slots_) {
      err = "slot out of range";
      return false;
    }
    auto& s = slots_[static_cast<std::size_t>(slot)];
    s = SlotData{};
    s.state.allocated = true;
    s.state.scope_id = scope_id;
    s.state.max_ctx = max_ctx;
    s.state.kv_pages_resident = 1280;  // Simulate fixed pre-allocated SWA pages on empty slots.
    return true;
  }

  bool reset_slot(int32_t slot, uint64_t new_scope_id, std::string& err) override {
    std::lock_guard<std::mutex> lk(mu_);
    if (slot < 0 || slot >= max_slots_) {
      err = "slot out of range";
      return false;
    }
    auto& s = slots_[static_cast<std::size_t>(slot)];
    const int32_t mc = s.state.max_ctx;
    s = SlotData{};
    s.state.allocated = true;
    s.state.max_ctx = mc;
    s.state.scope_id = new_scope_id;
    ++reset_calls_;
    return true;
  }

  void free_slot(int32_t slot) noexcept override {
    std::lock_guard<std::mutex> lk(mu_);
    if (slot >= 0 && slot < max_slots_) slots_[static_cast<std::size_t>(slot)] = SlotData{};
  }

  VellumSlotState slot_state(int32_t slot) const noexcept override {
    std::lock_guard<std::mutex> lk(mu_);
    if (slot < 0 || slot >= max_slots_) return {};
    return slots_[static_cast<std::size_t>(slot)].state;
  }

  bool snapshot_slot(int32_t slot, std::string& err) override {
    std::lock_guard<std::mutex> lk(mu_);
    auto& s = slots_[static_cast<std::size_t>(slot)];
    if (!s.state.allocated || s.state.has_snapshot) {
      err = "invalid snapshot_slot";
      return false;
    }
    s.state.has_snapshot = true;
    s.state.snap_seq_len = s.state.seq_len;
    return true;
  }

  bool commit_slot(int32_t slot, int32_t accepted_tokens, std::string& err) override {
    std::lock_guard<std::mutex> lk(mu_);
    auto& s = slots_[static_cast<std::size_t>(slot)];
    if (!s.state.has_snapshot) {
      err = "commit_slot without snapshot";
      return false;
    }
    s.state.seq_len = s.state.snap_seq_len + accepted_tokens;
    s.state.has_snapshot = false;
    s.state.snap_seq_len = 0;
    s.state.kv_pages_resident = static_cast<uint32_t>((s.state.seq_len + 63) / 64);
    ++commit_calls_;
    return true;
  }

  bool commit_slots_many(std::span<const VellumSlotCommit> commits, std::string& err) override {
    ++commit_many_calls_;
    for (const auto& c : commits) {
      if (c.path_len > 0) {
        ++solospec_tree_commits_;
        last_tree_rows_ = c.accepted_tokens;
        if (c.accepted_tokens != c.path_len) {
          err = "solospec commit accepted_tokens != path_len";
          return false;
        }
        if (c.commit_trace_idx != 1 + static_cast<int32_t>(c.path_nodes[static_cast<std::size_t>(c.path_len - 1)])) {
          err = "solospec commit_trace_idx mismatch";
          return false;
        }
        for (int32_t p = 1; p < c.path_len; ++p) {
          if (c.path_nodes[static_cast<std::size_t>(p)] != p) {
            ++solospec_nonchain_compactions_;
            break;
          }
        }
      }
      if (!commit_slot(c.slot, c.accepted_tokens, err)) return false;
    }
    return true;
  }

  bool read_logits_row(int32_t row_idx, std::span<float> dst, std::string& err) override {
    std::lock_guard<std::mutex> lk(mu_);
    const std::size_t vs = static_cast<std::size_t>(arch_.vocab_size);
    if (row_idx < 0 || static_cast<std::size_t>(row_idx + 1) * vs > last_dev_logits_.size() ||
        dst.size() < vs) {
      err = "read_logits_row out of bounds";
      return false;
    }
    std::memcpy(dst.data(), last_dev_logits_.data() + static_cast<std::size_t>(row_idx) * vs,
                vs * sizeof(float));
    ++read_logits_row_calls_;
    return true;
  }

  bool save_seal_checkpoint(int32_t slot, int32_t seq_len, std::string& err) override {
    std::lock_guard<std::mutex> lk(mu_);
    if (slot < 0 || slot >= max_slots_) {
      err = "slot out of range";
      return false;
    }
    slots_[static_cast<std::size_t>(slot)].sealed_len = seq_len;
    ++seal_calls_;
    return true;
  }

  bool rollback_slot(int32_t slot, int32_t target_seq_len, std::string& err) override {
    std::lock_guard<std::mutex> lk(mu_);
    auto& s = slots_[static_cast<std::size_t>(slot)];
    if (s.state.has_snapshot && target_seq_len == s.state.snap_seq_len) {
      s.state.seq_len = s.state.snap_seq_len;
      s.state.has_snapshot = false;
      return true;
    }
    if (arch_.is_looped && target_seq_len != s.sealed_len) {
      err = "rollback target does not match sealed_len";
      return false;
    }
    s.state.seq_len = target_seq_len;
    s.state.kv_pages_resident = static_cast<uint32_t>((s.state.seq_len + 63) / 64);
    s.gen_step = 0;
    ++rollback_calls_;
    return true;
  }

  bool forward_mixed_frame(const VellumMixedFrame& frame,
                           VellumForwardOutput& out,
                           std::string& err) override {
    if (while_writing && frame.decode_owners > 0) while_writing();
    std::lock_guard<std::mutex> lk(mu_);
    if (!frame.validate(max_slots_)) {
      err = "invalid VellumMixedFrame";
      return false;
    }
    const int32_t logit_rows = frame.total_logit_rows();
    const std::size_t need =
        static_cast<std::size_t>(logit_rows) * static_cast<std::size_t>(arch_.vocab_size);
    const bool use_gpu_argmax =
        gpu_argmax_mode_ && out.argmax_ids.size() >= static_cast<std::size_t>(logit_rows);
    const bool skip_d2h = use_gpu_argmax && out.skip_logits_d2h;
    if (!skip_d2h && out.logits.size() < need) {
      err = "logits buffer too small";
      return false;
    }
    last_dev_logits_.assign(need, -5.0f);
    if (!skip_d2h) {
      std::fill(out.logits.begin(), out.logits.begin() + static_cast<std::ptrdiff_t>(need), -5.0f);
    } else if (out.logits.size() >= need) {
      // Poison host logits buffer so any unintended read without read_logits_row() fails loudly.
      std::fill(out.logits.begin(), out.logits.begin() + static_cast<std::ptrdiff_t>(need), -999.0f);
    }

    if (frame.decode_owners > max_decode_batch_seen_) {
      max_decode_batch_seen_ = frame.decode_owners;
    }
    if (frame.prefill_owners > max_prefill_batch_seen_) {
      max_prefill_batch_seen_ = frame.prefill_owners;
    }
    ++forward_calls_;

    std::size_t row = 0;
    for (int32_t i = 0; i < frame.decode_owners; ++i) {
      const auto& d = frame.decode[static_cast<std::size_t>(i)];
      auto& s = slots_[static_cast<std::size_t>(d.slot)];
      const int32_t expected_pos = d.speculative_verify ? s.state.snap_seq_len : s.state.seq_len;
      if (d.first_pos != expected_pos) {
        err = "decode first_pos mismatch";
        return false;
      }
      turn_ring(s, d.first_pos, d.n_rows);
      const int32_t base_step = s.gen_step_at_pos(d.first_pos);
      for (int32_t r = 0; r < d.n_rows; ++r) {
        const int32_t logical_off = d.is_tree ? (d.tree_pos[static_cast<std::size_t>(r)] - d.first_pos) : r;
        const int32_t target_tok = script_token(base_step + logical_off);
        const std::size_t rr = row + static_cast<std::size_t>(r);
        last_dev_logits_[rr * static_cast<std::size_t>(arch_.vocab_size) +
                         static_cast<std::size_t>(target_tok)] = 15.0f;
        if (!skip_d2h) {
          out.logits[rr * static_cast<std::size_t>(arch_.vocab_size) +
                     static_cast<std::size_t>(target_tok)] = 15.0f;
        }
        if (use_gpu_argmax) out.argmax_ids[rr] = target_tok;
      }
      row += static_cast<std::size_t>(d.n_rows);
      if (!d.speculative_verify) {
        s.state.seq_len += d.n_rows;
        s.state.kv_pages_resident = static_cast<uint32_t>((s.state.seq_len + 63) / 64);
      }
    }

    for (int32_t i = 0; i < frame.prefill_owners; ++i) {
      const auto& p = frame.prefill[static_cast<std::size_t>(i)];
      auto& s = slots_[static_cast<std::size_t>(p.slot)];
      if (s.state.seq_len != p.first_pos) {
        err = "prefill first_pos mismatch";
        return false;
      }
      turn_ring(s, p.first_pos, p.n_rows);
      s.state.seq_len += p.n_rows;
      s.state.kv_pages_resident = static_cast<uint32_t>((s.state.seq_len + 63) / 64);
      if (p.emit_last_logit) {
        s.prompt_end_pos = s.state.seq_len;
        const int32_t first_tok = script_token(0);
        last_dev_logits_[row * static_cast<std::size_t>(arch_.vocab_size) +
                         static_cast<std::size_t>(first_tok)] = 15.0f;
        if (!skip_d2h) {
          out.logits[row * static_cast<std::size_t>(arch_.vocab_size) +
                     static_cast<std::size_t>(first_tok)] = 15.0f;
        }
        if (use_gpu_argmax) out.argmax_ids[row] = first_tok;
        ++row;
      }
    }
    out.argmax_ready = use_gpu_argmax;
    if (skip_d2h) ++skip_d2h_calls_;
    return true;
  }

  bool dspark_draft_many(const VellumDSparkBatchRequest& req,
                         VellumDSparkBatchResult& out,
                         std::string& err) override {
    std::lock_guard<std::mutex> lk(mu_);
    if (!dspark_loaded_) {
      err = "dspark not loaded";
      return false;
    }
    if (!req.validate(max_slots_)) {
      err = "invalid dspark batch";
      return false;
    }
    ++dspark_calls_;
    out.count = req.count;
    for (int32_t i = 0; i < req.count; ++i) {
      const auto& o = req.owners[static_cast<std::size_t>(i)];
      const auto& s = slots_[static_cast<std::size_t>(o.slot)];
      auto& ores = out.owners[static_cast<std::size_t>(i)];
      ores.slot = o.slot;
      ores.n_drafted = o.max_draft;
      ores.valid = true;
      const int32_t base_step = s.gen_step_at_pos(o.anchor_pos);
      for (int32_t r = 0; r < o.max_draft; ++r) {
        ores.tokens[static_cast<std::size_t>(r)] = draft_token(base_step + r);
      }
    }
    return true;
  }

  bool solospec_draft_many(const VellumSoloSpecBatchRequest& req,
                           VellumSoloSpecBatchResult& out,
                           std::string& err) override {
    std::lock_guard<std::mutex> lk(mu_);
    if (!solospec_loaded_) {
      err = "solospec not loaded";
      return false;
    }
    if (!req.validate(max_slots_)) {
      err = "invalid solospec batch";
      return false;
    }
    ++solospec_calls_;
    out.count = req.count;
    for (int32_t i = 0; i < req.count; ++i) {
      const auto& o = req.owners[static_cast<std::size_t>(i)];
      const auto& s = slots_[static_cast<std::size_t>(o.slot)];
      if (o.carry_rows > 0) {
        ++solospec_carry_seen_;
        solospec_max_carry_rows_ = std::max(solospec_max_carry_rows_, o.carry_rows);
      }
      auto& ores = out.owners[static_cast<std::size_t>(i)];
      ores.slot = o.slot;
      ores.block_size = o.block_size;
      ores.top_k = std::max(1, std::min(o.top_k_return, kVellumMaxSoloSpecTopK));
      ores.valid = true;
      const int32_t base_step = s.gen_step_at_pos(o.anchor_pos);
      const int32_t n_depths = o.block_size - 1;
      for (int32_t d = 0; d < n_depths; ++d) {
        const int32_t true_tok = draft_token(base_step + d);
        const int32_t decoy_tok = (true_tok + 1) % arch_.vocab_unpadded;
        const bool put_decoy_first = solospec_decoy_branch_ && (d == 0);
        const int32_t t0 = put_decoy_first ? decoy_tok : true_tok;
        const int32_t t1 = put_decoy_first ? true_tok : decoy_tok;
        ores.top1_tokens[static_cast<std::size_t>(d)] = t0;
        for (int32_t k = 0; k < ores.top_k; ++k) {
          const std::size_t idx =
              static_cast<std::size_t>(d) * static_cast<std::size_t>(ores.top_k) +
              static_cast<std::size_t>(k);
          if (k == 0) {
            ores.cand_tokens[idx] = t0;
            ores.cand_logprobs[idx] = solospec_weak_draft_ ? -2.30f : -0.35f;
          } else if (k == 1) {
            ores.cand_tokens[idx] = t1;
            ores.cand_logprobs[idx] = solospec_weak_draft_ ? -2.60f : -0.60f;
          } else {
            ores.cand_tokens[idx] = (true_tok + k + 2) % arch_.vocab_unpadded;
            ores.cand_logprobs[idx] = -3.0f - static_cast<float>(k);
          }
        }
      }
    }
    return true;
  }

  void invalidate_graphs() noexcept override {}
  bool synchronize(std::string&) override { return true; }

  int32_t forward_calls() const { return forward_calls_; }
  int32_t dspark_calls() const { return dspark_calls_; }
  int32_t solospec_calls() const { return solospec_calls_; }
  int32_t solospec_tree_commits() const { return solospec_tree_commits_; }
  int32_t last_tree_rows() const { return last_tree_rows_; }
  int32_t solospec_nonchain_compactions() const { return solospec_nonchain_compactions_; }
  int32_t solospec_carry_seen() const { return solospec_carry_seen_; }
  int32_t solospec_max_carry_rows() const { return solospec_max_carry_rows_; }
  int32_t commit_calls() const { return commit_calls_; }
  int32_t commit_many_calls() const { return commit_many_calls_; }
  int32_t skip_d2h_calls() const { return skip_d2h_calls_; }
  int32_t read_logits_row_calls() const { return read_logits_row_calls_; }
  int32_t seal_calls() const { return seal_calls_; }
  int32_t rollback_calls() const { return rollback_calls_; }
  int32_t max_decode_batch_seen() const { return max_decode_batch_seen_; }
  int32_t max_prefill_batch_seen() const { return max_prefill_batch_seen_; }

 private:
  struct SlotData {
    VellumSlotState state{};
    int32_t sealed_len{0};
    int32_t prompt_end_pos{0};
    int32_t gen_step{0};
    std::vector<int32_t> ring;  // which position each sliding-window cell holds
    [[nodiscard]] int32_t gen_step_at_pos(int32_t pos) const noexcept {
      // Position prompt_end_pos corresponds to feeding gen_tok[0], so output predicts gen_tok[1].
      return (pos - prompt_end_pos) + 1;
    }
  };

  // A model that is not looped keeps no copy of its window: the rows a span starts from must still be in the ring.
  void turn_ring(SlotData& s, int32_t first_pos, int32_t n_rows) const {
    s.ring.resize(static_cast<std::size_t>(arch_.swa_ring), -1);
    for (int32_t p = std::max(0, first_pos - arch_.swa_window + 1); !arch_.is_looped && p < first_pos; ++p) {
      assert(s.ring[static_cast<std::size_t>(p % arch_.swa_ring)] == p && "a kept row was written over");
    }
    for (int32_t p = first_pos; p < first_pos + n_rows; ++p) s.ring[static_cast<std::size_t>(p % arch_.swa_ring)] = p;
    s.state.swa.wrote(first_pos + n_rows, arch_.swa_ring);
  }

  int32_t script_token(int32_t idx) const {
    if (target_seq_.empty()) return arch_.eos_token_id;
    if (idx < 0) return target_seq_.front();
    if (static_cast<std::size_t>(idx) >= target_seq_.size()) return arch_.eos_token_id;
    return target_seq_[static_cast<std::size_t>(idx)];
  }

  int32_t draft_token(int32_t idx) const {
    if (!draft_override_.empty() && idx >= 0 &&
        static_cast<std::size_t>(idx) < draft_override_.size()) {
      return draft_override_[static_cast<std::size_t>(idx)];
    }
    return script_token(idx);
  }

  mutable std::mutex mu_;
  VellumArchConfig arch_{};
  VellumDSparkConfig dspark_arch_{};
  VellumHipDeviceInfo dev_info_{};
  int32_t max_slots_{8};
  bool dspark_loaded_{true};
  bool solospec_loaded_{false};
  bool solospec_decoy_branch_{false};
  bool solospec_weak_draft_{false};
  bool gpu_argmax_mode_{false};
  std::vector<SlotData> slots_;
  std::vector<int32_t> target_seq_;
  std::vector<int32_t> draft_override_;
  std::vector<float> last_dev_logits_;
  std::atomic<int32_t> forward_calls_{0};
  int32_t dspark_calls_{0};
  int32_t solospec_calls_{0};
  int32_t solospec_tree_commits_{0};
  int32_t last_tree_rows_{0};
  int32_t solospec_nonchain_compactions_{0};
  int32_t solospec_carry_seen_{0};
  int32_t solospec_max_carry_rows_{0};
  int32_t commit_calls_{0};
  int32_t commit_many_calls_{0};
  int32_t skip_d2h_calls_{0};
  int32_t read_logits_row_calls_{0};
  int32_t seal_calls_{0};
  int32_t rollback_calls_{0};
  int32_t reset_calls_{0};
  int32_t max_decode_batch_seen_{0};
  int32_t max_prefill_batch_seen_{0};
};

// Tiny loopback HTTP/1.1 client for end-to-end HttpEdge socket tests.
std::string http_request_loopback(uint16_t port,
                                  const std::string& method,
                                  const std::string& target,
                                  const std::string& body = {},
                                  const std::string& extra_headers = {}) {
  const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
  assert(fd >= 0);
  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_port = htons(port);
  addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
  const int rc = ::connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr));
  assert(rc == 0);

  std::string req = method + " " + target + " HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n";
  if (!extra_headers.empty()) req += extra_headers;
  if (!body.empty()) {
    req += "Content-Type: application/json\r\nContent-Length: " + std::to_string(body.size()) + "\r\n";
  }
  req += "\r\n" + body;

  std::size_t sent = 0;
  while (sent < req.size()) {
    const ssize_t n = ::send(fd, req.data() + sent, req.size() - sent, 0);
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

void test_request_parsing() {
  const auto good = parse_vellum_chat_request(
      R"({"model":"vellum-v1","messages":[{"role":"user","content":"Hi"}],)"
      R"("tools":[{"type":"function","function":{"name":"get_weather","description":"weather","parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}}],)"
      R"("tool_choice":"required","temperature":0.0,"max_tokens":64,"reasoning_effort":"none","stream":true})");
  assert(good.ok);
  assert(good.stream);
  assert(good.max_tokens == 64);
  assert(good.temperature == 0.0f);
  assert(good.tool_choice.mode == VellumToolChoiceMode::Required);
  assert(good.prompt_input.tools.size() == 1);
  assert(good.prompt_input.options.reasoning_effort == "none");

  const auto bad_req = parse_vellum_chat_request(
      R"({"messages":[{"role":"user","content":"Hi"}],"tool_choice":"required"})");
  assert(!bad_req.ok);

  const auto cmpl = parse_vellum_completion_request(
      R"({"prompt":"Hello","max_tokens":16,"temperature":0})");
  assert(cmpl.ok && cmpl.raw_completion && cmpl.raw_prompt == "Hello");
  const auto dry = parse_vellum_chat_request(
      R"({"messages":[{"role":"user","content":"Hi"}],"dry_multiplier":0.8,"dry_base":2,"dry_allowed_length":3,"dry_penalty_last_n":-1,"dry_sequence_breakers":["\n"]})");
  assert(dry.ok && dry.dry.enabled() && dry.dry.base == 2 && dry.dry.allowed == 3 &&
         dry.dry.breakers.size() == 1 && dry.dry.breakers.front() == "\n");
  assert(!cmpl.dry.enabled());
  const auto house = parse_vellum_chat_request(
      R"({"messages":[{"role":"user","content":"Hi"}]})", {}, 0.8f, true);
  assert(house.ok && house.temperature == 0.85f && house.min_p == 0.05f &&
         house.dry.multiplier == 0.8f && house.dry.allowed == 4 && house.dry.last_n == 2048);
  const auto override = parse_vellum_completion_request(
      R"({"prompt":"test","temperature":0,"min_p":0,"dry_multiplier":0})", 0.8f, true);
  assert(override.ok && override.temperature == 0 && override.min_p == 0 && !override.dry.enabled());
  const auto bounded = parse_vellum_completion_request(R"({"prompt":"a"})", 0.8f).dry;
  assert(bounded.enabled() && bounded.allowed == 4 && bounded.last_n == 2048);
  const auto full = parse_vellum_completion_request(
      R"({"prompt":"a","dry_allowed_length":2,"dry_penalty_last_n":-1})", 0.8f).dry;
  assert(full.allowed == 2 && full.last_n == -1);
  assert(!parse_vellum_completion_request(R"({"prompt":"a","dry_multiplier":0})", 0.8f).dry.enabled());
  assert(!parse_vellum_completion_request(R"({"prompt":"a","dry_penalty_last_n":-2})").ok);
  assert(!parse_vellum_completion_request(R"({"prompt":"a","dry_sequence_breakers":[5]})").ok);
  assert(parse_vellum_completion_request(R"({"prompt":"a","dry_multiplier":1})").dry.enabled());
}

void test_dspark_chat_and_sse_and_cache() {
  const auto tok = make_test_tokenizer();
  ScriptedVellumBackend backend(static_cast<int32_t>(tok.tokens.size()),
                                static_cast<int32_t>(tok.eos_id), /*vocab_pad=*/8);
  VellumHipInitOptions iopts{};
  iopts.max_slots = 4;
  iopts.max_ctx_per_slot = 4096;
  std::string err;
  assert(backend.init(iopts, err));

  // Script: <|content_thinking|>Thinking<|end_message|><|content_text|>Hello world!<|end_message|><|content_model_end_sampling|>
  const auto id_of = [&](const std::string& s) { return find_piece_id(tok, s); };
  const std::vector<int32_t> target_seq{
      id_of("<|content_thinking|>"),
      id_of("Thinking"),
      id_of("<|end_message|>"),
      id_of("<|content_text|>"),
      id_of("Hello"),
      id_of(" world"),
      id_of("!"),
      id_of("<|end_message|>"),
      id_of("<|content_model_end_sampling|>"),
  };
  // Deliberately mismatch draft index 2 to prove exact partial-accept rollback + commit accounting!
  std::vector<int32_t> draft_seq = target_seq;
  draft_seq[2] = id_of(" ok");
  backend.set_script(target_seq, draft_seq);

  VellumServerConfig cfg;
  cfg.model_alias = "vellum-test";
  cfg.serve_id = "vellum-test-box";
  cfg.max_slots = 4;
  cfg.max_ctx_per_slot = 4096;
  cfg.draft_max = 2;
  cfg.enable_dspark = true;
  cfg.enable_tool_grammar = true;

  VellumServer server(backend, tok, cfg);
  assert(server.start(err));

  HttpEdgeConfig ecfg;
  ecfg.host = "127.0.0.1";
  ecfg.port = 0;
  ecfg.workers = 8;
  HttpEdge edge(ecfg);
  server.bind_http_edge(edge);
  assert(edge.start(&err));
  const uint16_t port = edge.bound_port();
  std::thread edge_thread([&] { edge.serve_forever(); });

  // 1. Non-streaming chat completion with DSpark + partial reject recovery.
  const std::string body1 =
      R"({"model":"vellum-test","messages":[{"role":"user","content":"Greet me"}],"temperature":0,"max_tokens":32,"scope_key":"user-A"})";
  const std::string resp1 = http_request_loopback(port, "POST", "/v1/chat/completions", body1);
  assert(resp1.find("200 OK") != std::string::npos);
  assert(resp1.find("\"content\":\"Hello world!\"") != std::string::npos);
  assert(resp1.find("\"reasoning_content\":\"Thinking\"") != std::string::npos);
  assert(resp1.find("\"finish_reason\":\"stop\"") != std::string::npos);
  assert(backend.dspark_calls() > 0);
  assert(backend.commit_calls() > 0);
  assert(backend.seal_calls() == 1);

  // 2. Repeated same-scope prompt hits seal-checkpoint prefix cache!
  const std::string resp2 = http_request_loopback(port, "POST", "/v1/chat/completions", body1);
  assert(resp2.find("200 OK") != std::string::npos);
  assert(resp2.find("\"cached_tokens\":0") == std::string::npos);
  assert(backend.rollback_calls() >= 1);

  // Cold prefix, final prompt row and a speculative frame are distinct
  // cancellation boundaries. A retry may only see committed input rows.
  for (int cut : {3, 1, 2}) {
    const std::string scope = "cancel-" + std::to_string(cut);
    const int stop = backend.forward_calls() + cut;
    const auto cancelled = server.handle_chat_json(body1, scope, [&] {
      return backend.forward_calls() >= stop;
    });
    assert(cancelled.http_status == 499);
    const auto retry = server.handle_chat_json(body1, scope);
    assert(retry.http_status == 200);
    assert(retry.body.find("\"cached_tokens\":") != std::string::npos);
    assert(retry.body.find("\"cached_tokens\":0") == std::string::npos);
    assert(retry.body.find("Hello world!") != std::string::npos);
  }
  const auto other = server.handle_chat_json(body1, "another-owner");
  assert(other.http_status == 200 && other.body.find("\"cached_tokens\":0") != std::string::npos);

  // 3. Streaming SSE chat completion over loopback socket.
  const std::string body_sse =
      R"({"model":"vellum-test","messages":[{"role":"user","content":"Stream it"}],"temperature":0,"max_tokens":32,"stream":true,"cache_prompt":false})";
  const std::string resp_sse = http_request_loopback(port, "POST", "/v1/chat/completions", body_sse);
  assert(resp_sse.find("text/event-stream") != std::string::npos);
  assert(resp_sse.find("\"reasoning_content\":\"Thinking\"") != std::string::npos);
  assert(resp_sse.find("\"content\":\"Hello") != std::string::npos);
  assert(resp_sse.find("data: [DONE]") != std::string::npos);

  // 4. Utility routes: /health, /props, /slots, /v1/models, /tokenize, /apply-template.
  const std::string r_health = http_request_loopback(port, "GET", "/health");
  assert(r_health.find("\"commit\":\"" + std::string(kps::keel::annul_commit()) + "\"") != std::string::npos);
  assert(r_health.find("200 OK") != std::string::npos);
  const std::string r_props = http_request_loopback(port, "GET", "/props");
  assert(r_props.find("\"total_slots\":4") != std::string::npos);
  assert(r_props.find("\"dspark_ready\":true") != std::string::npos);
  assert(r_props.find("\"tool_grammar_enabled\":true") != std::string::npos);
  const std::string r_models = http_request_loopback(port, "GET", "/v1/models");
  assert(r_models.find("\"vellum-test\"") != std::string::npos);
  const std::string r_slots = http_request_loopback(port, "GET", "/slots");
  assert(r_slots.find("\"state\":\"idle\"") != std::string::npos);
  const std::string r_tok = http_request_loopback(port, "POST", "/tokenize", R"({"content":"Hello world!"})");
  assert(r_tok.find("\"tokens\":[") != std::string::npos);
  const std::string r_tmpl = http_request_loopback(
      port, "POST", "/apply-template", R"({"messages":[{"role":"user","content":"Hi"}]})");
  assert(r_tmpl.find("<|message_user|>") != std::string::npos);

  edge.stop();
  edge_thread.join();
  server.stop();
}

void test_inkling_tool_grammar_and_concurrent_batching() {
  const auto tok = make_test_tokenizer();
  ScriptedVellumBackend backend(static_cast<int32_t>(tok.tokens.size()),
                                static_cast<int32_t>(tok.eos_id), /*vocab_pad=*/4);
  VellumHipInitOptions iopts{};
  iopts.max_slots = 8;
  iopts.max_ctx_per_slot = 4096;
  std::string err;
  assert(backend.init(iopts, err));

  const auto id_of = [&](const std::string& s) { return find_piece_id(tok, s); };

  // Script a valid Inkling tool call:
  // <|message_model|><|content_invoke_tool_json|>{"name":"get_weather","args":{"city":"Tokyo"}}<|end_message|><|content_model_end_sampling|>
  const std::vector<int32_t> tool_seq{
      id_of("<|message_model|>"),
      id_of("<|content_invoke_tool_json|>"),
      id_of("{\"name\":\""),
      id_of("get_weather"),
      id_of("\",\"args\":{"),
      id_of("\"city\":\""),
      id_of("Tokyo"),
      id_of("\"}}"),
      id_of("<|end_message|>"),
      id_of("<|content_model_end_sampling|>"),
  };
  backend.set_script(tool_seq);

  VellumServerConfig cfg;
  cfg.model_alias = "vellum-c8";
  cfg.max_slots = 8;
  cfg.max_ctx_per_slot = 4096;
  cfg.draft_max = 2;
  cfg.enable_dspark = true;
  cfg.enable_tool_grammar = true;

  VellumServer server(backend, tok, cfg);
  assert(server.start(err));

  // Fire 8 concurrent requests with required tool_choice to verify both:
  //   - Inkling NativeToolGrammarOwner parses & emits valid tool_calls
  //   - Concurrent C=8 requests batch together in multi-owner GPU frames
  const std::string tool_req =
      R"({"model":"vellum-c8","messages":[{"role":"user","content":"Weather in Tokyo?"}],)"
      R"("tools":[{"type":"function","function":{"name":"get_weather","description":"Get weather","parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}}],)"
      R"("tool_choice":"required","temperature":0,"max_tokens":32,"cache_prompt":false})";

  std::vector<std::thread> workers;
  std::atomic<int> passed{0};
  for (int i = 0; i < 8; ++i) {
    workers.emplace_back([&, i] {
      const auto r = server.handle_chat_json(tool_req, "scope-" + std::to_string(i));
      assert(!r.is_error && r.http_status == 200);
      assert(r.body.find("\"finish_reason\":\"tool_calls\"") != std::string::npos);
      assert(r.body.find("\"name\":\"get_weather\"") != std::string::npos);
      assert(r.body.find("Tokyo") != std::string::npos);
      passed.fetch_add(1, std::memory_order_relaxed);
    });
  }
  for (auto& w : workers) w.join();
  assert(passed.load() == 8);
  assert(backend.dspark_calls() > 0);
  assert(backend.commit_many_calls() > 0);

  server.stop();
}

void test_gpu_argmax_skip_d2h_and_constraint_fallback() {
  const auto tok = make_test_tokenizer();
  ScriptedVellumBackend backend(static_cast<int32_t>(tok.tokens.size()),
                                static_cast<int32_t>(tok.eos_id), /*vocab_pad=*/4);
  backend.set_gpu_argmax_mode(true);
  VellumHipInitOptions iopts{};
  iopts.max_slots = 4;
  iopts.max_ctx_per_slot = 4096;
  std::string err;
  assert(backend.init(iopts, err));

  const auto id_of = [&](const std::string& s) { return find_piece_id(tok, s); };
  const std::vector<int32_t> text_seq{
      id_of("<|message_model|>"),
      id_of("<|content_text|>"),
      id_of("Hello"),
      id_of(" world"),
      id_of("<|end_message|>"),
      id_of("<|content_model_end_sampling|>"),
  };
  backend.set_script(text_seq);

  VellumServerConfig cfg;
  cfg.model_alias = "vellum-argmax";
  cfg.max_slots = 4;
  cfg.max_ctx_per_slot = 4096;
  cfg.draft_max = 2;
  cfg.enable_dspark = true;
  cfg.enable_tool_grammar = true;

  VellumServer server(backend, tok, cfg);
  assert(server.start(err));

  // Pure greedy text generation: MUST use zero-copy GPU argmax (skip_logits_d2h) with 0 row fallbacks.
  const std::string req =
      R"({"model":"vellum-argmax","messages":[{"role":"user","content":"Hi"}],"temperature":0,"max_tokens":16,"cache_prompt":false})";
  const auto r = server.handle_chat_json(req, "argmax-scope");
  assert(!r.is_error && r.http_status == 200);
  assert(r.body.find("Hello world") != std::string::npos);
  assert(backend.skip_d2h_calls() > 0);
  assert(backend.commit_many_calls() > 0);
  assert(backend.read_logits_row_calls() == 0);

  // Required tool_choice when model tries to emit <|content_text|>: constraint masks argmax token,
  // triggering seamless read_logits_row() fallback instead of accepting the forbidden token!
  const std::string tool_req =
      R"({"model":"vellum-argmax","messages":[{"role":"user","content":"Weather?"}],)"
      R"("tools":[{"type":"function","function":{"name":"get_weather","description":"Get weather","parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}}],)"
      R"("tool_choice":"required","temperature":0,"max_tokens":8,"cache_prompt":false})";
  const auto r2 = server.handle_chat_json(tool_req, "argmax-fallback-scope");
  assert(!r2.is_error && r2.http_status == 200);
  assert(backend.read_logits_row_calls() > 0);

  server.stop();
}

void test_ink_prompt_reuse() {
  VellumMixedFrame f{};
  f.decode_owners = 1;
  std::array<int32_t,4> tokens{1,2,3,4};
  auto& span = f.decode[0];
  span = VellumDecodeSpan{0, 10, 4, tokens, true};
  span.prompt_reuse = span.is_tree = true;
  span.tree_parent = {-1,0,1,2};
  span.tree_pos = {10,11,12,13};
  span.tree_ancestry = {1,3,7,15};
  assert(f.validate(1));
  {
    auto pair = f;
    pair.decode_owners = 2;
    pair.decode[1] = span;
    assert(!pair.validate(2));
    pair.decode[1].slot = 1;
    assert(pair.validate(2));
    pair.decode[1].prompt_reuse = false;
    assert(!pair.validate(2));
    pair.decode[1].prompt_reuse = true;
    pair.decode[1].tree_parent[3] = 1;
    assert(!pair.validate(2));
    pair.decode[1].n_rows = 1;
    pair.decode[1].tokens = std::span<const int32_t>(tokens).first(1);
    assert(pair.validate(2));
    pair.decode[1].tree_ancestry[0] = 0;
    assert(!pair.validate(2));
    pair.decode[1].tree_ancestry[0] = 1;
    for (int i = 2; i < 4; ++i) {
      pair.decode[i] = span;
      pair.decode[i].slot = i;
      pair.decode_owners = i + 1;
      assert(pair.validate(4));
    }
    pair.decode_owners = 1;
    pair.decode[0] = pair.decode[1];
    assert(!pair.validate(4));
  }
  span.tree_parent[3] = 1;
  assert(!f.validate(1));
  span.tree_parent[3] = 2;
  span.tree_ancestry[3] = 11;
  assert(!f.validate(1));
  span.tree_ancestry[3] = 15;
  span.tree_pos[3] = 12;
  assert(!f.validate(1));
  const auto tok = make_test_tokenizer();
  ScriptedVellumBackend backend(tok.tokens.size(), tok.eos_id);
  backend.set_dspark_enabled(false);
  backend.set_looped(false);
  VellumHipInitOptions opts{};
  opts.max_slots = 1;
  opts.max_ctx_per_slot = 4096;
  std::string err;
  assert(backend.init(opts, err));
  const std::string source = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789";
  std::string target = source;
  target[23] = '!';
  std::vector<int32_t> script{find_piece_id(tok, "<|message_model|>"), find_piece_id(tok, "<|content_text|>")};
  script.insert(script.end(), target.begin(), target.end());
  script.push_back(find_piece_id(tok, "<|end_message|>"));
  script.push_back(find_piece_id(tok, "<|content_model_end_sampling|>"));
  backend.set_script(script);
  VellumServerConfig cfg;
  cfg.max_slots = 1;
  cfg.max_ctx_per_slot = 4096;
  cfg.enable_dspark = false;
  cfg.ink_prompt_reuse = true;
  VellumServer server(backend,tok,cfg);
  assert(server.start(err));
  auto ask = [&](std::string prompt) {
    return server.handle_chat_json("{\"messages\":[{\"role\":\"user\",\"content\":\"" + prompt +
        "\"}],\"temperature\":0,\"max_tokens\":64,\"cache_prompt\":false}");
  };
  const auto hit = ask(source);
  assert(hit.http_status == 200 && hit.body.find(target) != std::string::npos);
  assert(hit.body.find("\"reuse_accepted\":0") == std::string::npos);
  assert(backend.solospec_calls() == 0 && backend.solospec_tree_commits() > 0);
  const auto next = ask("unrelated");
  assert(next.http_status == 200 && next.body.find(target) != std::string::npos);
  assert(next.body.find("\"reuse_proposed\":0") != std::string::npos);
  server.stop();

  // Direct InkwellPromptIndex unit check: unique 6-gram cold start, cursor continuation
  // through repeated 8-grams, and local-window 4-gram re-sync after an in-place edit.
  {
    InkwellPromptIndex idx;
    // Prompt has unique prefix [10..15], repeated 8-gram [20..27] twice, then edit point 99, then [40..57].
    std::vector<int32_t> prompt = {10, 11, 12, 13, 14, 15, 20, 21, 22, 23, 24, 25, 26, 27, 99,
                                   40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57,
                                   20, 21, 22, 23, 24, 25, 26, 27, 80, 81, 82, 83};
    idx.reset(prompt);
    std::vector<int32_t> hist = prompt;
    // Cold start: unique 6-gram [10..15] locks on at generated=6, filling the full 16-row tile (15 proposals).
    hist.insert(hist.end(), {10, 11, 12, 13, 14, 15});
    kps::keel::solospec::VellumTreePlan plan{};
    assert(idx.tile_width() == 16);
    assert(idx.propose(prompt, hist, 64, plan) == 15);
    // Test explicit max_width=4 cap -> accept all 3 + bonus token 23 -> cursor continues straight
    // through the repeated 8-gram at full tile 16 (15 proposals)!
    int p1 = idx.propose(prompt, hist, 64, plan, 4);
    assert(p1 == 3 && plan.token_ids[1] == 20 && plan.token_ids[3] == 22);
    hist.insert(hist.end(), {20, 21, 22, 23});
    idx.settle(3, 3, static_cast<int>(hist.size() - prompt.size()));
    int p2 = idx.propose(prompt, hist, 64, plan);
    assert(p2 == 15 && plan.token_ids[1] == 24 && plan.token_ids[4] == 27 && plan.token_ids[5] == 99);
    // Partial accept of 4 (24..27 match, edit 99 -> 777), then 4 matching tokens [40..43] re-sync locally at tile 16!
    hist.insert(hist.end(), {24, 25, 26, 27, 777});
    idx.settle(4, 15, static_cast<int>(hist.size() - prompt.size()));
    hist.insert(hist.end(), {40, 41, 42, 43});
    int p3 = idx.propose(prompt, hist, 64, plan);
    assert(p3 == 15 && plan.token_ids[1] == 44 && plan.token_ids[7] == 50);
  }
}

void test_solospec_tree_carry_and_tool_grammar() {
  const auto tok = make_test_tokenizer();
  ScriptedVellumBackend backend(static_cast<int32_t>(tok.tokens.size()),
                                static_cast<int32_t>(tok.eos_id), /*vocab_pad=*/8);
  backend.set_dspark_enabled(false);
  backend.set_solospec_enabled(true);
  backend.set_solospec_decoy_branch(true);
  VellumHipInitOptions iopts{};
  iopts.max_slots = 4;
  iopts.max_ctx_per_slot = 4096;
  std::string err;
  assert(backend.init(iopts, err));

  const auto id_of = [&](const std::string& s) { return find_piece_id(tok, s); };
  // Multi-token text sequence with a mid-sequence draft override mismatch so prediction carry activates.
  const std::vector<int32_t> text_seq{
      id_of("<|message_model|>"),
      id_of("<|content_text|>"),
      id_of("Hello"),
      id_of(" world"),
      id_of("Hello"),
      id_of(" world"),
      id_of("<|end_message|>"),
      id_of("<|content_model_end_sampling|>"),
  };
  std::vector<int32_t> draft_seq = text_seq;
  draft_seq[2] = id_of("Thinking");  // Force early rejection with rejected suffix beneath cur_node so carry activates!
  backend.set_script(text_seq, draft_seq);

  VellumServerConfig cfg;
  cfg.model_alias = "vellum-solospec";
  cfg.max_slots = 4;
  cfg.max_ctx_per_slot = 4096;
  cfg.enable_dspark = false;
  cfg.enable_solospec = true;
  cfg.solospec_block = 8;
  cfg.solospec_verify_nodes = 8;
  cfg.solospec_carry_top_k = 4;
  cfg.solospec_tree_mode = true;
  cfg.enable_tool_grammar = true;

  VellumServer server(backend, tok, cfg);
  assert(server.start(err));

  // Verify /props advertises SoloSpec mode cleanly.
  const std::string props = server.props_json();
  assert(props.find("\"solospec_ready\":true") != std::string::npos);
  assert(props.find("\"solospec_block\":8") != std::string::npos);
  assert(props.find("\"solospec_verify\":8") != std::string::npos);

  // 1. Greedy SoloSpec tree verification: exact lossless output, non-chain branch compaction, and prediction carry.
  const std::string req =
      R"({"model":"vellum-solospec","messages":[{"role":"user","content":"Say hello twice"}],"temperature":0,"max_tokens":32,"cache_prompt":false})";
  const auto r = server.handle_chat_json(req, "ss-tree-scope");
  assert(!r.is_error && r.http_status == 200);
  assert(r.body.find("Hello worldHello world") != std::string::npos);
  assert(backend.solospec_calls() >= 2);
  assert(backend.solospec_tree_commits() >= 2);
  assert(backend.solospec_nonchain_compactions() >= 1);
  assert(backend.solospec_carry_seen() >= 1);
  assert(backend.solospec_max_carry_rows() >= 1);
  assert(backend.dspark_calls() == 0);

  const std::string cached =
      R"({"model":"vellum-solospec","messages":[{"role":"user","content":"Say hello twice"}],"temperature":0,"max_tokens":32})";
  for (bool cache : {false, true}) {
    const auto scope = cache ? "tree-keep" : "tree-drop";
    const int trees = backend.solospec_tree_commits();
    const int stop = backend.forward_calls() + (cache ? 3 : 2);
    const auto cut = server.handle_chat_json(cache ? cached : req, scope, [&] {
      return backend.forward_calls() >= stop;
    });
    assert(cut.http_status == 499);
    assert(backend.solospec_tree_commits() == trees + 1 && backend.last_tree_rows() == 1);
    const auto again = server.handle_chat_json(cached, scope);
    assert(again.http_status == 200 && again.body.find("Hello worldHello world") != std::string::npos);
    assert(again.body.find("\"cached_tokens\":") != std::string::npos);
    assert((again.body.find("\"cached_tokens\":0") == std::string::npos) == cache);
  }

  // 2. SoloSpec + Inkling NativeToolGrammar required tool_choice compatibility.
  const std::vector<int32_t> tool_seq{
      id_of("<|message_model|>"),
      id_of("<|content_invoke_tool_json|>"),
      id_of("{\"name\":\""),
      id_of("get_weather"),
      id_of("\",\"args\":{"),
      id_of("\"city\":\""),
      id_of("Tokyo"),
      id_of("\"}}"),
      id_of("<|end_message|>"),
      id_of("<|content_model_end_sampling|>"),
  };
  backend.set_script(tool_seq);
  const std::string tool_req =
      R"({"model":"vellum-solospec","messages":[{"role":"user","content":"Weather in Tokyo?"}],)"
      R"("tools":[{"type":"function","function":{"name":"get_weather","description":"Get weather","parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}}],)"
      R"("tool_choice":"required","temperature":0,"max_tokens":32,"cache_prompt":false})";
  const auto rt = server.handle_chat_json(tool_req, "ss-tool-scope");
  assert(!rt.is_error && rt.http_status == 200);
  assert(rt.body.find("\"finish_reason\":\"tool_calls\"") != std::string::npos);
  assert(rt.body.find("\"name\":\"get_weather\"") != std::string::npos);
  assert(rt.body.find("Tokyo") != std::string::npos);

  server.stop();
}

void test_solospec_adaptive_b4_skip_verify() {
  const auto tok = make_test_tokenizer();
  ScriptedVellumBackend backend(static_cast<int32_t>(tok.tokens.size()),
                                static_cast<int32_t>(tok.eos_id), /*vocab_pad=*/8);
  backend.set_looped(false);
  backend.set_dspark_enabled(false);
  backend.set_solospec_enabled(true);
  backend.set_solospec_weak_draft(true);
  VellumHipInitOptions iopts{};
  iopts.max_slots = 2;
  iopts.max_ctx_per_slot = 4096;
  std::string err;
  assert(backend.init(iopts, err));

  const auto id_of = [&](const std::string& s) { return find_piece_id(tok, s); };
  const std::vector<int32_t> text_seq{
      id_of("<|message_model|>"),
      id_of("<|content_text|>"),
      id_of("Hello"),
      id_of(" world"),
      id_of("Hello"),
      id_of(" world"),
      id_of("<|end_message|>"),
      id_of("<|content_model_end_sampling|>"),
  };
  backend.set_script(text_seq);

  VellumServerConfig cfg;
  cfg.model_alias = "vellum-solospec";
  cfg.max_slots = 2;
  cfg.max_ctx_per_slot = 4096;
  cfg.enable_dspark = false;
  cfg.enable_solospec = true;
  cfg.solospec_block = 4;
  cfg.solospec_verify_nodes = 4;
  cfg.solospec_tree_mode = true;
  cfg.adaptive_b4 = true;

  VellumServer server(backend, tok, cfg);
  assert(server.start(err));
  const std::string req =
      R"({"model":"vellum-solospec","messages":[{"role":"user","content":"Say hello twice"}],"temperature":0,"max_tokens":32,"cache_prompt":false})";
  const auto r = server.handle_chat_json(req, "ss-skip-verify-scope");
  assert(!r.is_error && r.http_status == 200);
  assert(r.body.find("Hello worldHello world") != std::string::npos);
  // Weak drafts (p1 ~ 0.10) should trigger N=1 skip-verify without ever launching a tree commit.
  assert(backend.solospec_calls() >= 1);
  assert(backend.solospec_tree_commits() == 0);
  server.stop();
}

}  // namespace

// A conversation outgrows the ring, is edited back, and ends short. Its next branch keeps rows the long turn wrote
// over: it must be read again from the first token. Only a model that is not looped can be cut back anywhere.
void test_a_page_remembers_what_its_ring_lost() {
  const auto tok = make_test_tokenizer();
  ScriptedVellumBackend backend(static_cast<int32_t>(tok.tokens.size()), static_cast<int32_t>(tok.eos_id));
  backend.set_dspark_enabled(false);
  backend.set_looped(false);
  constexpr int32_t kWindow = 64, kRing = 192;
  backend.set_swa(kWindow, kRing);
  VellumHipInitOptions opts{};
  opts.max_slots = 1;
  opts.max_ctx_per_slot = 4096;
  std::string err;
  assert(backend.init(opts, err));
  backend.set_script({find_piece_id(tok, "<|content_text|>"), find_piece_id(tok, "Hello"),
                      find_piece_id(tok, "<|end_message|>"), find_piece_id(tok, "<|content_model_end_sampling|>")});
  VellumServerConfig cfg;
  cfg.max_slots = 1;
  cfg.max_ctx_per_slot = 4096;
  cfg.enable_dspark = false;
  VellumServer server(backend, tok, cfg);
  assert(server.start(err));

  struct Read { int32_t prompt, cached; };
  const auto ask = [&](const std::string& prompt) {
    const auto r = server.handle_chat_json(
        R"({"messages":[{"role":"user","content":")" + prompt + R"("}],"temperature":0,"max_tokens":8})", "family");
    assert(r.http_status == 200);
    const auto number = [&](const std::string& key) {
      const auto at = r.body.find(key);
      assert(at != std::string::npos);
      return std::atoi(r.body.c_str() + at + key.size());
    };
    return Read{number("\"prompt_tokens\":"), number("\"cached_tokens\":")};
  };
  const auto a = [](int32_t n) { return std::string(static_cast<std::size_t>(n), 'a'); };
  const int32_t bare = ask("a").prompt - 1;  // one letter, one token
  assert(ask(a(20)).prompt == bare + 20);

  const Read grown = ask(a(300 - bare) + "z");
  const Read cut = ask(a(180 - bare) + "y");
  assert(grown.prompt > 180 + kRing - kWindow - 16 && cut.cached >= 180 - 1 && cut.prompt < kRing);
  // The opening is 80 tokens back at most, well inside what the length now would allow.
  const Read branch = ask(a(110 - bare) + "x");
  assert(cut.prompt + 8 - 110 <= kRing - kWindow);
  assert(branch.cached == 0);
  assert(ask(a(110 - bare) + "w").cached >= 110 - 1);  // read again, it is whole
  server.stop();
}

// Anyone can send the cache-namespace header, so one this server did not check neither joins two owners nor parts one.
void test_a_header_nobody_checked_names_no_owner() {
  const auto tok = make_test_tokenizer();
  ScriptedVellumBackend backend(static_cast<int32_t>(tok.tokens.size()), static_cast<int32_t>(tok.eos_id));
  backend.set_dspark_enabled(false);
  VellumHipInitOptions opts{};
  opts.max_slots = 4;
  opts.max_ctx_per_slot = 4096;
  std::string err;
  assert(backend.init(opts, err));
  backend.set_script({find_piece_id(tok, "<|content_text|>"), find_piece_id(tok, "Hello"),
                      find_piece_id(tok, "<|end_message|>"), find_piece_id(tok, "<|content_model_end_sampling|>")});
  VellumServerConfig cfg;
  cfg.max_slots = 4;
  cfg.max_ctx_per_slot = 4096;
  cfg.enable_dspark = false;
  VellumServer server(backend, tok, cfg);
  assert(server.start(err));
  const auto cached = [&](const std::string& header, const std::string& owner) {
    HttpRequest req;
    req.method = "POST";
    req.target = "/v1/chat/completions";
    req.body = R"({"messages":[{"role":"user","content":"Tell me about the river."}],"temperature":0,"max_tokens":8,"scope_key":")" + owner + "\"}";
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
}

// He is kept as long as the serve allows; his twins ask for half an hour. Neither a twin with the same opening nor one that
// goes on from all he said takes his page or its time, and when room is short, whose time runs out first goes first.
void test_a_page_given_less_time() {
  const auto tok = make_test_tokenizer();
  ScriptedVellumBackend backend(static_cast<int32_t>(tok.tokens.size()), static_cast<int32_t>(tok.eos_id));
  backend.set_dspark_enabled(false);
  VellumHipInitOptions opts{};
  opts.max_slots = 4;
  opts.max_ctx_per_slot = 4096;
  std::string err;
  assert(backend.init(opts, err));
  backend.set_script({find_piece_id(tok, "<|content_text|>"), find_piece_id(tok, "Hello"),
                      find_piece_id(tok, "<|end_message|>"), find_piece_id(tok, "<|content_model_end_sampling|>")});
  VellumServerConfig cfg;
  cfg.max_slots = 4;
  cfg.max_ctx_per_slot = 4096;
  cfg.enable_dspark = false;
  std::atomic<int64_t> passed{0};
  cfg.now = [&] { return std::chrono::steady_clock::now() + std::chrono::seconds(passed.load()); };
  VellumServer server(backend, tok, cfg);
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
}

// Her half hour runs out while she is already back and waits for the server to look: her page is still hers. One who comes
// after it has run out finds nothing, however late the server looks.
void test_a_page_waits_for_its_caller() {
  const auto tok = make_test_tokenizer();
  ScriptedVellumBackend backend(static_cast<int32_t>(tok.tokens.size()), static_cast<int32_t>(tok.eos_id));
  backend.set_dspark_enabled(false);
  VellumHipInitOptions opts{};
  opts.max_slots = 4;
  opts.max_ctx_per_slot = 4096;
  std::string err;
  assert(backend.init(opts, err));
  backend.set_script({find_piece_id(tok, "<|content_text|>"), find_piece_id(tok, "Hello"),
                      find_piece_id(tok, "<|end_message|>"), find_piece_id(tok, "<|content_model_end_sampling|>")});
  VellumServerConfig cfg;
  cfg.max_slots = 4;
  cfg.max_ctx_per_slot = 4096;
  cfg.enable_dspark = false;
  std::atomic<int64_t> passed{0};
  std::atomic<int> hold{0};  // 1: the next to ask for the time waits; 2: it does
  cfg.now = [&] {
    if (int one = 1; hold.compare_exchange_strong(one, 2)) {
      while (hold == 2) std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    return std::chrono::steady_clock::now() + std::chrono::seconds(passed.load());
  };

  VellumServer server(backend, tok, cfg);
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
}

// Short pages go first where room is needed, they are soon read again. But not before a long one whose time is nearer.
void test_less_time_goes_before_short(int32_t unnamed_s) {
  const auto tok = make_test_tokenizer();
  ScriptedVellumBackend backend(static_cast<int32_t>(tok.tokens.size()), static_cast<int32_t>(tok.eos_id));
  backend.set_dspark_enabled(false);
  VellumHipInitOptions opts{};
  opts.max_slots = 4;
  opts.max_ctx_per_slot = 4096;
  std::string err;
  assert(backend.init(opts, err));
  backend.set_script({find_piece_id(tok, "<|content_text|>"), find_piece_id(tok, "Hello"),
                      find_piece_id(tok, "<|end_message|>"), find_piece_id(tok, "<|content_model_end_sampling|>")});
  VellumServerConfig cfg;
  cfg.max_slots = 4;
  cfg.max_ctx_per_slot = 4096;
  cfg.slot_idle_default_s = unnamed_s;
  cfg.enable_dspark = false;

  VellumServer server(backend, tok, cfg);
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
}

// A page with more time is not shortened. But where the call gets its slot anyway, she need not read it all again.
void test_a_page_that_goes_anyway_is_gone_on_from() {
  const auto tok = make_test_tokenizer();
  ScriptedVellumBackend backend(static_cast<int32_t>(tok.tokens.size()), static_cast<int32_t>(tok.eos_id));
  backend.set_dspark_enabled(false);
  VellumHipInitOptions opts{};
  opts.max_slots = 1;
  opts.max_ctx_per_slot = 4096;
  std::string err;
  assert(backend.init(opts, err));
  backend.set_script({find_piece_id(tok, "<|content_text|>"), find_piece_id(tok, "Hello"),
                      find_piece_id(tok, "<|end_message|>"), find_piece_id(tok, "<|content_model_end_sampling|>")});
  VellumServerConfig cfg;
  cfg.max_slots = 1;
  cfg.max_ctx_per_slot = 4096;
  cfg.enable_dspark = false;

  VellumServer server(backend, tok, cfg);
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
}

int main() {
  test_a_page_given_less_time();
  test_a_page_waits_for_its_caller();
  for (const int32_t unnamed_s : {0, 1800}) test_less_time_goes_before_short(unnamed_s);
  test_a_page_that_goes_anyway_is_gone_on_from();
  test_a_header_nobody_checked_names_no_owner();
  test_a_page_remembers_what_its_ring_lost();
  test_ink_prompt_reuse();
  test_request_parsing();
  test_dspark_chat_and_sse_and_cache();
  test_inkling_tool_grammar_and_concurrent_batching();
  test_gpu_argmax_skip_d2h_and_constraint_fallback();
  test_solospec_tree_carry_and_tool_grammar();
  test_solospec_adaptive_b4_skip_verify();
  std::cout << "PASS annul_vellum_server_test\n";
  return 0;
}
