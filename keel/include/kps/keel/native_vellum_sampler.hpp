// SPDX-License-Identifier: Apache-2.0
// KPS Keel — Clean-Room Apache-2.0 Vellum CPU Sampler & Speculative Verifier.
// Implements temperature, top-k, top-p, compact grammar-first min-p (with AVX2
// fast path on x86-64), single-use reasoning-budget forced-close FSM, exact
// greedy verification, and Leviathan et al. (2023) speculative rejection &
// residual sampling. Zero external / borrowed sampler dependencies.
#pragma once

#include "kps/keel/native_inkling_tool.hpp"
#include "kps/keel/native_tool_constraint.hpp"

#include <algorithm>
#include <cmath>
#include <functional>
#include <cstdint>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#if defined(__AVX2__)
#include <immintrin.h>
#elif defined(__ARM_NEON) || defined(__aarch64__)
#include <arm_neon.h>
#endif

namespace kps::keel {

struct VellumProposalEntry {
  std::uint32_t token{0};
  float prob{0.0f};
};

struct VellumVerifyResult {
  std::uint32_t token{0};
  bool accepted{false};
};

struct VellumDry {
  float multiplier{0.0f};
  float base{1.75f};
  int32_t allowed{2};
  int32_t last_n{-1};
  std::vector<std::string> breakers{"\n", ":", "\"", "*"};
  bool enabled() const { return multiplier > 0 && last_n != 0; }
};

struct VellumSamplerParams {
  float temperature{0.0f};        // <= 0.0f selects exact greedy argmax
  std::int32_t top_k{0};          // <= 0 disables top-k truncation
  float top_p{1.0f};              // >= 1.0f disables nucleus truncation
  float min_p{0.0f};              // <= 0.0f disables min-p truncation
  std::uint64_t seed{0};          // deterministic PRNG seed
  bool grammar_first{true};       // apply active constraint bitmask before min-p/top-k/top-p
  bool min_p_before_temp{true};   // evaluate min-p ratio on raw logits before temperature scaling

  // Reasoning budget forced-close boundary (< 0 disables; 0 closes immediately
  // on entering thinking; > 0 allows N thinking tokens before forcing close).
  std::int32_t reasoning_budget_tokens{-1};
  std::vector<std::uint32_t> reasoning_start_tokens;   // e.g. {<|content_thinking|>}
  std::vector<std::uint32_t> reasoning_end_tokens;     // e.g. {<|end_message|>}
  std::vector<std::uint32_t> reasoning_forced_tokens;  // e.g. {<|end_message|>} or {<|end_message|>, <|content_text|>}
  bool reasoning_single_use{true};
  bool forbid_thinking_reentry{false};  // after closing first thinking block, mask start token
  VellumDry dry;
  std::function<std::string(uint32_t)> piece;
};

// Cross-platform deterministic PRNG (SplitMix64 + xoshiro256**), producing
// bit-identical 53-bit IEEE-754 uniform doubles in [0, 1) across all compilers
// and standard libraries.
class VellumDeterministicRng {
 public:
  explicit VellumDeterministicRng(std::uint64_t seed = 0) { reseed(seed); }

  void reseed(std::uint64_t seed) {
    std::uint64_t z = seed + 0x9e3779b97f4a7c15ULL;
    for (int i = 0; i < 4; ++i) {
      z += 0x9e3779b97f4a7c15ULL;
      std::uint64_t x = z;
      x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
      x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
      s_[i] = x ^ (x >> 31);
    }
  }

  std::uint64_t next_u64() {
    const std::uint64_t result = rotl(s_[1] * 5ULL, 7) * 9ULL;
    const std::uint64_t t = s_[1] << 17;
    s_[2] ^= s_[0];
    s_[3] ^= s_[1];
    s_[1] ^= s_[2];
    s_[0] ^= s_[3];
    s_[2] ^= t;
    s_[3] = rotl(s_[3], 45);
    return result;
  }

  // Exact 53-bit uniform double in [0.0, 1.0).
  double next_uniform() {
    return static_cast<double>(next_u64() >> 11) * (1.0 / 9007199254740992.0);
  }

 private:
  static std::uint64_t rotl(std::uint64_t x, int k) {
    return (x << k) | (x >> (64 - k));
  }
  std::uint64_t s_[4]{0, 0, 0, 0};
};

// 4-state single-use reasoning budget FSM.
// States:
//   Idle     -> watches generated tokens for reasoning_start_tokens
//   Counting -> allows up to budget tokens inside thinking, exits early on end_tokens
//   Forcing  -> forces reasoning_forced_tokens[0..k-1] deterministically
//   Done     -> single-use completed; optionally forbids re-entering start token
class VellumReasoningBudgetFsm {
 public:
  enum class State { Idle, Counting, Forcing, Done };

  VellumReasoningBudgetFsm() = default;

  explicit VellumReasoningBudgetFsm(const VellumSamplerParams& params)
      : budget_(params.reasoning_budget_tokens),
        start_seq_(params.reasoning_start_tokens),
        end_seq_(params.reasoning_end_tokens),
        forced_seq_(params.reasoning_forced_tokens),
        single_use_(params.reasoning_single_use),
        forbid_reentry_(params.forbid_thinking_reentry) {
    if (budget_ >= 0) {
      if (start_seq_.empty() || forced_seq_.empty()) {
        throw std::invalid_argument(
            "reasoning budget requires non-empty start and forced close sequences");
      }
      if (forbid_reentry_ && start_seq_.size() != 1) {
        throw std::invalid_argument(
            "forbid_thinking_reentry requires single-token reasoning_start_tokens");
      }
    }
  }

  bool enabled() const { return budget_ >= 0; }
  State state() const { return state_; }
  std::int32_t remaining() const { return remaining_; }

  // Returns the forced token ID if currently forcing close, else std::nullopt.
  std::optional<std::uint32_t> forced_token() const {
    if (budget_ < 0 || state_ != State::Forcing) return std::nullopt;
    if (forced_pos_ < forced_seq_.size()) return forced_seq_[forced_pos_];
    return std::nullopt;
  }

  // Returns a token ID to mask out (-inf) when thinking re-entry is forbidden.
  std::optional<std::uint32_t> forbidden_token() const {
    if (budget_ >= 0 && forbid_reentry_ && state_ == State::Done &&
        start_seq_.size() == 1) {
      return start_seq_.front();
    }
    return std::nullopt;
  }

  void accept(std::uint32_t id) {
    if (budget_ < 0) return;
    if (state_ == State::Done) return;

    if (state_ == State::Idle) {
      if (advance_match(start_seq_, id, &match_pos_)) {
        match_pos_ = 0;
        if (budget_ == 0) {
          state_ = State::Forcing;
          forced_pos_ = 0;
        } else {
          state_ = State::Counting;
          remaining_ = budget_;
        }
      }
      return;
    }

    if (state_ == State::Counting) {
      if (!end_seq_.empty() && advance_match(end_seq_, id, &match_pos_)) {
        match_pos_ = 0;
        state_ = single_use_ ? State::Done : State::Idle;
        return;
      }
      if (--remaining_ <= 0) {
        match_pos_ = 0;
        state_ = State::Forcing;
        forced_pos_ = 0;
      }
      return;
    }

    if (state_ == State::Forcing) {
      if (forced_pos_ < forced_seq_.size() && id == forced_seq_[forced_pos_]) {
        ++forced_pos_;
      } else {
        // External caller forced a different token; advance cleanly to avoid deadlock.
        ++forced_pos_;
      }
      if (forced_pos_ >= forced_seq_.size()) {
        forced_pos_ = 0;
        match_pos_ = 0;
        state_ = single_use_ ? State::Done : State::Idle;
      }
    }
  }

 private:
  static bool advance_match(const std::vector<std::uint32_t>& seq,
                            std::uint32_t id, std::size_t* pos) {
    if (seq.empty()) return false;
    if (id == seq[*pos]) {
      ++(*pos);
      if (*pos == seq.size()) {
        *pos = 0;
        return true;
      }
      return false;
    }
    *pos = (id == seq[0]) ? 1 : 0;
    return false;
  }

  std::int32_t budget_{-1};
  std::vector<std::uint32_t> start_seq_;
  std::vector<std::uint32_t> end_seq_;
  std::vector<std::uint32_t> forced_seq_;
  bool single_use_{true};
  bool forbid_reentry_{false};
  State state_{State::Idle};
  std::int32_t remaining_{0};
  std::size_t match_pos_{0};
  std::size_t forced_pos_{0};
};

// Clean-room Apache-2.0 CPU sampler & speculative verifier for Vellum.
class NativeVellumSampler {
 public:
  struct Candidate {
    std::uint32_t token{0};
    float logit{0.0f};
    double prob{0.0};
  };

  NativeVellumSampler(std::size_t vocab_size, VellumSamplerParams params,
                      NativeToolConstraint* constraint = nullptr)
      : vocab_size_(vocab_size),
        params_(std::move(params)),
        rng_(params_.seed),
        reasoning_(params_),
        constraint_(constraint) {
    if (vocab_size_ == 0 || vocab_size_ > UINT32_MAX) {
      throw std::invalid_argument("invalid sampler vocabulary size");
    }
    if (constraint_ && constraint_->vocabulary_size() != vocab_size_) {
      throw std::invalid_argument("constraint vocabulary size mismatch");
    }
    if (std::isnan(params_.temperature) || std::isnan(params_.top_p) ||
        std::isnan(params_.min_p)) {
      throw std::invalid_argument("NaN sampling parameter");
    }
    const auto& d = params_.dry;
    if (!std::isfinite(d.multiplier) || d.multiplier < 0 || !std::isfinite(d.base) ||
        d.base < 1 || d.allowed < 1 || d.last_n < -1) {
      throw std::invalid_argument("invalid DRY configuration");
    }
    compact_.reserve(256);
  }

  // Clone RNG, parameters, and reasoning-budget state (keeps non-owning constraint ptr).
  NativeVellumSampler clone() const { return NativeVellumSampler(*this); }

  std::size_t vocab_size() const { return vocab_size_; }
  const VellumSamplerParams& params() const { return params_; }
  const VellumReasoningBudgetFsm& reasoning_fsm() const { return reasoning_; }
  const std::vector<Candidate>& last_distribution() const { return compact_; }
  bool has_active_constraint() const noexcept {
    return constraint_ != nullptr && constraint_->is_active();
  }
  bool is_token_allowed_by_constraint(std::uint32_t id) const {
    return !has_active_constraint() || constraint_->is_token_allowed(id);
  }

  // Advance sampler state on an accepted token.
  // Prompt tokens should pass apply_constraints=false so they do not advance
  // the generated-turn reasoning budget or tool grammar FSM.
  bool accept(std::uint32_t token_id, bool apply_constraints = true) {
    if (token_id >= vocab_size_) return false;
    if (params_.dry.enabled()) remember(token_id);
    if (!apply_constraints) return true;
    reasoning_.accept(token_id);
    if (constraint_ && !constraint_->is_released()) {
      if (!constraint_->accept_token(token_id)) {
        constraint_->release("accept_mismatch");
      }
    }
    return true;
  }

  // Sample one token from a full vocabulary logit row.
  // Throws std::invalid_argument on null logits or vocab length mismatch.
  std::uint32_t sample_logits(const float* logits, std::size_t n_vocab) {
    validate_logits(logits, n_vocab);

    if (const auto forced = reasoning_.forced_token()) {
      const std::uint32_t id = *forced;
      if (id >= vocab_size_) {
        throw std::runtime_error("forced reasoning close token out of range");
      }
      compact_.clear();
      compact_.push_back(Candidate{id, logits[id], 1.0});
      return id;
    }

    logits = penalize_extensions(logits);
    const bool use_grammar = constraint_ && constraint_->is_active();
    const auto forbidden = reasoning_.forbidden_token();

    if (params_.temperature <= 0.0f) {
      return select_greedy_fast(logits, use_grammar, forbidden);
    }

    prepare_target_distribution(logits, use_grammar, forbidden);
    return draw_from_compact(rng_.next_uniform());
  }

  // Exact speculative verification of a single drafted token:
  //   - temp <= 0.0f: exact greedy verification (accepted iff argmax == draft_token).
  //   - temp >  0.0f: exact Leviathan et al. (2023) rejection sampling:
  //       accept with probability min(1, p(draft) / q(draft));
  //       on reject, sample from normalized residual max(0, p(x) - q(x)).
  VellumVerifyResult verify_draft(
      const float* logits, std::size_t n_vocab, std::uint32_t draft_token,
      const std::vector<VellumProposalEntry>& draft_q) {
    validate_logits(logits, n_vocab);
    if (draft_token >= vocab_size_) {
      throw std::invalid_argument("draft token out of vocabulary range");
    }

    // Reasoning-budget forced close overrides target distribution to a point mass.
    if (const auto forced = reasoning_.forced_token()) {
      const std::uint32_t id = *forced;
      if (id >= vocab_size_) {
        throw std::runtime_error("forced reasoning close token out of range");
      }
      compact_.clear();
      compact_.push_back(Candidate{id, logits[id], 1.0});
      return VellumVerifyResult{id, id == draft_token};
    }

    // Exact greedy verification: no RNG consumed, exact match against sample_logits.
    if (params_.temperature <= 0.0f) {
      const std::uint32_t target_id = sample_logits(logits, n_vocab);
      return VellumVerifyResult{target_id, target_id == draft_token};
    }

    // Build exact target distribution p in compact_ (identical to sample_logits).
    logits = penalize_extensions(logits);
    const bool use_grammar = constraint_ && constraint_->is_active();
    const auto forbidden = reasoning_.forbidden_token();
    prepare_target_distribution(logits, use_grammar, forbidden);

    // Build O(1) lookup when draft_q is large; linear scan when sparse (<= 64).
    std::unordered_map<std::uint32_t, double> q_map;
    if (draft_q.size() > 64) {
      q_map.reserve(draft_q.size() * 2);
      for (const auto& e : draft_q) {
        if (std::isfinite(e.prob) && e.prob > 0.0f) {
          q_map[e.token] = static_cast<double>(e.prob);
        }
      }
    }
    auto get_q = [&](std::uint32_t tok) -> double {
      if (!q_map.empty()) {
        const auto it = q_map.find(tok);
        return it != q_map.end() ? it->second : 0.0;
      }
      return lookup_q(draft_q, tok);
    };

    // Look up p(draft) and q(draft).
    double p_draft = 0.0;
    for (const auto& c : compact_) {
      if (c.token == draft_token) {
        p_draft = c.prob;
        break;
      }
    }
    const double q_draft = get_q(draft_token);

    // Acceptance probability alpha = min(1, p(d) / q(d)).
    double alpha = 0.0;
    if (p_draft > 0.0) {
      alpha = (q_draft <= 0.0) ? 1.0 : std::min(1.0, p_draft / q_draft);
    }

    const double u_accept = rng_.next_uniform();
    if (u_accept < alpha) {
      return VellumVerifyResult{draft_token, true};
    }

    // Rejected: build residual distribution r(x) = max(0, p(x) - q(x)) over supp(p).
    residual_.clear();
    residual_.reserve(compact_.size());
    double res_sum = 0.0;
    for (const auto& c : compact_) {
      const double qx = get_q(c.token);
      const double rx = c.prob - qx;
      if (rx > 0.0) {
        residual_.push_back(ResidualEntry{c.token, rx});
        res_sum += rx;
      }
    }

    const double u_resid = rng_.next_uniform();
    if (res_sum <= 0.0 || residual_.empty()) {
      // Degenerate numeric tie (p == q everywhere up to fp rounding): draw from p.
      return VellumVerifyResult{draw_from_compact(u_resid), false};
    }

    const double target = u_resid * res_sum;
    double cum = 0.0;
    std::uint32_t chosen = residual_.back().token;
    for (const auto& r : residual_) {
      cum += r.weight;
      if (target < cum) {
        chosen = r.token;
        break;
      }
    }
    return VellumVerifyResult{chosen, false};
  }

 private:
  // Per-request postings for suffix endpoints. A breaker ends a match, not
  // the search: repeated sentences in earlier segments still count.
  struct DryEntry { uint32_t id; int32_t previous; int32_t start; };
  std::vector<DryEntry> dry_history_;
  std::unordered_map<uint64_t, int32_t> dry_last_;
  std::string dry_tail_;
  std::vector<float> dry_logits_;

  void remember(uint32_t id) {
    const auto& d = params_.dry;
    const auto n = static_cast<int32_t>(dry_history_.size());
    int32_t start = n ? dry_history_.back().start : 0;
    if (params_.piece && !d.breakers.empty()) {
      dry_tail_ += params_.piece(id);
      size_t keep = 0;
      for (const auto& b : d.breakers) {
        if (b.empty()) continue;
        keep = std::max(keep, b.size() - 1);
        if (dry_tail_.find(b) != std::string::npos) {
          start = n + 1;
          dry_tail_.clear();
          break;
        }
      }
      if (dry_tail_.size() > keep) dry_tail_.erase(0, dry_tail_.size() - keep);
    }
    int32_t prev = -1;
    if (n - start + 1 >= std::min(2, d.allowed)) {
      uint64_t key = id;
      if (d.allowed >= 2) key |= uint64_t(dry_history_.back().id) << 32;
      auto& last = dry_last_[key];
      prev = last - 1;
      last = n + 1;
    }
    dry_history_.push_back({id, prev, start});
  }

  const float* penalize_extensions(const float* raw) {
    if (dry_history_.empty()) return raw;
    const auto& d = params_.dry;
    const auto end = static_cast<int32_t>(dry_history_.size()) - 1;
    const int32_t floor = d.last_n < 0 ? 0 : std::max(0, end + 1 - d.last_n);
    const int32_t suffix = end + 1 - std::max(floor, dry_history_.back().start);
    if (suffix < d.allowed) return raw;
    // A longer match cannot increase the penalty once it saturates.
    const auto cap = d.base == 1 ? d.allowed : static_cast<int32_t>(std::min<double>(
        suffix, d.allowed + std::ceil(std::log(1e6 / d.multiplier) / std::log(double(d.base)))));
    bool changed = false;
    for (int32_t i = dry_history_.back().previous; i >= floor; i = dry_history_[i].previous) {
      const auto& next = dry_history_[i + 1];
      if (next.start > i) continue;
      const int32_t limit = std::min(cap, i + 1 - std::max(floor, dry_history_[i].start));
      if (limit < d.allowed) continue;
      int32_t len = 1;
      while (len < limit && dry_history_[i-len].id == dry_history_[end-len].id) ++len;
      if (len < d.allowed) continue;
      if (!changed) {
        dry_logits_.assign(raw, raw + vocab_size_);
        changed = true;
      }
      const float penalty = static_cast<float>(std::min(1e6, d.multiplier * std::pow(double(d.base), len - d.allowed)));
      dry_logits_[next.id] = std::min(dry_logits_[next.id], raw[next.id] - penalty);
    }
    return changed ? dry_logits_.data() : raw;
  }

  struct ResidualEntry {
    std::uint32_t token{0};
    double weight{0.0};
  };

  static unsigned ctz32(std::uint32_t w) {
#if defined(__GNUC__) || defined(__clang__)
    return static_cast<unsigned>(__builtin_ctz(w));
#else
    unsigned idx = 0;
    while ((w & 1u) == 0u) {
      w >>= 1;
      ++idx;
    }
    return idx;
#endif
  }

  static bool bit_is_set(const std::vector<std::uint32_t>& words,
                         std::uint32_t id) {
    const std::size_t w = id / 32;
    return w < words.size() && ((words[w] & (1u << (id % 32))) != 0u);
  }

  static double lookup_q(const std::vector<VellumProposalEntry>& draft_q,
                         std::uint32_t token) {
    for (const auto& e : draft_q) {
      if (e.token == token) {
        return (std::isfinite(e.prob) && e.prob > 0.0f)
                   ? static_cast<double>(e.prob)
                   : 0.0;
      }
    }
    return 0.0;
  }

  void validate_logits(const float* logits, std::size_t n_vocab) const {
    if (!logits || n_vocab != vocab_size_) {
      throw std::invalid_argument("logit row size mismatch or null pointer");
    }
  }

  // Dense max-logit scan over [begin, end) skipping optional forbidden token.
  // Splits around `forbidden` so both sub-ranges run 4x-unrolled SIMD (AVX2 on
  // x86-64, NEON on ARM64) at memory-bandwidth speed with exact NaN/Inf safety.
  static void scan_max_range_noforbid(const float* logits, std::size_t begin,
                                      std::size_t end, float* best_logit,
                                      std::uint32_t* best_id, bool* found) {
    std::size_t i = begin;
#if defined(__AVX2__)
    __m256 vmax = _mm256_set1_ps(*best_logit);
    const std::size_t vec32_end = begin + ((end - begin) & ~std::size_t(31));
    for (; i < vec32_end; i += 32) {
      const __m256 c0 = _mm256_cmp_ps(_mm256_loadu_ps(logits + i), vmax, _CMP_GT_OQ);
      const __m256 c1 = _mm256_cmp_ps(_mm256_loadu_ps(logits + i + 8), vmax, _CMP_GT_OQ);
      const __m256 c2 = _mm256_cmp_ps(_mm256_loadu_ps(logits + i + 16), vmax, _CMP_GT_OQ);
      const __m256 c3 = _mm256_cmp_ps(_mm256_loadu_ps(logits + i + 24), vmax, _CMP_GT_OQ);
      const __m256 any = _mm256_or_ps(_mm256_or_ps(c0, c1), _mm256_or_ps(c2, c3));
      if (_mm256_movemask_ps(any) != 0) {
        for (std::size_t k = 0; k < 32; ++k) {
          const float val = logits[i + k];
          if (std::isfinite(val) && (!*found || val > *best_logit)) {
            *best_logit = val;
            *best_id = static_cast<std::uint32_t>(i + k);
            *found = true;
          }
        }
        vmax = _mm256_set1_ps(*best_logit);
      }
    }
#elif defined(__ARM_NEON) || defined(__aarch64__)
    float32x4_t vmax = vdupq_n_f32(*best_logit);
    const std::size_t vec16_end = begin + ((end - begin) & ~std::size_t(15));
    for (; i < vec16_end; i += 16) {
      const uint32x4_t c0 = vcgtq_f32(vld1q_f32(logits + i), vmax);
      const uint32x4_t c1 = vcgtq_f32(vld1q_f32(logits + i + 4), vmax);
      const uint32x4_t c2 = vcgtq_f32(vld1q_f32(logits + i + 8), vmax);
      const uint32x4_t c3 = vcgtq_f32(vld1q_f32(logits + i + 12), vmax);
      const uint32x4_t any = vorrq_u32(vorrq_u32(c0, c1), vorrq_u32(c2, c3));
      if (vmaxvq_u32(any) != 0u) {
        for (std::size_t k = 0; k < 16; ++k) {
          const float val = logits[i + k];
          if (std::isfinite(val) && (!*found || val > *best_logit)) {
            *best_logit = val;
            *best_id = static_cast<std::uint32_t>(i + k);
            *found = true;
          }
        }
        vmax = vdupq_n_f32(*best_logit);
      }
    }
#endif
    for (; i < end; ++i) {
      const float val = logits[i];
      if (std::isfinite(val) && (!*found || val > *best_logit)) {
        *best_logit = val;
        *best_id = static_cast<std::uint32_t>(i);
        *found = true;
      }
    }
  }

  static void scan_max_range(const float* logits, std::size_t begin,
                             std::size_t end,
                             std::optional<std::uint32_t> forbidden,
                             float* best_logit, std::uint32_t* best_id,
                             bool* found) {
    if (forbidden && *forbidden >= begin && *forbidden < end) {
      const std::size_t f = *forbidden;
      if (f > begin) {
        scan_max_range_noforbid(logits, begin, f, best_logit, best_id, found);
      }
      if (f + 1 < end) {
        scan_max_range_noforbid(logits, f + 1, end, best_logit, best_id, found);
      }
      return;
    }
    scan_max_range_noforbid(logits, begin, end, best_logit, best_id, found);
  }

  // Collect all finite tokens in [begin, end) with logit >= cutoff into compact_.
  void collect_above_cutoff_noforbid(const float* logits, std::size_t begin,
                                     std::size_t end, float cutoff) {
    std::size_t i = begin;
#if defined(__AVX2__)
    const __m256 vcut = _mm256_set1_ps(cutoff);
    const std::size_t vec32_end = begin + ((end - begin) & ~std::size_t(31));
    for (; i < vec32_end; i += 32) {
      const __m256 c0 = _mm256_cmp_ps(_mm256_loadu_ps(logits + i), vcut, _CMP_GE_OQ);
      const __m256 c1 = _mm256_cmp_ps(_mm256_loadu_ps(logits + i + 8), vcut, _CMP_GE_OQ);
      const __m256 c2 = _mm256_cmp_ps(_mm256_loadu_ps(logits + i + 16), vcut, _CMP_GE_OQ);
      const __m256 c3 = _mm256_cmp_ps(_mm256_loadu_ps(logits + i + 24), vcut, _CMP_GE_OQ);
      const __m256 any = _mm256_or_ps(_mm256_or_ps(c0, c1), _mm256_or_ps(c2, c3));
      if (_mm256_movemask_ps(any) != 0) {
        const std::array<int, 4> masks{_mm256_movemask_ps(c0), _mm256_movemask_ps(c1),
                                       _mm256_movemask_ps(c2), _mm256_movemask_ps(c3)};
        for (std::size_t g = 0; g < 4; ++g) {
          int mask = masks[g];
          while (mask != 0) {
            const unsigned lane = ctz32(static_cast<std::uint32_t>(mask));
            mask &= (mask - 1);
            const std::uint32_t id = static_cast<std::uint32_t>(i + g * 8 + lane);
            const float val = logits[id];
            if (std::isfinite(val)) {
              compact_.push_back(Candidate{id, val, 0.0});
            }
          }
        }
      }
    }
#elif defined(__ARM_NEON) || defined(__aarch64__)
    const float32x4_t vcut = vdupq_n_f32(cutoff);
    const std::size_t vec16_end = begin + ((end - begin) & ~std::size_t(15));
    for (; i < vec16_end; i += 16) {
      const uint32x4_t c0 = vcgeq_f32(vld1q_f32(logits + i), vcut);
      const uint32x4_t c1 = vcgeq_f32(vld1q_f32(logits + i + 4), vcut);
      const uint32x4_t c2 = vcgeq_f32(vld1q_f32(logits + i + 8), vcut);
      const uint32x4_t c3 = vcgeq_f32(vld1q_f32(logits + i + 12), vcut);
      const uint32x4_t any = vorrq_u32(vorrq_u32(c0, c1), vorrq_u32(c2, c3));
      if (vmaxvq_u32(any) != 0u) {
        for (std::size_t k = 0; k < 16; ++k) {
          const float val = logits[i + k];
          if (std::isfinite(val) && val >= cutoff) {
            compact_.push_back(Candidate{static_cast<std::uint32_t>(i + k), val, 0.0});
          }
        }
      }
    }
#endif
    for (; i < end; ++i) {
      const float val = logits[i];
      if (std::isfinite(val) && val >= cutoff) {
        compact_.push_back(Candidate{static_cast<std::uint32_t>(i), val, 0.0});
      }
    }
  }

  void collect_above_cutoff_range(const float* logits, std::size_t begin,
                                  std::size_t end, float cutoff,
                                  std::optional<std::uint32_t> forbidden) {
    if (forbidden && *forbidden >= begin && *forbidden < end) {
      const std::size_t f = *forbidden;
      if (f > begin) collect_above_cutoff_noforbid(logits, begin, f, cutoff);
      if (f + 1 < end) collect_above_cutoff_noforbid(logits, f + 1, end, cutoff);
      return;
    }
    collect_above_cutoff_noforbid(logits, begin, end, cutoff);
  }

  bool try_find_max(const float* logits,
                    const std::vector<std::uint32_t>* mask_words,
                    std::optional<std::uint32_t> forbidden, float* max_logit,
                    std::uint32_t* max_id) const {
    float best = -std::numeric_limits<float>::infinity();
    std::uint32_t best_id = 0;
    bool found = false;

    if (!mask_words) {
      scan_max_range(logits, 0, vocab_size_, forbidden, &best, &best_id,
                     &found);
    } else {
      const std::size_t n_words = mask_words->size();
      for (std::size_t w = 0; w < n_words; ++w) {
        std::uint32_t bits = (*mask_words)[w];
        if (bits == 0u) continue;
        const std::size_t base = w * 32;
        if (bits == 0xFFFFFFFFu && base + 32 <= vocab_size_) {
          scan_max_range(logits, base, base + 32, forbidden, &best, &best_id,
                         &found);
          continue;
        }
        while (bits != 0u) {
          const unsigned bit = ctz32(bits);
          bits &= (bits - 1u);
          const std::size_t id = base + bit;
          if (id >= vocab_size_) break;
          if (forbidden && id == *forbidden) continue;
          const float val = logits[id];
          if (std::isfinite(val) && (!found || val > best)) {
            best = val;
            best_id = static_cast<std::uint32_t>(id);
            found = true;
          }
        }
      }
    }

    if (!found) return false;
    *max_logit = best;
    *max_id = best_id;
    return true;
  }

  void find_max(const float* logits,
                const std::vector<std::uint32_t>* mask_words,
                std::optional<std::uint32_t> forbidden, float* max_logit,
                std::uint32_t* max_id) const {
    if (!try_find_max(logits, mask_words, forbidden, max_logit, max_id)) {
      throw std::runtime_error("no finite legal token available for sampling");
    }
  }

  std::uint32_t select_greedy(const float* logits,
                              const std::vector<std::uint32_t>* mask_words,
                              std::optional<std::uint32_t> forbidden) {
    float max_logit = 0.0f;
    std::uint32_t max_id = 0;
    find_max(logits, mask_words, forbidden, &max_logit, &max_id);
    compact_.clear();
    compact_.push_back(Candidate{max_id, max_logit, 1.0});
    return max_id;
  }

  // Collect all finite grammar-legal tokens in [begin, end) with lo <= logit < hi.
  void collect_band_legal_noforbid(const float* logits, std::size_t begin,
                                   std::size_t end, float lo, float hi) {
    std::size_t i = begin;
#if defined(__AVX2__)
    const __m256 vlo = _mm256_set1_ps(lo);
    const __m256 vhi = _mm256_set1_ps(hi);
    const std::size_t vec32_end = begin + ((end - begin) & ~std::size_t(31));
    for (; i < vec32_end; i += 32) {
      const __m256 v0 = _mm256_loadu_ps(logits + i);
      const __m256 v1 = _mm256_loadu_ps(logits + i + 8);
      const __m256 v2 = _mm256_loadu_ps(logits + i + 16);
      const __m256 v3 = _mm256_loadu_ps(logits + i + 24);
      const __m256 m0 = _mm256_and_ps(_mm256_cmp_ps(v0, vlo, _CMP_GE_OQ), _mm256_cmp_ps(v0, vhi, _CMP_LT_OQ));
      const __m256 m1 = _mm256_and_ps(_mm256_cmp_ps(v1, vlo, _CMP_GE_OQ), _mm256_cmp_ps(v1, vhi, _CMP_LT_OQ));
      const __m256 m2 = _mm256_and_ps(_mm256_cmp_ps(v2, vlo, _CMP_GE_OQ), _mm256_cmp_ps(v2, vhi, _CMP_LT_OQ));
      const __m256 m3 = _mm256_and_ps(_mm256_cmp_ps(v3, vlo, _CMP_GE_OQ), _mm256_cmp_ps(v3, vhi, _CMP_LT_OQ));
      const __m256 any = _mm256_or_ps(_mm256_or_ps(m0, m1), _mm256_or_ps(m2, m3));
      if (_mm256_movemask_ps(any) != 0) {
        const std::array<int, 4> masks{_mm256_movemask_ps(m0), _mm256_movemask_ps(m1),
                                       _mm256_movemask_ps(m2), _mm256_movemask_ps(m3)};
        for (std::size_t g = 0; g < 4; ++g) {
          int mask = masks[g];
          while (mask != 0) {
            const unsigned lane = ctz32(static_cast<std::uint32_t>(mask));
            mask &= (mask - 1);
            const std::uint32_t id = static_cast<std::uint32_t>(i + g * 8 + lane);
            const float val = logits[id];
            if (std::isfinite(val) && constraint_->is_token_allowed(id)) {
              compact_.push_back(Candidate{id, val, 0.0});
            }
          }
        }
      }
    }
#elif defined(__ARM_NEON) || defined(__aarch64__)
    const float32x4_t vlo = vdupq_n_f32(lo);
    const float32x4_t vhi = vdupq_n_f32(hi);
    const std::size_t vec16_end = begin + ((end - begin) & ~std::size_t(15));
    for (; i < vec16_end; i += 16) {
      const float32x4_t v0 = vld1q_f32(logits + i);
      const float32x4_t v1 = vld1q_f32(logits + i + 4);
      const float32x4_t v2 = vld1q_f32(logits + i + 8);
      const float32x4_t v3 = vld1q_f32(logits + i + 12);
      const uint32x4_t m0 = vandq_u32(vcgeq_f32(v0, vlo), vcltq_f32(v0, vhi));
      const uint32x4_t m1 = vandq_u32(vcgeq_f32(v1, vlo), vcltq_f32(v1, vhi));
      const uint32x4_t m2 = vandq_u32(vcgeq_f32(v2, vlo), vcltq_f32(v2, vhi));
      const uint32x4_t m3 = vandq_u32(vcgeq_f32(v3, vlo), vcltq_f32(v3, vhi));
      const uint32x4_t any = vorrq_u32(vorrq_u32(m0, m1), vorrq_u32(m2, m3));
      if (vmaxvq_u32(any) != 0u) {
        for (std::size_t k = 0; k < 16; ++k) {
          const float val = logits[i + k];
          if (std::isfinite(val) && val >= lo && val < hi &&
              constraint_->is_token_allowed(static_cast<std::uint32_t>(i + k))) {
            compact_.push_back(Candidate{static_cast<std::uint32_t>(i + k), val, 0.0});
          }
        }
      }
    }
#endif
    for (; i < end; ++i) {
      const float val = logits[i];
      if (std::isfinite(val) && val >= lo && val < hi &&
          constraint_->is_token_allowed(static_cast<std::uint32_t>(i))) {
        compact_.push_back(Candidate{static_cast<std::uint32_t>(i), val, 0.0});
      }
    }
  }

  void collect_band_legal_range(const float* logits, std::size_t begin,
                                std::size_t end, float lo, float hi,
                                std::optional<std::uint32_t> forbidden) {
    if (forbidden && *forbidden >= begin && *forbidden < end) {
      const std::size_t f = *forbidden;
      if (f > begin) collect_band_legal_noforbid(logits, begin, f, lo, hi);
      if (f + 1 < end) collect_band_legal_noforbid(logits, f + 1, end, lo, hi);
      return;
    }
    collect_band_legal_noforbid(logits, begin, end, lo, hi);
  }

  std::uint32_t select_greedy_fast(const float* logits, bool use_grammar,
                                   std::optional<std::uint32_t> forbidden) {
    float u_max = 0.0f;
    std::uint32_t u_id = 0;
    find_max(logits, nullptr, forbidden, &u_max, &u_id);
    if (!use_grammar || constraint_->is_token_allowed(u_id)) {
      compact_.clear();
      compact_.push_back(Candidate{u_id, u_max, 1.0});
      return u_id;
    }
    constraint_->record_mask_fire();
    const auto mask_words = constraint_->allowed_words();
    float g_max = 0.0f;
    std::uint32_t g_id = 0;
    if (!try_find_max(logits, &mask_words, forbidden, &g_max, &g_id)) {
      // Hard dead-end safety net: release grammar and continue unconstrained.
      constraint_->release("zero_legal_tokens_greedy");
      compact_.clear();
      compact_.push_back(Candidate{u_id, u_max, 1.0});
      return u_id;
    }
    compact_.clear();
    compact_.push_back(Candidate{g_id, g_max, 1.0});
    return g_id;
  }

  void prepare_target_distribution(const float* logits, bool use_grammar,
                                   std::optional<std::uint32_t> forbidden) {
    if (!use_grammar) {
      build_distribution(logits, nullptr, forbidden);
      return;
    }
    if (params_.grammar_first) {
      // Exact lazy grammar-first path for ALL temp > 0 (both min_p > 0 and min_p == 0!):
      //   - Fast-body phases (thinking / prose) ALWAYS filter O(1) without bitmask scans.
      //   - Structural/Args phases filter compact_ directly whenever the unconstrained
      //     candidate band is compact (<= 4096 tokens), avoiding any 200K mask build.
      //   - Otherwise falls back to the cached allowed_words() bitset, with a hard
      //     dead-end safety net that releases the constraint if 0 legal tokens exist.
      float u_max = 0.0f;
      std::uint32_t u_id = 0;
      find_max(logits, nullptr, forbidden, &u_max, &u_id);

      const bool fast_body = constraint_->is_fast_body_phase();
      const bool use_min_p = params_.min_p > 0.0f;
      const float scale =
          params_.min_p_before_temp ? 1.0f : params_.temperature;
      const float margin =
          (params_.top_p > 0.0f && params_.top_p < 0.9999f) ? 24.0f : 28.0f;

      const bool use_tail_cutoff = !use_min_p && (params_.temperature > 0.0f);
      const bool has_cutoff = use_min_p || use_tail_cutoff;
      bool mask_fire_recorded = false;
      if (has_cutoff || fast_body) {
        float tau0 = -std::numeric_limits<float>::infinity();
        if (use_min_p) {
          tau0 = (params_.min_p >= 1.0f)
                     ? u_max
                     : (u_max + scale * std::log(params_.min_p));
        } else if (use_tail_cutoff) {
          tau0 = u_max - margin * params_.temperature;
        }
        compact_.clear();
        collect_above_cutoff_range(logits, 0, vocab_size_, tau0, forbidden);

        if (fast_body || compact_.size() <= 4096) {
          const bool u_allowed = constraint_->is_token_allowed(u_id);
          if (!u_allowed) {
            constraint_->record_mask_fire();
            mask_fire_recorded = true;
          }
          std::size_t kept = 0;
          float legal_max = -std::numeric_limits<float>::infinity();
          std::uint32_t legal_max_id = 0;
          for (std::size_t i = 0; i < compact_.size(); ++i) {
            const auto c = compact_[i];
            if (constraint_->is_token_allowed(c.token)) {
              compact_[kept++] = c;
              if (kept == 1 || c.logit > legal_max ||
                  (c.logit == legal_max && c.token < legal_max_id)) {
                legal_max = c.logit;
                legal_max_id = c.token;
              }
            }
          }
          compact_.resize(kept);
          const bool top_k_satisfied =
              (params_.top_k <= 0) || use_min_p ||
              (kept >= static_cast<std::size_t>(params_.top_k));
          if (kept > 0 && top_k_satisfied) {
            if (has_cutoff && (params_.top_k <= 0 || use_min_p)) {
              const float tau_legal = use_min_p
                  ? ((params_.min_p >= 1.0f)
                         ? legal_max
                         : (legal_max + scale * std::log(params_.min_p)))
                  : (legal_max - margin * params_.temperature);
              if (tau_legal < tau0) {
                collect_band_legal_range(logits, 0, vocab_size_, tau_legal, tau0,
                                         forbidden);
              }
            }
            finalize_compact_distribution(legal_max, legal_max_id);
            return;
          }
        }
      }

      if (!mask_fire_recorded && !constraint_->is_token_allowed(u_id)) {
        constraint_->record_mask_fire();
      }
      const auto mask_words = constraint_->allowed_words();
      if (!try_build_distribution(logits, &mask_words, forbidden)) {
        // Hard dead-end safety net: release grammar and continue unconstrained.
        constraint_->release("zero_legal_tokens");
        build_distribution(logits, nullptr, forbidden);
      }
      return;
    }

    // Grammar-after-filter retry: filter compact_ directly via is_token_allowed.
    build_distribution(logits, nullptr, forbidden);
    std::size_t kept = 0;
    const std::size_t raw_candidates = compact_.size();
    double sum = 0.0;
    for (std::size_t i = 0; i < compact_.size(); ++i) {
      if (constraint_->is_token_allowed(compact_[i].token)) {
        compact_[kept++] = compact_[i];
        sum += compact_[i].prob;
      }
    }
    if (kept < raw_candidates) {
      constraint_->record_mask_fire();
    }
    if (kept > 0 && sum > 0.0) {
      compact_.resize(kept);
      const double inv = 1.0 / sum;
      for (auto& c : compact_) c.prob *= inv;
    } else {
      const auto mask_words = constraint_->allowed_words();
      if (!try_build_distribution(logits, &mask_words, forbidden)) {
        constraint_->release("zero_legal_tokens");
        build_distribution(logits, nullptr, forbidden);
      }
    }
  }

  void finalize_compact_distribution(float max_logit, std::uint32_t max_id) {
    if (compact_.empty()) {
      compact_.push_back(Candidate{max_id, max_logit, 1.0});
      return;
    }

    auto desc = [](const Candidate& a, const Candidate& b) {
      if (a.logit != b.logit) return a.logit > b.logit;
      return a.token < b.token;
    };

    const bool need_top_p = (params_.top_p > 0.0f && params_.top_p < 1.0f && compact_.size() > 1);
    const bool need_top_k = (params_.top_k > 0 && static_cast<std::size_t>(params_.top_k) < compact_.size());

    // Apply top_k truncation before full sort when candidate set is larger than k.
    if (need_top_k) {
      const std::size_t k = static_cast<std::size_t>(params_.top_k);
      std::nth_element(compact_.begin(),
                       compact_.begin() + static_cast<std::ptrdiff_t>(k),
                       compact_.end(), desc);
      compact_.resize(k);
    }

    // Skip expensive O(V log V) full sort when top_p == 1.0 and candidate set is large
    // (small sets <= 1024 stay sorted for deterministic tests & introspection).
    if (need_top_p || need_top_k || compact_.size() <= 1024) {
      std::sort(compact_.begin(), compact_.end(), desc);
    }

    // Numerically stable softmax with temperature scaling.
    const double inv_temp = 1.0 / static_cast<double>(params_.temperature);
    const double top_logit = static_cast<double>(max_logit);
    double sum = 0.0;
    for (auto& c : compact_) {
      c.prob = std::exp((static_cast<double>(c.logit) - top_logit) * inv_temp);
      sum += c.prob;
    }
    const double inv_sum = (sum > 0.0) ? (1.0 / sum) : 0.0;
    for (auto& c : compact_) c.prob *= inv_sum;

    // Apply top_p nucleus truncation (always preserving at least 1 candidate).
    if (need_top_p) {
      double cum = 0.0;
      std::size_t keep = compact_.size();
      for (std::size_t i = 0; i < compact_.size(); ++i) {
        cum += compact_[i].prob;
        if (cum >= static_cast<double>(params_.top_p)) {
          keep = i + 1;
          break;
        }
      }
      if (keep < compact_.size()) {
        compact_.resize(keep);
        double renorm = 0.0;
        for (const auto& c : compact_) renorm += c.prob;
        if (renorm > 0.0) {
          const double inv_renorm = 1.0 / renorm;
          for (auto& c : compact_) c.prob *= inv_renorm;
        }
      }
    }
  }

  bool try_build_distribution(const float* logits,
                              const std::vector<std::uint32_t>* mask_words,
                              std::optional<std::uint32_t> forbidden) {
    float max_logit = 0.0f;
    std::uint32_t max_id = 0;
    if (!try_find_max(logits, mask_words, forbidden, &max_logit, &max_id)) {
      return false;
    }

    compact_.clear();
    const bool use_min_p = params_.min_p > 0.0f;
    // Exact logit-space cutoff for min_p:
    //   p_i / p_max = exp((z_i - z_max) / scale) >= min_p
    //   <=> z_i >= z_max + scale * log(min_p).
    float cutoff = -std::numeric_limits<float>::infinity();
    bool top_k_tail_cutoff = false;
    if (use_min_p) {
      if (params_.min_p >= 1.0f) {
        cutoff = max_logit;
      } else {
        const float scale =
            params_.min_p_before_temp ? 1.0f : params_.temperature;
        cutoff = max_logit + scale * std::log(params_.min_p);
      }
    } else if (params_.temperature > 0.0f) {
      // Prune negligible-mass tail before sorting/exp over 200K vocab:
      // exp(-28) ~= 6.9e-13 (below float32 precision).
      cutoff = max_logit - 28.0f * params_.temperature;
      top_k_tail_cutoff = (params_.top_k > 0);
    }

    auto collect_all = [&](float c_thresh) {
      compact_.clear();
      if (!mask_words) {
        collect_above_cutoff_range(logits, 0, vocab_size_, c_thresh, forbidden);
      } else {
        const std::size_t n_words = mask_words->size();
        for (std::size_t w = 0; w < n_words; ++w) {
          std::uint32_t bits = (*mask_words)[w];
          if (bits == 0u) continue;
          const std::size_t base = w * 32;
          if (bits == 0xFFFFFFFFu && base + 32 <= vocab_size_) {
            collect_above_cutoff_range(logits, base, base + 32, c_thresh,
                                       forbidden);
            continue;
          }
          while (bits != 0u) {
            const unsigned bit = ctz32(bits);
            bits &= (bits - 1u);
            const std::size_t id = base + bit;
            if (id >= vocab_size_) break;
            if (forbidden && id == *forbidden) continue;
            const float val = logits[id];
            if (std::isfinite(val) && val >= c_thresh) {
              compact_.push_back(
                  Candidate{static_cast<std::uint32_t>(id), val, 0.0});
            }
          }
        }
      }
    };

    collect_all(cutoff);
    // When top_p < 0.9999 and >= 1 token survived above max_logit - 28*T, surviving
    // tokens already carry > (1 - 1e-10) > top_p of probability mass, so tail tokens
    // with exp(-28) ~= 6.9e-13 can never enter the top_p nucleus. When top_p >= 0.9999,
    // use a tiny O(K) min-heap scan instead of copying all 200K tokens.
    const bool nucleus_active = (params_.top_p > 0.0f && params_.top_p < 0.9999f);
    if (top_k_tail_cutoff &&
        compact_.size() < static_cast<std::size_t>(params_.top_k) &&
        !(nucleus_active && !compact_.empty())) {
      const std::size_t k = static_cast<std::size_t>(params_.top_k);
      if (!mask_words && k <= 256u) {
        compact_.clear();
        auto worse = [](const Candidate& a, const Candidate& b) {
          return (a.logit != b.logit) ? (a.logit > b.logit) : (a.token < b.token);
        };
        for (std::size_t i = 0; i < vocab_size_; ++i) {
          if (forbidden && i == *forbidden) continue;
          const float val = logits[i];
          if (!std::isfinite(val)) continue;
          const std::uint32_t id = static_cast<std::uint32_t>(i);
          if (compact_.size() < k) {
            compact_.push_back(Candidate{id, val, 0.0});
            if (compact_.size() == k) {
              std::make_heap(compact_.begin(), compact_.end(), worse);
            }
          } else {
            const auto& top = compact_.front();
            if (val > top.logit || (val == top.logit && id < top.token)) {
              std::pop_heap(compact_.begin(), compact_.end(), worse);
              compact_.back() = Candidate{id, val, 0.0};
              std::push_heap(compact_.begin(), compact_.end(), worse);
            }
          }
        }
      } else {
        collect_all(-std::numeric_limits<float>::infinity());
      }
    }

    finalize_compact_distribution(max_logit, max_id);
    return true;
  }

  void build_distribution(const float* logits,
                          const std::vector<std::uint32_t>* mask_words,
                          std::optional<std::uint32_t> forbidden) {
    if (!try_build_distribution(logits, mask_words, forbidden)) {
      throw std::runtime_error("no finite legal token available for sampling");
    }
  }

  std::uint32_t draw_from_compact(double u) const {
    double cum = 0.0;
    for (const auto& c : compact_) {
      cum += c.prob;
      if (u < cum) return c.token;
    }
    return compact_.back().token;
  }

  std::size_t vocab_size_{0};
  VellumSamplerParams params_;
  VellumDeterministicRng rng_;
  VellumReasoningBudgetFsm reasoning_;
  NativeToolConstraint* constraint_{nullptr};
  std::vector<Candidate> compact_;
  std::vector<ResidualEntry> residual_;
};

}  // namespace kps::keel
