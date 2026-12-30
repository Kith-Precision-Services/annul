// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// Clean-room Apache-2.0 Dory 2.0 Multimodal Special Tokens, Untrusted Delimiter
// Sanitization, Encoder-Aware Media LRU Cache, and Epoch-Fenced Prefix Cache:
//   - Reuses kps::keel::gemma4::{MediaKind, MediaSpanRecord, MediaInsertionItem,
//     MultimodalSequence, ScopeAuthContext, MediaEmbeddingLruCache,
//     split_prompt_media_placeholders, build_multimodal_sequence,
//     is_inside_media_span, hmac_sha256, constant_time_equal_32}.
//   - Dory 2.0 pinned special tokens:
//       bos=1, <|im_start|>=10, <|im_end|>=eos=pad=11, <think>=12, </think>=13,
//       boi=18, eoi=19, image=20, boa=21, eoa=22, audio=23, video=24.
//   - Placeholder masking invariant: soft-token indices mask to pad=11u; neither
//     GPU engines nor host FP32 oracle read embed_tokens[token_ids[t]] on soft spans.
//   - Epoch-fenced Dory2MmPrefixCache:
//     Dory2AqlEngine::snapshot_slot / rewind_slot copy ONLY GDP state (49.2 MiB)
//     and sl.pos, NOT full-attention KV cache rows (layers 5, 12, 19, 26, 33, 42).
//     Writing at write_pos < entry.sealed_len overwrites full-attention KV rows in-place,
//     so reset_slot or any write at write_pos < sealed_len MUST increment slot_epoch
//     and invalidate stale entries. Cross-request rewind requires matching
//     (slot_id, slot_epoch) and intact prefix [0..lcp).

#pragma once

#include "kps/keel/dory2_arch.hpp"
#include "kps/keel/gemma4_media_ingest.hpp"
#include "kps/keel/gemma4_mm_cache.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <cstring>
#include <list>
#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace kps::keel::dory2 {

// ---------------------------------------------------------------------------
// 1. Reuse Gemma-4 Multimodal Primitives (Zero Duplicate Logic)
// ---------------------------------------------------------------------------

using gemma4::MediaKind;
using gemma4::MediaSpanRecord;
using gemma4::MediaInsertionItem;
using gemma4::MultimodalSequence;
using gemma4::ScopeAuthContext;
using gemma4::MediaEmbeddingLruCache;
using gemma4::split_prompt_media_placeholders;
using gemma4::build_multimodal_sequence;
using gemma4::is_inside_media_span;
using gemma4::hmac_sha256;
using gemma4::constant_time_equal_32;

// ---------------------------------------------------------------------------
// 2. Dory 2.0 Special Token Table (nvidia-d6a003a vocab=131072)
// ---------------------------------------------------------------------------

inline constexpr uint32_t kDory2UnkTokenId = 0u;
inline constexpr uint32_t kDory2BosTokenId = 1u;
inline constexpr uint32_t kDory2ImStartTokenId = 10u;
inline constexpr uint32_t kDory2EosTokenId = 11u;
inline constexpr uint32_t kDory2PadTokenId = 11u;
inline constexpr uint32_t kDory2ThinkStartTokenId = 12u;
inline constexpr uint32_t kDory2ThinkEndTokenId = 13u;
inline constexpr uint32_t kDory2BoiTokenId = 18u;
inline constexpr uint32_t kDory2EoiTokenId = 19u;
inline constexpr uint32_t kDory2ImageTokenId = 20u;
inline constexpr uint32_t kDory2BoaTokenId = 21u;
inline constexpr uint32_t kDory2EoaTokenId = 22u;
inline constexpr uint32_t kDory2AudioTokenId = 23u;
inline constexpr uint32_t kDory2VideoTokenId = 24u;

[[nodiscard]] inline constexpr gemma4::Gemma4SpecialTokens dory2_special_tokens() noexcept {
  gemma4::Gemma4SpecialTokens t{};
  t.pad_token_id = kDory2PadTokenId;
  t.eos_token_id = kDory2EosTokenId;
  t.bos_token_id = kDory2BosTokenId;
  t.unk_token_id = kDory2UnkTokenId;
  t.boi_token_id = kDory2BoiTokenId;
  t.boa_token_id = kDory2BoaTokenId;
  t.image_token_id = kDory2ImageTokenId;
  t.audio_token_id = kDory2AudioTokenId;
  t.eoi_token_id = kDory2EoiTokenId;
  t.eoa_token_id = kDory2EoaTokenId;
  t.video_token_id = kDory2VideoTokenId;
  return t;
}

[[nodiscard]] inline std::array<uint8_t, 32> hex_to_sha256_bytes(std::string_view hex) noexcept {
  std::array<uint8_t, 32> out{};
  if (hex.size() < 64u) return out;
  auto nib = [](char c) noexcept -> uint8_t {
    if (c >= '0' && c <= '9') return static_cast<uint8_t>(c - '0');
    if (c >= 'a' && c <= 'f') return static_cast<uint8_t>(c - 'a' + 10);
    if (c >= 'A' && c <= 'F') return static_cast<uint8_t>(c - 'A' + 10);
    return 0u;
  };
  for (size_t i = 0; i < 32u; ++i) {
    out[i] = static_cast<uint8_t>((nib(hex[i * 2u]) << 4u) | nib(hex[i * 2u + 1u]));
  }
  return out;
}

// ---------------------------------------------------------------------------
// 3. Untrusted Text Sanitization (PDF page text + AST audio tags)
// ---------------------------------------------------------------------------

[[nodiscard]] inline constexpr bool is_dory2_reserved_mm_token(uint32_t tid) noexcept {
  return tid >= kDory2BoiTokenId && tid <= kDory2VideoTokenId;
}

// Neutralizes any `<SPECIAL_N>` control token spelling (e.g. `<SPECIAL_18>`..`<SPECIAL_255>`)
// so raw prompt strings can never forge Dory 2.0 multimodal boundary/placeholder IDs.
[[nodiscard]] inline std::string sanitize_dory2_special_number_tags(std::string_view input) {
  std::string out;
  out.reserve(input.size());
  static constexpr std::string_view kPfx = "<SPECIAL_";
  size_t pos = 0u;
  while (pos < input.size()) {
    const size_t p = input.find(kPfx, pos);
    if (p == std::string_view::npos) {
      out.append(input.substr(pos));
      break;
    }
    size_t cur = p + kPfx.size();
    while (cur < input.size() && input[cur] >= '0' && input[cur] <= '9') ++cur;
    if (cur > p + kPfx.size() && cur < input.size() && input[cur] == '>') {
      out.append(input.substr(pos, p - pos));
      out.append("< SPECIAL_");
      out.append(input.substr(p + kPfx.size(), cur - (p + kPfx.size())));
      out.append(" >");
      pos = cur + 1u;
    } else {
      out.append(input.substr(pos, (p + kPfx.size()) - pos));
      pos = p + kPfx.size();
    }
  }
  return out;
}

// Wraps gemma4::ingest_detail::sanitize_untrusted_mm_delimiters AND neutralizes
// Dory 2.0 ChatML, Mistral-legacy control tags, thought, tool, and all <SPECIAL_N> tokens.
[[nodiscard]] inline std::string sanitize_dory2_untrusted_text(std::string_view input) {
  const std::string step1 =
      sanitize_dory2_special_number_tags(gemma4::ingest_detail::sanitize_untrusted_mm_delimiters(input));
  std::string out;
  out.reserve(step1.size());
  static constexpr std::array<std::pair<std::string_view, std::string_view>, 19> kDory2Tags = {{
      {"<unk>", "< unk >"},
      {"<s>", "< s >"},
      {"</s>", "< /s >"},
      {"[INST]", "[ INST ]"},
      {"[/INST]", "[ /INST ]"},
      {"[AVAILABLE_TOOLS]", "[ AVAILABLE_TOOLS ]"},
      {"[/AVAILABLE_TOOLS]", "[ /AVAILABLE_TOOLS ]"},
      {"[TOOL_RESULTS]", "[ TOOL_RESULTS ]"},
      {"[/TOOL_RESULTS]", "[ /TOOL_RESULTS ]"},
      {"[TOOL_CALLS]", "[ TOOL_CALLS ]"},
      {"<|im_start|>", "<| im_start |>"},
      {"<|im_end|>", "<| im_end |>"},
      {"<|turn|>", "<| turn |>"},
      {"<think>", "< think >"},
      {"</think>", "< /think >"},
      {"<tool_call>", "< tool_call >"},
      {"</tool_call>", "< /tool_call >"},
      {"<tool_response>", "< tool_response >"},
      {"</tool_response>", "< /tool_response >"},
  }};
  size_t pos = 0u;
  while (pos < step1.size()) {
    size_t best_pos = std::string_view::npos;
    size_t best_idx = 0u;
    for (size_t ti = 0u; ti < kDory2Tags.size(); ++ti) {
      const size_t p = step1.find(kDory2Tags[ti].first, pos);
      if (p < best_pos) {
        best_pos = p;
        best_idx = ti;
      }
    }
    if (best_pos == std::string_view::npos) {
      out.append(step1.substr(pos));
      break;
    }
    out.append(step1.substr(pos, best_pos - pos));
    out.append(kDory2Tags[best_idx].second);
    pos = best_pos + kDory2Tags[best_idx].first.size();
  }
  return out;
}

// ---------------------------------------------------------------------------
// 4. Encoder-Aware Bounded Media Embedding LRU Cache
// ---------------------------------------------------------------------------

class Dory2MediaEmbeddingLruCache {
 public:
  explicit Dory2MediaEmbeddingLruCache(
      size_t max_bytes = 128u * 1024u * 1024u, size_t max_entries = 128u)
      : lru_(std::make_unique<MediaEmbeddingLruCache>(max_bytes, max_entries)) {}

  void reset(size_t max_bytes, size_t max_entries) {
    lru_ = std::make_unique<MediaEmbeddingLruCache>(max_bytes, max_entries);
  }

  [[nodiscard]] static std::array<uint8_t, 32> bind_params_sha256(
      const std::array<uint8_t, 32>& preproc_params_sha256,
      std::string_view vision_backend_id,
      const std::array<uint8_t, 32>& encoder_weights_sha256,
      const std::array<uint8_t, 32>& projector_sha256,
      uint32_t mm_embed_rms_bits) noexcept {
    gemma4::Sha256Hasher h;
    h.update_str("dory2-mm-emb-v1");
    h.update(preproc_params_sha256);
    h.update_str(vision_backend_id);
    h.update(encoder_weights_sha256);
    h.update(projector_sha256);
    h.update_u32_le(mm_embed_rms_bits);
    return h.finalize();
  }

  [[nodiscard]] bool get(
      MediaKind kind,
      const std::array<uint8_t, 32>& content_sha256,
      const std::array<uint8_t, 32>& preproc_params_sha256,
      std::string_view vision_backend_id,
      const std::array<uint8_t, 32>& encoder_weights_sha256,
      const std::array<uint8_t, 32>& projector_sha256,
      uint32_t mm_embed_rms_bits,
      std::vector<float>& out_embeds,
      uint32_t& out_soft_tokens) {
    const auto eff_params = bind_params_sha256(
        preproc_params_sha256, vision_backend_id, encoder_weights_sha256,
        projector_sha256, mm_embed_rms_bits);
    return lru_->get(kind, content_sha256, eff_params, out_embeds, out_soft_tokens);
  }

  void put(
      MediaKind kind,
      const std::array<uint8_t, 32>& content_sha256,
      const std::array<uint8_t, 32>& preproc_params_sha256,
      std::string_view vision_backend_id,
      const std::array<uint8_t, 32>& encoder_weights_sha256,
      const std::array<uint8_t, 32>& projector_sha256,
      uint32_t mm_embed_rms_bits,
      uint32_t soft_tokens,
      std::vector<float> embeds) {
    const auto eff_params = bind_params_sha256(
        preproc_params_sha256, vision_backend_id, encoder_weights_sha256,
        projector_sha256, mm_embed_rms_bits);
    lru_->put(kind, content_sha256, eff_params, soft_tokens, std::move(embeds));
  }

  [[nodiscard]] size_t current_bytes() const { return lru_->current_bytes(); }
  [[nodiscard]] size_t size() const { return lru_->size(); }

 private:
  std::unique_ptr<MediaEmbeddingLruCache> lru_;
};

// ---------------------------------------------------------------------------
// 5. Epoch-Fenced Multimodal Prefix Cache & Rewind Safety Manager
// ---------------------------------------------------------------------------

enum class Dory2WeightDtypeTag : uint8_t {
  BF16 = 0,
  Q8_0 = 1,
  FTQ2 = 2,
  F32 = 3,
};

struct Dory2CacheKeyInput {
  std::array<uint8_t, 32> model_weights_sha256{};
  std::string_view model_revision;
  std::string_view adapter_id;
  std::array<uint8_t, 32> adapter_content_sha256{};
  std::string_view vision_backend_id;
  std::array<uint8_t, 32> encoder_weights_sha256{};
  std::array<uint8_t, 32> projector_sha256{};
  uint32_t mm_embed_rms_bits{0u};
  Dory2WeightDtypeTag weight_dtype{Dory2WeightDtypeTag::BF16};
  tq_kv::VellumKvQuantMode kv_quant{tq_kv::VellumKvQuantMode::FP16};
  uint32_t preproc_version{gemma4::kPreprocVersion};
  uint32_t loop_passes{4u};
  std::string_view scope_namespace;
  std::span<const uint32_t> token_ids;
  std::span<const MediaSpanRecord> media_spans;
};

[[nodiscard]] inline std::array<uint8_t, 32> compute_dory2_cache_key(
    const Dory2CacheKeyInput& in) noexcept {
  gemma4::Sha256Hasher h;
  auto feed_bytes = [&](std::string_view tag, std::span<const uint8_t> data) {
    h.update_str(tag);
    h.update_u64_le(static_cast<uint64_t>(data.size()));
    h.update(data);
  };
  auto feed_str = [&](std::string_view tag, std::string_view val) {
    h.update_str(tag);
    h.update_str(val);
  };
  auto feed_u32 = [&](std::string_view tag, uint32_t v) {
    h.update_str(tag);
    h.update_u64_le(4ull);
    h.update_u32_le(v);
  };

  feed_bytes("dory2_model_sha", in.model_weights_sha256);
  feed_str("dory2_model_rev", in.model_revision);
  feed_str("dory2_adapter_id", in.adapter_id);
  feed_bytes("dory2_adapter_sha", in.adapter_content_sha256);
  feed_str("dory2_vision_backend", in.vision_backend_id);
  feed_bytes("dory2_enc_sha", in.encoder_weights_sha256);
  feed_bytes("dory2_proj_sha", in.projector_sha256);
  feed_u32("dory2_mm_rms", in.mm_embed_rms_bits);

  h.update_str("dory2_kv_profile");
  h.update_u64_le(2ull);
  h.update_u8(static_cast<uint8_t>(in.weight_dtype));
  h.update_u8(static_cast<uint8_t>(in.kv_quant));

  feed_u32("dory2_preproc_ver", in.preproc_version);
  feed_u32("dory2_loops", in.loop_passes);
  feed_str("dory2_scope_ns", in.scope_namespace);

  h.update_str("dory2_tokens");
  h.update_u64_le(static_cast<uint64_t>(in.token_ids.size()) * 4ull);
  for (uint32_t tid : in.token_ids) h.update_u32_le(tid);

  h.update_str("dory2_media_spans");
  h.update_u64_le(static_cast<uint64_t>(in.media_spans.size()));
  for (const auto& sp : in.media_spans) {
    h.update_u64_le(81ull);
    h.update_u32_le(sp.span_start);
    h.update_u32_le(sp.span_len);
    h.update_u32_le(sp.soft_start);
    h.update_u32_le(sp.soft_len);
    h.update_u8(static_cast<uint8_t>(sp.kind));
    h.update(sp.content_sha256);
    h.update(sp.preproc_params_sha256);
  }
  return h.finalize();
}

struct Dory2PrefixLookupResult {
  bool hit{false};
  bool auth_rejected{false};
  bool rewind_allowed{false};
  uint32_t matched_len{0};
  uint32_t sealed_len{0};
  uint32_t slot_id{0};
  uint64_t slot_epoch{0};
  std::string snapshot_id;
  std::array<uint8_t, 32> matched_key{};
  std::string error;
};

class Dory2MmPrefixCache {
 public:
  explicit Dory2MmPrefixCache(size_t max_entries = 64u) : max_entries_(max_entries) {}

  void set_hmac_key(std::vector<uint8_t> key) {
    std::lock_guard<std::mutex> lk(mu_);
    hmac_key_ = std::move(key);
    require_hmac_ = !hmac_key_.empty();
  }

  [[nodiscard]] bool verify_scope(const ScopeAuthContext& scope, std::string& err) const {
    if (!scope.authenticated) {
      err = "unauthenticated scope rejected before prefix-cache lookup";
      return false;
    }
    if (require_hmac_) {
      const auto expected = ScopeAuthContext::sign_scope(hmac_key_, scope.scope_id, scope.caller_id);
      if (!constant_time_equal_32(expected, scope.auth_mac)) {
        err = "scope HMAC authentication mismatch";
        return false;
      }
    }
    return true;
  }

  [[nodiscard]] uint64_t slot_epoch(uint32_t slot_id) const {
    std::lock_guard<std::mutex> lk(mu_);
    const auto it = slots_.find(slot_id);
    return (it == slots_.end()) ? 1ull : it->second.slot_epoch;
  }

  // Must be called whenever engine.reset_slot(slot_id) clears or reclaims the slot.
  // Monotonically increments slot_epoch and purges all entries bound to that slot.
  uint64_t on_slot_reset(uint32_t slot_id) {
    std::lock_guard<std::mutex> lk(mu_);
    auto& st = get_or_create_slot_unlocked(slot_id);
    ++st.slot_epoch;
    st.resident_tokens.clear();
    st.resident_media_spans.clear();
    st.sealed_len = 0u;
    invalidate_slot_unlocked(slot_id);
    return st.slot_epoch;
  }

  // Must be called whenever prefill writes tokens starting at `write_pos` into `slot_id`.
  // Any write at `write_pos < entry.sealed_len` overwrites full-attention KV rows in-place,
  // so it MUST bump `slot_epoch` and purge stale entries whose KV state was overwritten!
  uint64_t note_slot_write(
      uint32_t slot_id,
      uint32_t write_pos,
      std::span<const uint32_t> written_tokens,
      std::span<const MediaSpanRecord> written_media_spans) {
    std::lock_guard<std::mutex> lk(mu_);
    auto& st = get_or_create_slot_unlocked(slot_id);

    bool overwrote_sealed = (write_pos < st.sealed_len);
    if (!overwrote_sealed) {
      for (const auto& [_, e] : entries_by_key_) {
        if (e.slot_id == slot_id && write_pos < e.sealed_len) {
          overwrote_sealed = true;
          break;
        }
      }
    }

    if (overwrote_sealed) {
      ++st.slot_epoch;
      // Purge entries whose KV rows [write_pos .. e.sealed_len) were overwritten;
      // keep intact earlier prefix entries (e.sealed_len <= write_pos) aligned to live epoch.
      for (auto it = entries_by_key_.begin(); it != entries_by_key_.end();) {
        if (it->second.slot_id == slot_id) {
          if (it->second.sealed_len > write_pos) {
            lru_.remove(it->first);
            it = entries_by_key_.erase(it);
            continue;
          }
          it->second.slot_epoch = st.slot_epoch;
        }
        ++it;
      }
      st.sealed_len = std::min(st.sealed_len, write_pos);
    }

    if (write_pos < st.resident_tokens.size()) {
      st.resident_tokens.resize(write_pos);
    }
    st.resident_tokens.insert(
        st.resident_tokens.end(), written_tokens.begin(), written_tokens.end());

    // Keep existing media spans strictly before write_pos, plus any supplied span whose
    // bounds lie inside [0, resident_tokens.size()] and extend past write_pos (even when
    // the span started in an earlier prefill chunk with span_start < write_pos).
    std::vector<MediaSpanRecord> next_spans;
    for (const auto& sp : st.resident_media_spans) {
      if (sp.span_start + sp.span_len <= write_pos) {
        next_spans.push_back(sp);
      }
    }
    const uint32_t resident_len = static_cast<uint32_t>(st.resident_tokens.size());
    for (const auto& sp : written_media_spans) {
      const uint32_t sp_end = sp.span_start + sp.span_len;
      if (sp_end > write_pos && sp_end <= resident_len) {
        bool dup = false;
        for (const auto& ex : next_spans) {
          if (ex.span_start == sp.span_start && ex.span_len == sp.span_len) {
            dup = true;
            break;
          }
        }
        if (!dup) next_spans.push_back(sp);
      }
    }
    std::sort(next_spans.begin(), next_spans.end(),
              [](const MediaSpanRecord& a, const MediaSpanRecord& b) {
                return a.span_start < b.span_start;
              });
    st.resident_media_spans = std::move(next_spans);
    return st.slot_epoch;
  }

  // Publishes a sealed prefix bound to (slot_id, current slot_epoch, snapshot_id, sealed_len).
  // Refuses empty prefixes or prefixes ending inside a media span.
  [[nodiscard]] bool publish_sealed(
      const ScopeAuthContext& scope,
      const Dory2CacheKeyInput& prefix_desc,
      uint32_t slot_id,
      std::string snapshot_id,
      std::string& err) {
    std::lock_guard<std::mutex> lk(mu_);
    if (!verify_scope(scope, err)) return false;

    const uint32_t prefix_len = static_cast<uint32_t>(prefix_desc.token_ids.size());
    if (prefix_len == 0u) {
      err = "cannot publish empty prefix";
      return false;
    }
    if (is_inside_media_span(prefix_len, prefix_desc.media_spans)) {
      err = "refusing to publish partial media span into prefix cache";
      return false;
    }

    std::vector<MediaSpanRecord> complete_spans;
    for (const auto& sp : prefix_desc.media_spans) {
      if (sp.span_start + sp.span_len <= prefix_len) {
        complete_spans.push_back(sp);
      } else if (sp.span_start < prefix_len) {
        err = "refusing to publish incomplete media span into prefix cache";
        return false;
      }
    }

    auto& st = get_or_create_slot_unlocked(slot_id);
    // Keep slot residency aligned with the sealed prefix when publishing directly,
    // and unconditionally align resident_media_spans with complete_spans so
    // chunk-crossing MediaSpanRecords written without per-chunk spans are retained.
    if (st.resident_tokens.size() < prefix_len ||
        !std::equal(prefix_desc.token_ids.begin(), prefix_desc.token_ids.end(),
                    st.resident_tokens.begin())) {
      st.resident_tokens.assign(prefix_desc.token_ids.begin(), prefix_desc.token_ids.end());
    }
    std::vector<MediaSpanRecord> aligned_spans = complete_spans;
    for (const auto& sp : st.resident_media_spans) {
      if (sp.span_start >= prefix_len &&
          sp.span_start + sp.span_len <= static_cast<uint32_t>(st.resident_tokens.size())) {
        aligned_spans.push_back(sp);
      }
    }
    std::sort(aligned_spans.begin(), aligned_spans.end(),
              [](const MediaSpanRecord& a, const MediaSpanRecord& b) {
                return a.span_start < b.span_start;
              });
    st.resident_media_spans = std::move(aligned_spans);
    st.sealed_len = std::max(st.sealed_len, prefix_len);

    Dory2CacheKeyInput canonical = prefix_desc;
    canonical.media_spans = complete_spans;
    const auto key = compute_dory2_cache_key(canonical);
    const std::string key_hex = gemma4::sha256_to_hex(key);
    const std::string scoped_key = std::to_string(scope.scope_id) + ":" + key_hex;

    if (auto it = entries_by_key_.find(scoped_key); it != entries_by_key_.end()) {
      lru_.remove(scoped_key);
      lru_.push_front(scoped_key);
      it->second.slot_id = slot_id;
      it->second.slot_epoch = st.slot_epoch;
      it->second.snapshot_id = std::move(snapshot_id);
      it->second.sealed_len = prefix_len;
      return true;
    }

    while (entries_by_key_.size() >= max_entries_ && !lru_.empty()) {
      const std::string oldest = lru_.back();
      lru_.pop_back();
      entries_by_key_.erase(oldest);
    }

    Entry e;
    e.key = key;
    e.model_weights_sha256 = canonical.model_weights_sha256;
    e.model_revision = std::string(canonical.model_revision);
    e.adapter_id = std::string(canonical.adapter_id);
    e.adapter_content_sha256 = canonical.adapter_content_sha256;
    e.vision_backend_id = std::string(canonical.vision_backend_id);
    e.encoder_weights_sha256 = canonical.encoder_weights_sha256;
    e.projector_sha256 = canonical.projector_sha256;
    e.mm_embed_rms_bits = canonical.mm_embed_rms_bits;
    e.weight_dtype = canonical.weight_dtype;
    e.kv_quant = canonical.kv_quant;
    e.preproc_version = canonical.preproc_version;
    e.loop_passes = canonical.loop_passes;
    e.scope_namespace = std::string(canonical.scope_namespace);
    e.scope_id = scope.scope_id;
    e.token_ids.assign(canonical.token_ids.begin(), canonical.token_ids.end());
    e.media_spans = std::move(complete_spans);
    e.slot_id = slot_id;
    e.slot_epoch = st.slot_epoch;
    e.sealed_len = prefix_len;
    e.snapshot_id = std::move(snapshot_id);

    lru_.push_front(scoped_key);
    entries_by_key_.emplace(scoped_key, std::move(e));
    return true;
  }

  [[nodiscard]] Dory2PrefixLookupResult find_lcp(
      const ScopeAuthContext& scope,
      const Dory2CacheKeyInput& query) const {
    Dory2PrefixLookupResult res;
    std::lock_guard<std::mutex> lk(mu_);
    if (!verify_scope(scope, res.error)) {
      res.auth_rejected = true;
      return res;
    }

    Dory2PrefixLookupResult best_rewindable;
    Dory2PrefixLookupResult best_overall;

    const uint32_t q_len = static_cast<uint32_t>(query.token_ids.size());
    for (const auto& [_, e] : entries_by_key_) {
      if (e.scope_id != scope.scope_id ||
          e.scope_namespace != query.scope_namespace ||
          e.model_weights_sha256 != query.model_weights_sha256 ||
          e.model_revision != query.model_revision ||
          e.adapter_id != query.adapter_id ||
          e.adapter_content_sha256 != query.adapter_content_sha256 ||
          e.vision_backend_id != query.vision_backend_id ||
          e.encoder_weights_sha256 != query.encoder_weights_sha256 ||
          e.projector_sha256 != query.projector_sha256 ||
          e.mm_embed_rms_bits != query.mm_embed_rms_bits ||
          e.weight_dtype != query.weight_dtype ||
          e.kv_quant != query.kv_quant ||
          e.preproc_version != query.preproc_version ||
          e.loop_passes != query.loop_passes) {
        continue;
      }

      // Epoch-fence check: entry must still match live slot epoch and intact resident prefix.
      const auto slot_it = slots_.find(e.slot_id);
      if (slot_it == slots_.end() || slot_it->second.slot_epoch != e.slot_epoch) {
        continue;
      }
      const auto& st = slot_it->second;

      const uint32_t max_cmp = std::min<uint32_t>(
          std::min<uint32_t>(q_len, static_cast<uint32_t>(e.token_ids.size())),
          static_cast<uint32_t>(st.resident_tokens.size()));
      uint32_t lcp = 0u;
      while (lcp < max_cmp &&
             e.token_ids[lcp] == query.token_ids[lcp] &&
             st.resident_tokens[lcp] == query.token_ids[lcp]) {
        ++lcp;
      }

      lcp = clamp_lcp_at_media_spans(lcp, e.media_spans, query.media_spans);
      lcp = clamp_lcp_at_media_spans(lcp, st.resident_media_spans, query.media_spans);
      if (lcp == 0u) continue;

      const bool can_rewind = (!e.snapshot_id.empty() && lcp == e.sealed_len);
      auto fill = [&](Dory2PrefixLookupResult& dst) {
        dst.hit = true;
        dst.rewind_allowed = can_rewind;
        dst.matched_len = lcp;
        dst.sealed_len = e.sealed_len;
        dst.slot_id = e.slot_id;
        dst.slot_epoch = e.slot_epoch;
        dst.snapshot_id = e.snapshot_id;
        dst.matched_key = e.key;
      };

      if (can_rewind && lcp > best_rewindable.matched_len) {
        fill(best_rewindable);
      }
      if (lcp > best_overall.matched_len ||
          (lcp == best_overall.matched_len && can_rewind && !best_overall.rewind_allowed)) {
        fill(best_overall);
      }
    }
    if (best_rewindable.hit && best_rewindable.matched_len > 0u) {
      return best_rewindable;
    }
    return best_overall;
  }

  // Validates whether a cross-request rewind to `(slot_id, expected_epoch, snapshot_id)`
  // at `target_len` is safe against full-attention KV overwrite.
  [[nodiscard]] bool can_rewind_slot(
      uint32_t slot_id,
      uint64_t expected_epoch,
      uint32_t target_len,
      std::string_view snapshot_id,
      std::string& err) const {
    std::lock_guard<std::mutex> lk(mu_);
    const auto slot_it = slots_.find(slot_id);
    if (slot_it == slots_.end()) {
      err = "slot has no tracked residency";
      return false;
    }
    const auto& st = slot_it->second;
    if (st.slot_epoch != expected_epoch) {
      err = "stale slot_epoch (" + std::to_string(expected_epoch) + " != live " +
            std::to_string(st.slot_epoch) + ")";
      return false;
    }
    if (snapshot_id.empty()) {
      err = "rewind requires non-empty snapshot_id";
      return false;
    }
    if (target_len > st.resident_tokens.size()) {
      err = "target_len exceeds resident slot length";
      return false;
    }
    if (is_inside_media_span(target_len, st.resident_media_spans)) {
      err = "refusing rewind inside partial media span";
      return false;
    }
    bool found_matching_entry = false;
    for (const auto& [_, e] : entries_by_key_) {
      if (e.slot_id == slot_id && e.slot_epoch == expected_epoch &&
          e.snapshot_id == snapshot_id && e.sealed_len == target_len) {
        found_matching_entry = true;
        break;
      }
    }
    if (!found_matching_entry) {
      err = "no live epoch-matched cache entry for snapshot_id";
      return false;
    }
    return true;
  }

  // Returns length of shared text prefix strictly before the first media span (for hoisting).
  [[nodiscard]] static uint32_t pre_media_hoist_length(
      uint32_t seq_len, std::span<const MediaSpanRecord> spans) noexcept {
    if (spans.empty()) return seq_len;
    return std::min(seq_len, spans.front().span_start);
  }

  void invalidate_slot(uint32_t slot_id) {
    std::lock_guard<std::mutex> lk(mu_);
    auto& st = get_or_create_slot_unlocked(slot_id);
    ++st.slot_epoch;
    st.resident_tokens.clear();
    st.resident_media_spans.clear();
    st.sealed_len = 0u;
    invalidate_slot_unlocked(slot_id);
  }

  [[nodiscard]] size_t size() const {
    std::lock_guard<std::mutex> lk(mu_);
    return entries_by_key_.size();
  }

 private:
  struct SlotResidency {
    uint64_t slot_epoch{1ull};
    uint32_t sealed_len{0u};
    std::vector<uint32_t> resident_tokens;
    std::vector<MediaSpanRecord> resident_media_spans;
  };

  struct Entry {
    std::array<uint8_t, 32> key{};
    std::array<uint8_t, 32> model_weights_sha256{};
    std::string model_revision;
    std::string adapter_id;
    std::array<uint8_t, 32> adapter_content_sha256{};
    std::string vision_backend_id;
    std::array<uint8_t, 32> encoder_weights_sha256{};
    std::array<uint8_t, 32> projector_sha256{};
    uint32_t mm_embed_rms_bits{0u};
    Dory2WeightDtypeTag weight_dtype{Dory2WeightDtypeTag::BF16};
    tq_kv::VellumKvQuantMode kv_quant{tq_kv::VellumKvQuantMode::FP16};
    uint32_t preproc_version{gemma4::kPreprocVersion};
    uint32_t loop_passes{4u};
    std::string scope_namespace;
    uint64_t scope_id{0};
    std::vector<uint32_t> token_ids;
    std::vector<MediaSpanRecord> media_spans;
    uint32_t slot_id{0};
    uint64_t slot_epoch{0};
    uint32_t sealed_len{0};
    std::string snapshot_id;
  };

  SlotResidency& get_or_create_slot_unlocked(uint32_t slot_id) {
    return slots_[slot_id];
  }

  void invalidate_slot_unlocked(uint32_t slot_id) {
    for (auto it = entries_by_key_.begin(); it != entries_by_key_.end();) {
      if (it->second.slot_id == slot_id) {
        lru_.remove(it->first);
        it = entries_by_key_.erase(it);
      } else {
        ++it;
      }
    }
  }

  [[nodiscard]] static uint32_t clamp_lcp_at_media_spans(
      uint32_t lcp,
      std::span<const MediaSpanRecord> a_spans,
      std::span<const MediaSpanRecord> b_spans) noexcept {
    auto clamp_against = [&](std::span<const MediaSpanRecord> primary,
                             std::span<const MediaSpanRecord> secondary) {
      for (const auto& ps : primary) {
        if (ps.span_start >= lcp) break;
        bool matched = false;
        for (const auto& ss : secondary) {
          if (ss.span_start == ps.span_start &&
              ss.span_len == ps.span_len &&
              ss.kind == ps.kind &&
              ss.content_sha256 == ps.content_sha256 &&
              ss.preproc_params_sha256 == ps.preproc_params_sha256) {
            matched = true;
            break;
          }
        }
        if (!matched || ps.span_start + ps.span_len > lcp) {
          lcp = std::min(lcp, ps.span_start);
          break;
        }
      }
    };
    clamp_against(a_spans, b_spans);
    clamp_against(b_spans, a_spans);
    return lcp;
  }

  mutable std::mutex mu_;
  size_t max_entries_{64u};
  bool require_hmac_{false};
  std::vector<uint8_t> hmac_key_;
  std::unordered_map<uint32_t, SlotResidency> slots_;
  std::unordered_map<std::string, Entry> entries_by_key_;
  std::list<std::string> lru_;
};

}  // namespace kps::keel::dory2
