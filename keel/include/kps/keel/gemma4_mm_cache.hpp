// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// Clean-room Apache-2.0 Gemma 4 Multimodal Span Builder, PLE Merge, Prefix Cache,
// Bounded Media Embedding LRU, and Checkpoint/Rollback Slot Manager:
//   - Multimodal token spans: [boi=255999, image*N_img, eoi=258882],
//                             [boa=256000, audio*N_aud, eoa=258883]
//   - Placeholder masking (pad_token_id=0) for embed_tokens & embed_tokens_per_layer
//     while scattering embed_vision / embed_audio into inputs_embeds before PLE
//   - Authenticated scope enforcement + optional HMAC-SHA256 verification before lookup
//   - Length-framed SHA-256 CacheKey including model_sha256, model_revision, adapter_id,
//     adapter_content_sha256, kv_profile (vram_profile + weight_dtype + kv_quant),
//     preproc_version, loop_passes, scope_namespace, token_ids, ordered_media_spans
//   - Never publishes partial media spans into cache; LCP stops cleanly before any
//     differing or partial media span
//   - Sliding-ring row snapshot & restore on cancel/rollback

#pragma once

#include "kps/keel/gemma4_arch.hpp"
#include "kps/keel/gemma4_loader.hpp"
#include "kps/keel/gemma4_preproc.hpp"
#include "kps/keel/gemma4_vision.hpp"
#include "kps/keel/turboquant_kv.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <list>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace kps::keel::gemma4 {

inline constexpr uint32_t kPadTokenId = 0u;
inline constexpr uint32_t kEosTokenId = 1u;
inline constexpr uint32_t kBosTokenId = 2u;
inline constexpr uint32_t kUnkTokenId = 3u;
inline constexpr uint32_t kBoiTokenId = 255999u;
inline constexpr uint32_t kBoaTokenId = 256000u;
inline constexpr uint32_t kImageTokenId = 258880u;
inline constexpr uint32_t kAudioTokenId = 258881u;
inline constexpr uint32_t kEoiTokenId = 258882u;
inline constexpr uint32_t kEoaTokenId = 258883u;
inline constexpr uint32_t kVideoTokenId = 258884u;

// ---------------------------------------------------------------------------
// Clean-Room HMAC-SHA256 for Authenticated Scope Verification
// ---------------------------------------------------------------------------

[[nodiscard]] inline std::array<uint8_t, 32> hmac_sha256(
    std::span<const uint8_t> key, std::span<const uint8_t> message) noexcept {
  std::array<uint8_t, 64> key_block{};
  if (key.size() > 64u) {
    const auto hk = sha256_bytes(key);
    std::memcpy(key_block.data(), hk.data(), 32u);
  } else if (!key.empty()) {
    std::memcpy(key_block.data(), key.data(), key.size());
  }

  std::array<uint8_t, 64> i_pad{};
  std::array<uint8_t, 64> o_pad{};
  for (size_t i = 0; i < 64u; ++i) {
    i_pad[i] = static_cast<uint8_t>(key_block[i] ^ 0x36u);
    o_pad[i] = static_cast<uint8_t>(key_block[i] ^ 0x5cu);
  }

  Sha256Hasher inner;
  inner.update(i_pad);
  inner.update(message);
  const auto inner_hash = inner.finalize();

  Sha256Hasher outer;
  outer.update(o_pad);
  outer.update(inner_hash);
  return outer.finalize();
}

[[nodiscard]] inline bool constant_time_equal_32(
    const std::array<uint8_t, 32>& a, const std::array<uint8_t, 32>& b) noexcept {
  uint8_t diff = 0u;
  for (size_t i = 0; i < 32u; ++i) {
    diff |= static_cast<uint8_t>(a[i] ^ b[i]);
  }
  return diff == 0u;
}

// ---------------------------------------------------------------------------
// Multimodal Span Builder & Prompt Placeholder Validation
// ---------------------------------------------------------------------------

struct MediaSpanRecord {
  uint32_t span_start{0};  // token offset of opening delimiter (boi/boa)
  uint32_t span_len{0};    // total span tokens including delimiters (N + 2)
  uint32_t soft_start{0};  // token offset of first soft token (span_start + 1)
  uint32_t soft_len{0};    // number of soft tokens (N)
  MediaKind kind{MediaKind::Image};
  std::array<uint8_t, 32> content_sha256{};
  std::array<uint8_t, 32> preproc_params_sha256{};
  uint64_t preproc_params_hash{0};
};

struct MediaInsertionItem {
  MediaKind kind{MediaKind::Image};
  uint32_t num_soft_tokens{0};
  std::array<uint8_t, 32> content_sha256{};
  std::array<uint8_t, 32> preproc_params_sha256{};
  uint64_t preproc_params_hash{0};
  std::vector<float> embeddings;  // [num_soft_tokens * text_hidden_size]
};

struct MultimodalSequence {
  std::vector<uint32_t> token_ids;
  std::vector<uint32_t> masked_token_ids;  // pad_token_id=0 at soft-token positions
  std::vector<uint8_t> multimodal_mask;    // 1 at soft-token positions, 0 elsewhere
  std::vector<int32_t> position_ids;       // [0 .. seq_len - 1]
  std::vector<MediaSpanRecord> media_spans;
};

// Splits prompt text against <|image|> / <|audio|> placeholders.
// - Empty media: placeholders remain literal text (1 segment = full prompt).
// - Non-empty media with 0 placeholders: auto-prepends media (segment[0]="", segment[N]=prompt).
// - Non-empty media with >0 placeholders: verifies exact count and modality order.
[[nodiscard]] inline bool split_prompt_media_placeholders(
    std::string_view prompt,
    std::span<const MediaKind> media_kinds,
    std::vector<std::string_view>& out_text_segments,
    int& http_status,
    std::string& err) {
  out_text_segments.clear();
  if (media_kinds.empty()) {
    out_text_segments.push_back(prompt);
    http_status = 200;
    return true;
  }

  static constexpr std::string_view kImgTag = "<|image|>";
  static constexpr std::string_view kAudTag = "<|audio|>";

  struct Marker {
    size_t pos;
    size_t len;
    MediaKind kind;
  };
  std::vector<Marker> markers;
  size_t cur = 0;
  while (cur < prompt.size()) {
    const size_t p_img = prompt.find(kImgTag, cur);
    const size_t p_aud = prompt.find(kAudTag, cur);
    if (p_img == std::string_view::npos && p_aud == std::string_view::npos) break;
    if (p_img < p_aud) {
      markers.push_back({p_img, kImgTag.size(), MediaKind::Image});
      cur = p_img + kImgTag.size();
    } else {
      markers.push_back({p_aud, kAudTag.size(), MediaKind::Audio});
      cur = p_aud + kAudTag.size();
    }
  }

  if (markers.empty()) {
    out_text_segments.assign(media_kinds.size() + 1u, std::string_view{});
    out_text_segments.back() = prompt;
    http_status = 200;
    return true;
  }

  if (markers.size() != media_kinds.size()) {
    http_status = 400;
    err = "media placeholder count (" + std::to_string(markers.size()) +
          ") does not match media[] length (" + std::to_string(media_kinds.size()) + ")";
    return false;
  }
  for (size_t i = 0; i < markers.size(); ++i) {
    if (markers[i].kind != media_kinds[i]) {
      http_status = 400;
      err = "media placeholder modality order mismatch at index " + std::to_string(i);
      return false;
    }
  }

  size_t prev = 0;
  for (const auto& m : markers) {
    out_text_segments.push_back(prompt.substr(prev, m.pos - prev));
    prev = m.pos + m.len;
  }
  out_text_segments.push_back(prompt.substr(prev));
  http_status = 200;
  return true;
}

[[nodiscard]] inline bool build_multimodal_sequence(
    std::span<const std::vector<uint32_t>> text_segment_tokens,
    std::span<const MediaInsertionItem> media_items,
    MultimodalSequence& out,
    std::string& err,
    const Gemma4SpecialTokens& specials = Gemma4SpecialTokens{}) {
  out = MultimodalSequence{};
  if (text_segment_tokens.size() != media_items.size() + 1u) {
    err = "build_multimodal_sequence: expected media_items.size() + 1 text segments";
    return false;
  }

  size_t total_len = 0u;
  for (const auto& seg : text_segment_tokens) total_len += seg.size();
  for (const auto& m : media_items) {
    if (m.num_soft_tokens == 0u) {
      err = "build_multimodal_sequence: media item has 0 soft tokens";
      return false;
    }
    total_len += static_cast<size_t>(m.num_soft_tokens) + 2u;
  }

  out.token_ids.reserve(total_len);
  out.masked_token_ids.reserve(total_len);
  out.multimodal_mask.reserve(total_len);
  out.position_ids.reserve(total_len);
  out.media_spans.reserve(media_items.size());

  auto push_hard_token = [&](uint32_t tid) {
    out.token_ids.push_back(tid);
    out.masked_token_ids.push_back(tid);
    out.multimodal_mask.push_back(0u);
    out.position_ids.push_back(static_cast<int32_t>(out.position_ids.size()));
  };

  auto push_soft_token = [&](uint32_t tid) {
    out.token_ids.push_back(tid);
    out.masked_token_ids.push_back(specials.pad_token_id);
    out.multimodal_mask.push_back(1u);
    out.position_ids.push_back(static_cast<int32_t>(out.position_ids.size()));
  };

  for (size_t i = 0; i < media_items.size(); ++i) {
    for (uint32_t tid : text_segment_tokens[i]) push_hard_token(tid);

    const auto& item = media_items[i];
    const uint32_t span_start = static_cast<uint32_t>(out.token_ids.size());
    const uint32_t open_tok =
        (item.kind == MediaKind::Audio) ? specials.boa_token_id : specials.boi_token_id;
    const uint32_t soft_tok =
        (item.kind == MediaKind::Audio)   ? specials.audio_token_id
        : (item.kind == MediaKind::Video) ? specials.video_token_id
                                          : specials.image_token_id;
    const uint32_t close_tok =
        (item.kind == MediaKind::Audio) ? specials.eoa_token_id : specials.eoi_token_id;

    push_hard_token(open_tok);
    const uint32_t soft_start = static_cast<uint32_t>(out.token_ids.size());
    for (uint32_t k = 0; k < item.num_soft_tokens; ++k) push_soft_token(soft_tok);
    push_hard_token(close_tok);

    MediaSpanRecord rec;
    rec.span_start = span_start;
    rec.span_len = item.num_soft_tokens + 2u;
    rec.soft_start = soft_start;
    rec.soft_len = item.num_soft_tokens;
    rec.kind = item.kind;
    rec.content_sha256 = item.content_sha256;
    rec.preproc_params_sha256 = item.preproc_params_sha256;
    rec.preproc_params_hash = item.preproc_params_hash;
    out.media_spans.push_back(rec);
  }
  for (uint32_t tid : text_segment_tokens.back()) push_hard_token(tid);

  return true;
}

// ---------------------------------------------------------------------------
// Multimodal Scatter & Per-Layer Embeddings (PLE)
// ---------------------------------------------------------------------------

[[nodiscard]] inline bool merge_multimodal_embeddings_and_ple(
    const Gemma4ArchConfig& arch,
    const MultimodalSequence& seq,
    std::span<const MediaInsertionItem> media_items,
    const Gemma4TensorView& embed_tokens,
    const Gemma4TensorView& embed_tokens_per_layer,
    const MmTensorView& per_layer_model_projection,  // [num_layers * ple_dim, hidden_size]
    std::span<const float> per_layer_proj_norm_w,    // [ple_dim]
    std::vector<float>& out_inputs_embeds,           // [seq_len, hidden_size]
    std::vector<float>& out_per_layer_inputs,        // [seq_len, num_layers, ple_dim]
    std::string& err) {
  const size_t seq_len = seq.token_ids.size();
  const size_t h = static_cast<size_t>(arch.hidden_size);
  const size_t n_layers = static_cast<size_t>(arch.num_hidden_layers);
  const size_t ple_dim = static_cast<size_t>(arch.ple_dim);
  if (seq_len == 0u || seq.masked_token_ids.size() != seq_len ||
      seq.media_spans.size() != media_items.size()) {
    err = "merge_multimodal_embeddings_and_ple: sequence/media mismatch";
    return false;
  }

  // 1. Gather embed_tokens for masked_token_ids (pad_token_id=0 at media positions) * embed_scale.
  out_inputs_embeds.resize(seq_len * h);
  if (!embed_tokens.gather_rows_f32(
          seq.masked_token_ids.data(), seq_len, h, arch.embed_scale(),
          out_inputs_embeds.data(), err)) {
    return false;
  }

  // 2. Scatter embed_vision / embed_audio into inputs_embeds at soft-token positions.
  for (size_t i = 0; i < media_items.size(); ++i) {
    const auto& span = seq.media_spans[i];
    const auto& item = media_items[i];
    if (item.embeddings.size() != static_cast<size_t>(span.soft_len) * h) {
      err = "merge_multimodal_embeddings_and_ple: media embedding size mismatch at index " +
            std::to_string(i);
      return false;
    }
    if (static_cast<size_t>(span.soft_start) + span.soft_len > seq_len) {
      err = "merge_multimodal_embeddings_and_ple: media span out of bounds";
      return false;
    }
    std::memcpy(
        out_inputs_embeds.data() + static_cast<size_t>(span.soft_start) * h,
        item.embeddings.data(),
        item.embeddings.size() * sizeof(float));
  }

  // 3. Gather embed_tokens_per_layer for masked_token_ids * ple_embed_scale (16.0).
  const size_t ple_total = n_layers * ple_dim;
  out_per_layer_inputs.resize(seq_len * ple_total);
  if (!embed_tokens_per_layer.gather_rows_f32(
          seq.masked_token_ids.data(), seq_len, ple_total, arch.ple_embed_scale(),
          out_per_layer_inputs.data(), err)) {
    return false;
  }

  // 4. Context projection: per_layer_projection_norm(per_layer_model_projection(inputs_embeds) * h^-0.5)
  //    combined with token_identity: (proj + tok_ple) * 2^-0.5.
  if (per_layer_proj_norm_w.size() != ple_dim) {
    err = "merge_multimodal_embeddings_and_ple: per_layer_proj_norm_w size mismatch";
    return false;
  }
  const float inv_root_h = 1.0f / std::sqrt(static_cast<float>(h));
  const float inv_root_2 = 1.0f / std::sqrt(2.0f);
  std::vector<float> proj_tok(ple_total);
  std::vector<float> normed_tok(ple_total);

  for (size_t t = 0; t < seq_len; ++t) {
    const float* emb_t = out_inputs_embeds.data() + t * h;
    mm_ops::linear_f32(per_layer_model_projection, emb_t, 1u, h, ple_total, proj_tok.data());
    for (size_t j = 0; j < ple_total; ++j) proj_tok[j] *= inv_root_h;
    mm_ops::rms_norm_f32(proj_tok.data(), n_layers, ple_dim, arch.rms_norm_eps,
                         per_layer_proj_norm_w.data(), normed_tok.data());
    float* ple_t = out_per_layer_inputs.data() + t * ple_total;
    for (size_t j = 0; j < ple_total; ++j) {
      ple_t[j] = (normed_tok[j] + ple_t[j]) * inv_root_2;
    }
  }
  return true;
}

// ---------------------------------------------------------------------------
// Authenticated Scope + Length-Framed SHA-256 Multimodal Prefix Cache
// ---------------------------------------------------------------------------

struct ScopeAuthContext {
  uint64_t scope_id{0};
  std::string caller_id;
  bool authenticated{false};
  std::array<uint8_t, 32> auth_mac{};
  int32_t cache_ttl_s{0};  // 0 => inherit server default_ttl_s; >0 => expire idle cache after <= N s

  [[nodiscard]] static std::array<uint8_t, 32> sign_scope(
      std::span<const uint8_t> hmac_key,
      uint64_t scope_id_val,
      std::string_view caller) noexcept {
    Sha256Hasher msg;
    msg.update_u64_le(scope_id_val);
    msg.update_str(caller);
    const auto digest = msg.finalize();
    return hmac_sha256(hmac_key, digest);
  }
};

enum class MmWeightDtypeTag : uint8_t {
  BF16 = 0,
  Q8_0 = 1,
  F16 = 2,
  F32 = 3,
};

struct MmKvProfileKey {
  Gemma4VramProfile vram_profile{Gemma4VramProfile::ProfileA_Bf16};
  MmWeightDtypeTag weight_dtype{MmWeightDtypeTag::BF16};
  tq_kv::VellumKvQuantMode kv_quant{tq_kv::VellumKvQuantMode::FP16};

  [[nodiscard]] bool operator==(const MmKvProfileKey& o) const noexcept {
    return vram_profile == o.vram_profile &&
           weight_dtype == o.weight_dtype &&
           kv_quant == o.kv_quant;
  }
};

struct MmCacheKeyInput {
  std::array<uint8_t, 32> model_weights_sha256{};
  std::string_view model_revision;
  std::string_view adapter_id;
  std::array<uint8_t, 32> adapter_content_sha256{};
  MmKvProfileKey kv_profile{};
  uint32_t preproc_version{kPreprocVersion};
  uint32_t loop_passes{1u};
  std::string_view scope_namespace;
  std::span<const uint32_t> token_ids;
  std::span<const MediaSpanRecord> media_spans;
};

[[nodiscard]] inline bool is_inside_media_span(
    uint32_t pos, std::span<const MediaSpanRecord> spans) noexcept {
  for (const auto& s : spans) {
    if (s.span_start < pos && pos < (s.span_start + s.span_len)) {
      return true;
    }
  }
  return false;
}

[[nodiscard]] inline std::array<uint8_t, 32> compute_mm_cache_key(
    const MmCacheKeyInput& in) noexcept {
  Sha256Hasher h;
  auto feed_bytes_framed = [&](std::string_view tag, std::span<const uint8_t> data) {
    h.update_str(tag);
    h.update_u64_le(static_cast<uint64_t>(data.size()));
    h.update(data);
  };
  auto feed_str_framed = [&](std::string_view tag, std::string_view val) {
    h.update_str(tag);
    h.update_str(val);
  };
  auto feed_u32_framed = [&](std::string_view tag, uint32_t v) {
    h.update_str(tag);
    h.update_u64_le(4ull);
    h.update_u32_le(v);
  };

  feed_bytes_framed("model_sha", in.model_weights_sha256);
  feed_str_framed("model_rev", in.model_revision);
  feed_str_framed("adapter_id", in.adapter_id);
  feed_bytes_framed("adapter_sha", in.adapter_content_sha256);

  h.update_str("kv_profile");
  h.update_u64_le(3ull);
  h.update_u8(static_cast<uint8_t>(in.kv_profile.vram_profile));
  h.update_u8(static_cast<uint8_t>(in.kv_profile.weight_dtype));
  h.update_u8(static_cast<uint8_t>(in.kv_profile.kv_quant));

  feed_u32_framed("preproc_ver", in.preproc_version);
  feed_u32_framed("loop_passes", in.loop_passes);
  feed_str_framed("scope_ns", in.scope_namespace);

  h.update_str("tokens");
  h.update_u64_le(static_cast<uint64_t>(in.token_ids.size()) * 4ull);
  for (uint32_t tid : in.token_ids) h.update_u32_le(tid);

  h.update_str("media_spans");
  h.update_u64_le(static_cast<uint64_t>(in.media_spans.size()));
  for (const auto& sp : in.media_spans) {
    h.update_u64_le(81ull);  // 4x u32 (16) + 1x u8 (1) + 2x sha256 (64) = 81 bytes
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

struct MmPrefixLookupResult {
  bool hit{false};
  bool auth_rejected{false};
  uint32_t matched_len{0};
  uint32_t slot_id{0};
  std::array<uint8_t, 32> matched_key{};
  std::string error;
};

class MmPrefixCache {
 public:
  explicit MmPrefixCache(size_t max_entries = 64u) : max_entries_(max_entries) {}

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

  [[nodiscard]] bool publish_sealed(
      const ScopeAuthContext& scope,
      const MmCacheKeyInput& prefix_desc,
      uint32_t slot_id,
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

    // Collect only complete media spans lying strictly inside [0, prefix_len].
    std::vector<MediaSpanRecord> complete_spans;
    for (const auto& sp : prefix_desc.media_spans) {
      if (sp.span_start + sp.span_len <= prefix_len) {
        complete_spans.push_back(sp);
      } else if (sp.span_start < prefix_len) {
        err = "refusing to publish incomplete media span into prefix cache";
        return false;
      }
    }

    MmCacheKeyInput canonical = prefix_desc;
    canonical.media_spans = complete_spans;
    const auto key = compute_mm_cache_key(canonical);
    const std::string key_hex = sha256_to_hex(key);

    if (entries_by_key_.find(key_hex) != entries_by_key_.end()) {
      lru_.remove(key_hex);
      lru_.push_front(key_hex);
      entries_by_key_[key_hex].slot_id = slot_id;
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
    e.kv_profile = canonical.kv_profile;
    e.preproc_version = canonical.preproc_version;
    e.loop_passes = canonical.loop_passes;
    e.scope_namespace = std::string(canonical.scope_namespace);
    e.scope_id = scope.scope_id;
    e.token_ids.assign(canonical.token_ids.begin(), canonical.token_ids.end());
    e.media_spans = std::move(complete_spans);
    e.slot_id = slot_id;

    lru_.push_front(key_hex);
    entries_by_key_.emplace(key_hex, std::move(e));
    return true;
  }

  [[nodiscard]] MmPrefixLookupResult find_lcp(
      const ScopeAuthContext& scope,
      const MmCacheKeyInput& query) const {
    MmPrefixLookupResult res;
    std::lock_guard<std::mutex> lk(mu_);
    if (!verify_scope(scope, res.error)) {
      res.auth_rejected = true;
      return res;
    }

    const uint32_t q_len = static_cast<uint32_t>(query.token_ids.size());
    for (const auto& [_, e] : entries_by_key_) {
      if (e.scope_id != scope.scope_id ||
          e.scope_namespace != query.scope_namespace ||
          e.model_weights_sha256 != query.model_weights_sha256 ||
          e.model_revision != query.model_revision ||
          e.adapter_id != query.adapter_id ||
          e.adapter_content_sha256 != query.adapter_content_sha256 ||
          !(e.kv_profile == query.kv_profile) ||
          e.preproc_version != query.preproc_version ||
          e.loop_passes != query.loop_passes) {
        continue;
      }

      const uint32_t max_cmp = std::min<uint32_t>(q_len, static_cast<uint32_t>(e.token_ids.size()));
      uint32_t lcp = 0u;
      while (lcp < max_cmp && e.token_ids[lcp] == query.token_ids[lcp]) {
        ++lcp;
      }

      // Enforce exact media span parity: any differing or partial media span clamps LCP
      // cleanly to BEFORE that span starts.
      for (const auto& es : e.media_spans) {
        if (es.span_start >= lcp) break;
        bool matched_span = false;
        for (const auto& qs : query.media_spans) {
          if (qs.span_start == es.span_start &&
              qs.span_len == es.span_len &&
              qs.kind == es.kind &&
              qs.content_sha256 == es.content_sha256 &&
              qs.preproc_params_sha256 == es.preproc_params_sha256) {
            matched_span = true;
            break;
          }
        }
        if (!matched_span || es.span_start + es.span_len > lcp) {
          lcp = std::min(lcp, es.span_start);
          break;
        }
      }
      for (const auto& qs : query.media_spans) {
        if (qs.span_start >= lcp) break;
        bool matched_span = false;
        for (const auto& es : e.media_spans) {
          if (es.span_start == qs.span_start &&
              es.span_len == qs.span_len &&
              es.kind == qs.kind &&
              es.content_sha256 == qs.content_sha256 &&
              es.preproc_params_sha256 == qs.preproc_params_sha256) {
            matched_span = true;
            break;
          }
        }
        if (!matched_span || qs.span_start + qs.span_len > lcp) {
          lcp = std::min(lcp, qs.span_start);
          break;
        }
      }

      if (lcp > res.matched_len) {
        res.hit = true;
        res.matched_len = lcp;
        res.slot_id = e.slot_id;
        res.matched_key = e.key;
      }
    }
    return res;
  }

  void invalidate_slot(uint32_t slot_id) {
    std::lock_guard<std::mutex> lk(mu_);
    for (auto it = entries_by_key_.begin(); it != entries_by_key_.end();) {
      if (it->second.slot_id == slot_id) {
        lru_.remove(it->first);
        it = entries_by_key_.erase(it);
      } else {
        ++it;
      }
    }
  }

  [[nodiscard]] size_t size() const {
    std::lock_guard<std::mutex> lk(mu_);
    return entries_by_key_.size();
  }

 private:
  struct Entry {
    std::array<uint8_t, 32> key{};
    std::array<uint8_t, 32> model_weights_sha256{};
    std::string model_revision;
    std::string adapter_id;
    std::array<uint8_t, 32> adapter_content_sha256{};
    MmKvProfileKey kv_profile{};
    uint32_t preproc_version{kPreprocVersion};
    uint32_t loop_passes{1u};
    std::string scope_namespace;
    uint64_t scope_id{0};
    std::vector<uint32_t> token_ids;
    std::vector<MediaSpanRecord> media_spans;
    uint32_t slot_id{0};
  };

  mutable std::mutex mu_;
  size_t max_entries_{64u};
  bool require_hmac_{false};
  std::vector<uint8_t> hmac_key_;
  std::unordered_map<std::string, Entry> entries_by_key_;
  std::list<std::string> lru_;
};

// ---------------------------------------------------------------------------
// Bounded Media Embedding LRU Cache (keyed by modality + content_sha + params_sha)
// ---------------------------------------------------------------------------

class MediaEmbeddingLruCache {
 public:
  MediaEmbeddingLruCache(size_t max_bytes = 128u * 1024u * 1024u, size_t max_entries = 128u)
      : max_bytes_(max_bytes), max_entries_(max_entries) {}

  [[nodiscard]] static std::string make_key(MediaKind kind,
                                            const std::array<uint8_t, 32>& content_sha,
                                            const std::array<uint8_t, 32>& params_sha) {
    Sha256Hasher h;
    h.update_u8(static_cast<uint8_t>(kind));
    h.update(content_sha);
    h.update(params_sha);
    return sha256_to_hex(h.finalize());
  }

  [[nodiscard]] bool get(MediaKind kind,
                         const std::array<uint8_t, 32>& content_sha,
                         const std::array<uint8_t, 32>& params_sha,
                         std::vector<float>& out_embeds,
                         uint32_t& out_soft_tokens) {
    std::lock_guard<std::mutex> lk(mu_);
    const std::string key = make_key(kind, content_sha, params_sha);
    auto it = map_.find(key);
    if (it == map_.end()) return false;
    lru_.splice(lru_.begin(), lru_, it->second.lru_it);
    out_embeds = it->second.embeds;
    out_soft_tokens = it->second.soft_tokens;
    return true;
  }

  void put(MediaKind kind,
           const std::array<uint8_t, 32>& content_sha,
           const std::array<uint8_t, 32>& params_sha,
           uint32_t soft_tokens,
           std::vector<float> embeds) {
    std::lock_guard<std::mutex> lk(mu_);
    const size_t entry_bytes = embeds.size() * sizeof(float);
    if (entry_bytes > max_bytes_) return;
    const std::string key = make_key(kind, content_sha, params_sha);
    if (auto it = map_.find(key); it != map_.end()) {
      cur_bytes_ -= it->second.embeds.size() * sizeof(float);
      it->second.embeds = std::move(embeds);
      it->second.soft_tokens = soft_tokens;
      cur_bytes_ += entry_bytes;
      lru_.splice(lru_.begin(), lru_, it->second.lru_it);
    } else {
      lru_.push_front(key);
      map_.emplace(key, Item{soft_tokens, std::move(embeds), lru_.begin()});
      cur_bytes_ += entry_bytes;
    }
    while ((cur_bytes_ > max_bytes_ || map_.size() > max_entries_) && !lru_.empty()) {
      const std::string& victim = lru_.back();
      auto vit = map_.find(victim);
      if (vit != map_.end()) {
        cur_bytes_ -= vit->second.embeds.size() * sizeof(float);
        map_.erase(vit);
      }
      lru_.pop_back();
    }
  }

  [[nodiscard]] size_t current_bytes() const {
    std::lock_guard<std::mutex> lk(mu_);
    return cur_bytes_;
  }

  [[nodiscard]] size_t size() const {
    std::lock_guard<std::mutex> lk(mu_);
    return map_.size();
  }

 private:
  struct Item {
    uint32_t soft_tokens{0};
    std::vector<float> embeds;
    std::list<std::string>::iterator lru_it;
  };

  mutable std::mutex mu_;
  size_t max_bytes_;
  size_t max_entries_;
  size_t cur_bytes_{0};
  std::list<std::string> lru_;
  std::unordered_map<std::string, Item> map_;
};

// ---------------------------------------------------------------------------
// Seal Checkpoint & Sliding-Ring Overwrite Snapshot / Rollback Manager
// ---------------------------------------------------------------------------

struct SlotCheckpoint {
  uint32_t slot_id{0};
  uint64_t scope_id{0};
  uint32_t sealed_len{0};
  uint64_t epoch{0};
  bool valid{false};
  // Overwritten sliding-ring rows saved before prefill mutates them:
  // ring_row_idx -> original bytes for that row across all sliding producers.
  std::unordered_map<uint32_t, std::vector<uint8_t>> overwritten_ring_rows;
};

class SlotCheckpointManager {
 public:
  [[nodiscard]] bool save_seal_checkpoint(
      uint32_t slot_id,
      uint64_t scope_id,
      uint32_t sealed_len,
      std::span<const MediaSpanRecord> media_spans,
      std::string& err) {
    if (is_inside_media_span(sealed_len, media_spans)) {
      err = "save_seal_checkpoint: cannot seal inside partial media span";
      return false;
    }
    std::lock_guard<std::mutex> lk(mu_);
    auto& slot = slots_[slot_id];
    slot.checkpoint.slot_id = slot_id;
    slot.checkpoint.scope_id = scope_id;
    slot.checkpoint.sealed_len = sealed_len;
    slot.checkpoint.epoch = ++slot.epoch;
    slot.checkpoint.valid = true;
    slot.checkpoint.overwritten_ring_rows.clear();
    slot.active_len = sealed_len;
    slot.dirty_uncommitted = false;
    return true;
  }

  // Call before overwriting ring row `ring_row_idx` during unsealed chunked prefill.
  // Preserves the earliest pre-overwrite bytes so cancel/rollback restores exact KV state.
  [[nodiscard]] bool snapshot_ring_row_before_overwrite(
      uint32_t slot_id,
      uint64_t scope_id,
      uint32_t ring_row_idx,
      std::span<const uint8_t> existing_row_bytes,
      std::string& err) {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = slots_.find(slot_id);
    if (it == slots_.end() || !it->second.checkpoint.valid) {
      err = "snapshot_ring_row_before_overwrite: no active seal checkpoint";
      return false;
    }
    if (it->second.checkpoint.scope_id != scope_id) {
      err = "snapshot_ring_row_before_overwrite: scope_id fence mismatch";
      return false;
    }
    it->second.dirty_uncommitted = true;
    auto& saved = it->second.checkpoint.overwritten_ring_rows;
    if (saved.find(ring_row_idx) == saved.end()) {
      saved.emplace(ring_row_idx,
                    std::vector<uint8_t>(existing_row_bytes.begin(), existing_row_bytes.end()));
    }
    return true;
  }

  void advance_unsealed_len(uint32_t slot_id, uint64_t scope_id, uint32_t new_len) {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = slots_.find(slot_id);
    if (it == slots_.end() || it->second.checkpoint.scope_id != scope_id) return;
    it->second.active_len = new_len;
    it->second.dirty_uncommitted = (new_len != it->second.checkpoint.sealed_len);
  }

  // Rolls back a cancelled slot to its last sealed checkpoint, restoring any overwritten
  // sliding-ring rows byte-for-byte into `ring_kv_buf` and fencing with `scope_id`.
  [[nodiscard]] bool rollback_slot(
      uint32_t slot_id,
      uint64_t scope_id,
      std::span<uint8_t> ring_kv_buf,
      size_t ring_row_stride_bytes,
      uint32_t& out_restored_len,
      std::string& err) {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = slots_.find(slot_id);
    if (it == slots_.end() || !it->second.checkpoint.valid) {
      err = "rollback_slot: no valid seal checkpoint for slot";
      return false;
    }
    if (it->second.checkpoint.scope_id != scope_id) {
      err = "rollback_slot: scope_id fence mismatch";
      return false;
    }

    for (const auto& [row_idx, bytes] : it->second.checkpoint.overwritten_ring_rows) {
      const size_t off = static_cast<size_t>(row_idx) * ring_row_stride_bytes;
      if (bytes.size() != ring_row_stride_bytes || off + ring_row_stride_bytes > ring_kv_buf.size()) {
        err = "rollback_slot: ring snapshot bounds mismatch";
        return false;
      }
      std::memcpy(ring_kv_buf.data() + off, bytes.data(), ring_row_stride_bytes);
    }

    it->second.checkpoint.overwritten_ring_rows.clear();
    it->second.active_len = it->second.checkpoint.sealed_len;
    it->second.dirty_uncommitted = false;
    ++it->second.epoch;
    out_restored_len = it->second.checkpoint.sealed_len;
    return true;
  }

  [[nodiscard]] uint32_t active_len(uint32_t slot_id) const {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = slots_.find(slot_id);
    return (it == slots_.end()) ? 0u : it->second.active_len;
  }

  [[nodiscard]] bool is_clean(uint32_t slot_id) const {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = slots_.find(slot_id);
    return (it == slots_.end()) ? true : !it->second.dirty_uncommitted;
  }

 private:
  struct SlotState {
    uint64_t epoch{0};
    uint32_t active_len{0};
    bool dirty_uncommitted{false};
    SlotCheckpoint checkpoint{};
  };

  mutable std::mutex mu_;
  std::unordered_map<uint32_t, SlotState> slots_;
};

}  // namespace kps::keel::gemma4
