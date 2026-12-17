// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors

#include "kps/keel/gemma4_mm_cache.hpp"

#include <cassert>
#include <cstring>
#include <iostream>
#include <vector>

namespace {

using namespace kps::keel;
using namespace kps::keel::gemma4;

std::array<uint8_t, 32> make_digest(uint8_t tag) {
  std::array<uint8_t, 32> d{};
  for (size_t i = 0; i < 32u; ++i) d[i] = static_cast<uint8_t>(tag + i);
  return d;
}

void test_placeholder_rules_and_mixed_sequence() {
  std::vector<std::string_view> segs;
  int status = 0;
  std::string err;

  // Empty media: <|image|> and <|audio|> stay literal text.
  assert(split_prompt_media_placeholders("Keep <|image|> and <|audio|> literal.", {}, segs, status, err));
  assert(segs.size() == 1u);

  // Non-empty media with 0 placeholders: auto-prepend.
  const std::vector<MediaKind> two = {MediaKind::Image, MediaKind::Audio};
  assert(split_prompt_media_placeholders("Describe both.", two, segs, status, err));
  assert(segs.size() == 3u && segs[0].empty() && segs[1].empty() && segs[2] == "Describe both.");

  // Mismatch count / order fails closed with 400.
  assert(!split_prompt_media_placeholders("Look <|image|>", two, segs, status, err));
  assert(status == 400);
  assert(!split_prompt_media_placeholders("<|audio|> then <|image|>", two, segs, status, err));
  assert(status == 400);

  // Mixed [text, img, text, aud, text].
  assert(split_prompt_media_placeholders("Describe <|image|> and <|audio|> concisely.", two, segs, status, err));
  assert(segs.size() == 3u);
  assert(segs[0] == "Describe " && segs[1] == " and " && segs[2] == " concisely.");

  std::vector<std::vector<uint32_t>> tok_segs = {{2u, 100u}, {101u}, {102u, 103u}};
  std::vector<MediaInsertionItem> items(2);
  items[0] = {MediaKind::Image, 256u, make_digest(1u), make_digest(2u), 11u, std::vector<float>(256u * 1536u, 0.25f)};
  items[1] = {MediaKind::Audio, 25u, make_digest(3u), make_digest(4u), 22u, std::vector<float>(25u * 1536u, -0.5f)};

  MultimodalSequence mm;
  assert(build_multimodal_sequence(tok_segs, items, mm, err));
  assert(mm.token_ids.size() == 2u + 258u + 1u + 27u + 2u);
  assert(mm.token_ids[2] == kBoiTokenId);
  assert(mm.token_ids[3] == kImageTokenId && mm.masked_token_ids[3] == kPadTokenId);
  assert(mm.token_ids[259] == kEoiTokenId && mm.masked_token_ids[259] == kEoiTokenId);
  assert(mm.token_ids[261] == kBoaTokenId);
  assert(mm.token_ids[262] == kAudioTokenId && mm.masked_token_ids[262] == kPadTokenId);
  assert(mm.token_ids[287] == kEoaTokenId && mm.masked_token_ids[287] == kEoaTokenId);
  assert(mm.media_spans.size() == 2u);
  assert(mm.media_spans[0].span_start == 2u && mm.media_spans[0].span_len == 258u);
  assert(mm.media_spans[1].span_start == 261u && mm.media_spans[1].span_len == 27u);
}

void test_528_boundary_and_partial_media_refusal() {
  // 270 pre-span text tokens (incl. BOS=2) + 258 image tokens = 528 total crossing 512.
  std::vector<uint32_t> pre_text(270u);
  pre_text[0] = kBosTokenId;
  for (uint32_t i = 1; i < 270u; ++i) pre_text[i] = 1000u + i;
  std::vector<uint32_t> post_text = {5001u, 5002u};

  std::vector<std::vector<uint32_t>> tok_segs = {pre_text, post_text};
  std::vector<MediaInsertionItem> items(1);
  items[0] = {MediaKind::Image, 256u, make_digest(10u), make_digest(20u), 99u, {}};

  MultimodalSequence mm;
  std::string err;
  assert(build_multimodal_sequence(tok_segs, items, mm, err));
  assert(mm.token_ids.size() == 530u);
  assert(mm.media_spans[0].span_start == 270u);
  assert(mm.media_spans[0].span_len == 258u);
  assert(mm.media_spans[0].soft_start == 271u);
  assert(mm.media_spans[0].soft_len == 256u);
  assert(mm.token_ids[270] == kBoiTokenId && mm.masked_token_ids[270] == kBoiTokenId);
  assert(mm.token_ids[511] == kImageTokenId && mm.masked_token_ids[511] == kPadTokenId);
  assert(mm.token_ids[512] == kImageTokenId && mm.masked_token_ids[512] == kPadTokenId);
  assert(mm.token_ids[513] == kImageTokenId && mm.masked_token_ids[513] == kPadTokenId);
  assert(mm.token_ids[527] == kEoiTokenId && mm.masked_token_ids[527] == kEoiTokenId);

  MmPrefixCache cache;
  const std::vector<uint8_t> hmac_key = {1, 2, 3, 4, 5, 6, 7, 8};
  cache.set_hmac_key(hmac_key);
  ScopeAuthContext scope;
  scope.scope_id = 42u;
  scope.caller_id = "partner";
  scope.authenticated = true;
  scope.auth_mac = ScopeAuthContext::sign_scope(hmac_key, scope.scope_id, scope.caller_id);

  // Refuse to publish partial media at 300, 511, 512, 513 (all inside [270, 528)).
  for (uint32_t bad_cut : {271u, 300u, 511u, 512u, 513u, 527u}) {
    MmCacheKeyInput partial_in;
    partial_in.model_weights_sha256 = make_digest(0xaa);
    partial_in.model_revision = "rev-1";
    partial_in.adapter_id = "none";
    partial_in.adapter_content_sha256 = make_digest(0xbb);
    partial_in.scope_namespace = "partner:42";
    partial_in.token_ids = std::span<const uint32_t>(mm.token_ids.data(), bad_cut);
    partial_in.media_spans = mm.media_spans;
    assert(!cache.publish_sealed(scope, partial_in, 0u, err));
  }

  // Publish at 528 (end of image span, crossing 512) succeeds!
  MmCacheKeyInput full_in;
  full_in.model_weights_sha256 = make_digest(0xaa);
  full_in.model_revision = "rev-1";
  full_in.adapter_id = "none";
  full_in.adapter_content_sha256 = make_digest(0xbb);
  full_in.scope_namespace = "partner:42";
  full_in.token_ids = std::span<const uint32_t>(mm.token_ids.data(), 528u);
  full_in.media_spans = mm.media_spans;
  assert(cache.publish_sealed(scope, full_in, 0u, err));

  // Verify length-framed cache key distinguishes kv_profile, adapter_sha, loop_passes.
  const auto k0 = compute_mm_cache_key(full_in);
  MmCacheKeyInput k_diff_kv = full_in;
  k_diff_kv.kv_profile.kv_quant = tq_kv::VellumKvQuantMode::TQ8;
  assert(compute_mm_cache_key(k_diff_kv) != k0);

  MmCacheKeyInput k_diff_adapter = full_in;
  k_diff_adapter.adapter_content_sha256 = make_digest(0xcc);
  assert(compute_mm_cache_key(k_diff_adapter) != k0);

  MmCacheKeyInput k_diff_loop = full_in;
  k_diff_loop.loop_passes = 3u;
  assert(compute_mm_cache_key(k_diff_loop) != k0);

  // Symmetric media span check: an entry published without media_spans metadata
  // for matching token IDs must NOT match into a query media span (clamps before span_start=270).
  MmPrefixCache asym_cache;
  MmCacheKeyInput no_span_entry = full_in;
  no_span_entry.media_spans = {};
  assert(asym_cache.publish_sealed(scope, no_span_entry, 1u, err));
  auto asym_hit = asym_cache.find_lcp(scope, full_in);
  assert(asym_hit.hit && asym_hit.matched_len == 270u);
}

void test_auth_collision_and_ring_overwrite_rollback() {
  MmPrefixCache cache;
  const std::vector<uint8_t> hmac_key = {9, 8, 7, 6};
  cache.set_hmac_key(hmac_key);

  ScopeAuthContext valid_scope;
  valid_scope.scope_id = 7u;
  valid_scope.caller_id = "client-a";
  valid_scope.authenticated = true;
  valid_scope.auth_mac = ScopeAuthContext::sign_scope(hmac_key, 7u, "client-a");

  ScopeAuthContext unauth_scope = valid_scope;
  unauth_scope.authenticated = false;

  ScopeAuthContext bad_mac_scope = valid_scope;
  bad_mac_scope.auth_mac[0] ^= 0x01u;

  std::vector<uint32_t> sys_toks(320u, 11u);  // 320 prefix tokens so + 258 image = 578 > 576 ring!
  sys_toks[0] = kBosTokenId;
  std::vector<uint32_t> q1_toks = {2001u, 2002u};
  std::vector<uint32_t> q2_toks = {3001u, 3002u};

  std::vector<MediaInsertionItem> img_a(1);
  img_a[0] = {MediaKind::Image, 256u, make_digest(0x11), make_digest(0x55), 1u, {}};
  std::vector<MediaInsertionItem> img_b(1);
  img_b[0] = {MediaKind::Image, 256u, make_digest(0x22), make_digest(0x55), 1u, {}};

  MultimodalSequence req1, req2, req3;
  std::string err;
  std::vector<std::vector<uint32_t>> s1 = {sys_toks, q1_toks};
  std::vector<std::vector<uint32_t>> s2 = {sys_toks, q1_toks};
  std::vector<std::vector<uint32_t>> s3 = {sys_toks, q2_toks};
  assert(build_multimodal_sequence(s1, img_a, req1, err));
  assert(build_multimodal_sequence(s2, img_b, req2, err));
  assert(build_multimodal_sequence(s3, img_a, req3, err));

  // Req 1 sealed at 578 (after img_a).
  MmCacheKeyInput k1;
  k1.model_weights_sha256 = make_digest(0xaa);
  k1.model_revision = "rev-1";
  k1.adapter_id = "adp";
  k1.adapter_content_sha256 = make_digest(0xbb);
  k1.scope_namespace = "client-a:7";
  k1.token_ids = std::span<const uint32_t>(req1.token_ids.data(), 578u);
  k1.media_spans = req1.media_spans;
  assert(cache.publish_sealed(valid_scope, k1, 0u, err));

  // Unauthenticated / bad HMAC scope rejected BEFORE lookup.
  auto r_unauth = cache.find_lcp(unauth_scope, k1);
  assert(!r_unauth.hit && r_unauth.auth_rejected);
  auto r_badmac = cache.find_lcp(bad_mac_scope, k1);
  assert(!r_badmac.hit && r_badmac.auth_rejected);

  // Req 2: identical text, different media -> MUST stop before img_b (at 320)!
  MmCacheKeyInput k2 = k1;
  k2.token_ids = req2.token_ids;
  k2.media_spans = req2.media_spans;
  auto r2 = cache.find_lcp(valid_scope, k2);
  assert(r2.hit && r2.matched_len == 320u);

  // Req 3: hits sealed prefix (578) + crosses sliding ring wrap 575/576/577 -> cancel & rollback!
  MmCacheKeyInput k3 = k1;
  k3.token_ids = req3.token_ids;
  k3.media_spans = req3.media_spans;
  auto r3 = cache.find_lcp(valid_scope, k3);
  assert(r3.hit && r3.matched_len == 578u);

  constexpr uint32_t kRingRows = 576u;
  constexpr size_t kRowStride = 64u;
  std::vector<uint8_t> ring_kv(kRingRows * kRowStride);
  for (uint32_t r = 0; r < kRingRows; ++r) {
    std::memset(ring_kv.data() + r * kRowStride, static_cast<int>(r & 0xffu), kRowStride);
  }
  const std::vector<uint8_t> original_ring_kv = ring_kv;

  SlotCheckpointManager slot_mgr;
  // Cannot seal inside img_a (e.g. 400).
  assert(!slot_mgr.save_seal_checkpoint(0u, 7u, 400u, req3.media_spans, err));
  assert(slot_mgr.save_seal_checkpoint(0u, 7u, 578u, req3.media_spans, err));

  // Simulate prefill overwriting ring rows 578 % 576 = 2 and 579 % 576 = 3.
  for (uint32_t pos : {578u, 579u}) {
    const uint32_t r_idx = pos % kRingRows;
    const std::span<const uint8_t> old_row(ring_kv.data() + r_idx * kRowStride, kRowStride);
    assert(slot_mgr.snapshot_ring_row_before_overwrite(0u, 7u, r_idx, old_row, err));
    std::memset(ring_kv.data() + r_idx * kRowStride, 0xee, kRowStride);
    slot_mgr.advance_unsealed_len(0u, 7u, pos + 1u);
  }
  assert(!slot_mgr.is_clean(0u));
  assert(ring_kv != original_ring_kv);

  // Wrong scope_id rollback refused.
  uint32_t restored_len = 0u;
  assert(!slot_mgr.rollback_slot(0u, 999u, ring_kv, kRowStride, restored_len, err));

  // Correct scope_id rollback restores sealed_len=578 and exact overwritten ring rows!
  assert(slot_mgr.rollback_slot(0u, 7u, ring_kv, kRowStride, restored_len, err));
  assert(restored_len == 578u);
  assert(slot_mgr.is_clean(0u));
  assert(ring_kv == original_ring_kv);

  // Bounded MediaEmbeddingLruCache eviction test.
  MediaEmbeddingLruCache lru(2048u, 2u);
  lru.put(MediaKind::Image, make_digest(1u), make_digest(2u), 1u, std::vector<float>(256u, 1.0f));
  lru.put(MediaKind::Image, make_digest(3u), make_digest(2u), 1u, std::vector<float>(256u, 2.0f));
  assert(lru.size() == 2u && lru.current_bytes() == 2048u);
  lru.put(MediaKind::Image, make_digest(4u), make_digest(2u), 1u, std::vector<float>(256u, 3.0f));
  assert(lru.size() == 2u && lru.current_bytes() == 2048u);
  std::vector<float> tmp;
  uint32_t st = 0u;
  assert(!lru.get(MediaKind::Image, make_digest(1u), make_digest(2u), tmp, st));
  assert(lru.get(MediaKind::Image, make_digest(4u), make_digest(2u), tmp, st));
}

void test_ple_merge_and_masking() {
  Gemma4ArchConfig arch{};
  arch.vocab_size = 16u;
  arch.vocab_size_per_layer_input = 16u;
  arch.hidden_size = 4;
  arch.num_hidden_layers = 2;
  arch.ple_dim = 4;
  arch.source_bf16 = false;
  arch.tokens.pad_token_id = 0u;
  arch.tokens.boi_token_id = 10u;
  arch.tokens.image_token_id = 11u;
  arch.tokens.eoi_token_id = 12u;

  std::vector<float> emb_tok_f(16u * 4u, 0.0f);
  // Row 0 (pad): 0.0; Row 2 (text): 1.0; Row 10 (boi): 2.0; Row 11 (image poison): 999.0; Row 12 (eoi): 3.0
  for (size_t c = 0; c < 4u; ++c) {
    emb_tok_f[2u * 4u + c] = 1.0f;
    emb_tok_f[10u * 4u + c] = 2.0f;
    emb_tok_f[11u * 4u + c] = 999.0f;
    emb_tok_f[12u * 4u + c] = 3.0f;
  }
  std::vector<float> ple_tok_f(16u * 8u, 0.0f);
  for (size_t c = 0; c < 8u; ++c) {
    ple_tok_f[0u * 8u + c] = 0.25f;   // pad row used for soft tokens
    ple_tok_f[2u * 8u + c] = 0.5f;
    ple_tok_f[10u * 8u + c] = 0.75f;
    ple_tok_f[11u * 8u + c] = 999.0f; // must NEVER be read!
    ple_tok_f[12u * 8u + c] = 1.0f;
  }
  std::vector<float> ple_proj_f(8u * 4u, 0.0f);
  for (size_t r = 0; r < 8u; ++r) ple_proj_f[r * 4u + (r % 4u)] = 1.0f;
  std::vector<float> ple_norm_w(4u, 1.0f);

  Gemma4TensorView emb_tv{"emb", Gemma4TensorDtype::F32, {16u, 4u},
                          reinterpret_cast<const uint8_t*>(emb_tok_f.data()), emb_tok_f.size() * 4u};
  Gemma4TensorView ple_tv{"ple", Gemma4TensorDtype::F32, {16u, 8u},
                          reinterpret_cast<const uint8_t*>(ple_tok_f.data()), ple_tok_f.size() * 4u};
  MmTensorView proj_tv{reinterpret_cast<const uint8_t*>(ple_proj_f.data()), ple_proj_f.size() * 4u,
                       VellumQuantFormat::F32, {8u, 4u, 1u, 1u}, 2u};

  std::vector<std::vector<uint32_t>> segs = {{2u}, {}};
  std::vector<MediaInsertionItem> items(1);
  items[0] = {MediaKind::Image, 2u, make_digest(1u), make_digest(2u), 1u,
              {4.0f, 4.0f, 4.0f, 4.0f, -4.0f, -4.0f, -4.0f, -4.0f}};

  MultimodalSequence mm;
  std::string err;
  assert(build_multimodal_sequence(segs, items, mm, err, arch.tokens));
  assert(mm.token_ids == (std::vector<uint32_t>{2u, 10u, 11u, 11u, 12u}));
  assert(mm.masked_token_ids == (std::vector<uint32_t>{2u, 10u, 0u, 0u, 12u}));

  std::vector<float> inputs_embeds, ple_inputs;
  assert(merge_multimodal_embeddings_and_ple(
      arch, mm, items, emb_tv, ple_tv, proj_tv, ple_norm_w, inputs_embeds, ple_inputs, err));
  assert(inputs_embeds.size() == 5u * 4u);
  assert(ple_inputs.size() == 5u * 8u);
  // Soft tokens at index 2 and 3 must hold exact scattered media embeddings (never 999.0!).
  for (size_t c = 0; c < 4u; ++c) {
    assert(inputs_embeds[2u * 4u + c] == 4.0f);
    assert(inputs_embeds[3u * 4u + c] == -4.0f);
    assert(inputs_embeds[0u * 4u + c] == 2.0f);  // 1.0 * sqrt(4) = 2.0
    assert(inputs_embeds[1u * 4u + c] == 4.0f);  // 2.0 * sqrt(4) = 4.0
  }
  // Soft token PLE at index 2: proj_normed([2,2,2,2]) = +1.0, tok_ple(pad=0) = 0.25 * sqrt(4) = 0.5 -> (1 + 0.5)/sqrt(2).
  const float expected_ple_2 = (1.0f + 0.5f) / std::sqrt(2.0f);
  const float expected_ple_3 = (-1.0f + 0.5f) / std::sqrt(2.0f);
  for (size_t c = 0; c < 8u; ++c) {
    assert(std::fabs(ple_inputs[2u * 8u + c] - expected_ple_2) < 1e-5f);
    assert(std::fabs(ple_inputs[3u * 8u + c] - expected_ple_3) < 1e-5f);
  }
}

}  // namespace

int main() {
  test_placeholder_rules_and_mixed_sequence();
  test_528_boundary_and_partial_media_refusal();
  test_auth_collision_and_ring_overwrite_rollback();
  test_ple_merge_and_masking();
  std::cout << "annul_gemma4_mm_cache_test: PASS\n";
  return 0;
}
