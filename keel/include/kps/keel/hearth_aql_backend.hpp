// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// KPS Keel — Clean-Room Hearth (gpt-oss-120b) Catalyst-AQL Backend ABI.
//
// Defines the execution boundary for Hearth (36-layer alternating SWA-128 /
// Global YaRN-RoPE attention with per-head attention sinks, 128-expert top-4
// MXFP4 MoE with clamped SwiGLU, Q8_0 QKV/O/embedding/unembed, huge shared
// paged Global KV pool supporting FP16 / TQ8 / TQ4) on Catalyst-AQL (/dev/kfd)
// and host reference paths.
//
// Designed from first principles for:
//   - Ragged multi-owner decode + ngram-map-k speculative verify spans
//     (each active lane independently carries 1..16 verify rows in one frame)
//   - Mixed continuous batching (decode/verify + chunked prefill in one dispatch)
//   - Huge shared physical Global KV pool (e.g. 28 lanes x 128K = 3.67M TQ4
//     tokens simultaneously resident) with per-slot 64-bit monotonic scope fencing
//   - Zero borrowed runtime, zero Vulkan, zero ROCm/HIP/HSA host linkage.

#pragma once

#include "kps/keel/ring_rows.hpp"
#include "kps/keel/biweave_qwen4_vision_config.hpp"
#include "kps/keel/turboquant_kv.hpp"
#include "kps/keel/vellum_hip_backend.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace kps::keel {

inline constexpr int32_t kHearthMaxSlots = 64;
inline constexpr int32_t kHearthMaxDecodeOwners = 64;
inline constexpr int32_t kHearthMaxPrefillOwners = 16;
inline constexpr int32_t kHearthMaxVerifyRowsPerOwner = 32;
inline constexpr int32_t kHearthMaxPurePrefillRows = 2048;
inline constexpr int32_t kHearthMaxMixedPrefillRows = 2048;
inline constexpr int32_t kHearthDefaultKvPageTokens = 64;
inline constexpr int32_t kHearthDefaultSwaRingTokens = 2304;
inline constexpr int32_t kHearthMaxDynamicLoras = 8;

// Target Hearth (gpt-oss-120b) model geometry.
struct HearthArchConfig {
  int32_t n_layers = 36;
  int32_t hidden = 2880;
  int32_t inter = 2880;
  int32_t n_experts = 128;
  int32_t top_k = 4;
  int32_t n_q_heads = 64;
  int32_t n_kv_heads = 8;
  int32_t head_dim = 64;
  int32_t vocab_size = 201088;
  int32_t max_position_embeddings = 131072;
  int32_t sliding_window = 128;
  int32_t swa_ring = kHearthDefaultSwaRingTokens;
  int32_t eos_token_id = 200002;     // <|return|>
  int32_t end_token_id = 200007;     // <|end|>
  int32_t call_token_id = 200012;    // <|call|>
  float rms_eps = 1e-5f;
  float rope_freq_base = 150000.0f;
  float yarn_scale_factor = 32.0f;
  int32_t yarn_orig_ctx = 4096;
  float yarn_beta_fast = 32.0f;
  float yarn_beta_slow = 1.0f;
  bool yarn_apply_mscale = true;   // Official gpt-oss YaRN concentration 1 + 0.1*ln(32)
  float swiglu_alpha = 1.702f;
  float swiglu_limit = 7.0f;

  [[nodiscard]] constexpr bool layer_is_swa(int32_t layer) const noexcept {
    return (layer & 1) == 0;
  }

  [[nodiscard]] constexpr int32_t n_swa_layers() const noexcept {
    return (n_layers + 1) / 2;
  }

  [[nodiscard]] constexpr int32_t n_global_layers() const noexcept {
    return n_layers / 2;
  }

  [[nodiscard]] constexpr int32_t gqa_ratio() const noexcept {
    return (n_kv_heads > 0) ? (n_q_heads / n_kv_heads) : 0;
  }

  [[nodiscard]] constexpr bool valid() const noexcept {
    if (n_layers <= 0 || hidden <= 0 || inter <= 0) return false;
    if ((hidden % 32) != 0 || (inter % 32) != 0) return false;
    if (n_experts <= 0 || top_k <= 0 || top_k > n_experts) return false;
    if (n_q_heads <= 0 || n_kv_heads <= 0 || (n_q_heads % n_kv_heads) != 0) return false;
    if (head_dim != 64) return false;
    if (vocab_size <= 0 || max_position_embeddings <= 0) return false;
    if (sliding_window <= 0 || swa_ring < sliding_window + 64 || (swa_ring % 64) != 0) return false;
    if (!(rms_eps > 0.0f) || !(rope_freq_base > 0.0f)) return false;
    return true;
  }
};

struct HearthLoraSpec {
  std::string path;
  float scale = 1.0f;
};

struct HearthDynamicLoraSpec {
  std::string name;
  std::string path;
  float scale = 1.0f;
};

struct HearthInitOptions {
  int32_t device_ordinal = 0;
  int32_t max_slots = 28;
  int32_t max_ctx_per_slot = 131072;
  int32_t kv_page_tokens = kHearthDefaultKvPageTokens;
  int32_t swa_ring_tokens = kHearthDefaultSwaRingTokens;
  // Shared physical Global KV pool capacity in tokens across all active lanes.
  // 0 = auto-size:
  //   - TQ4: max_slots * max_ctx_per_slot (e.g. 28 x 128K = 3.67M tokens in ~35 GiB)
  //   - TQ8: min(max_slots * max_ctx_per_slot, 1,966,080 tokens)
  //   - FP16: min(max_slots * max_ctx_per_slot, 1,048,576 tokens)
  int64_t total_global_kv_tokens = 0;
#if (defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL) || \
    (defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL)
  bool elastic_global_kv = true;
#else
  bool elastic_global_kv = false;
#endif
  size_t uma_slab_bytes = 256ull * 1024ull * 1024ull;
  bool enable_aql_rings = true;
  bool deterministic_math = false;
  tq_kv::VellumKvQuantMode global_kv_quant = tq_kv::VellumKvQuantMode::TQ4;
  std::string catalyst_hsaco_path{};
  std::vector<HearthLoraSpec> lora_adapters{};
  // Named per-request dynamic LoRA adapters (scale 0.0 at rest; selected by adapter_id 1..N).
  std::vector<HearthDynamicLoraSpec> dynamic_loras{};
  // Optional Hearth v9 / Airy v3 gated loop sidecar GGUF (controllers-only).
  std::string loop_sidecar_path{};
  // Runtime override for loop passes (0 = use sidecar's loop.count, 1 = bare, >= 2 = gated).
  int32_t loop_passes = 0;
};

struct HearthDeviceInfo {
  int32_t device_ordinal = 0;
  std::string gcn_arch_name;
  int32_t compute_units = 0;
  int32_t wavefront_size = 32;
  bool is_uma = false;
  uint64_t total_vram_bytes = 0;
  uint64_t free_vram_bytes = 0;
};

struct HearthKvPoolStats {
  uint32_t total_pages = 0;
  uint32_t active_pages = 0;
  uint32_t free_pages = 0;
  int32_t page_tokens = kHearthDefaultKvPageTokens;
  int64_t total_token_capacity = 0;
  int64_t active_tokens = 0;
  uint64_t global_kv_bytes = 0;
  uint64_t backed_global_kv_bytes = 0;
  uint64_t swa_kv_bytes = 0;
  bool elastic_global_kv = false;
  tq_kv::VellumKvQuantMode global_kv_quant = tq_kv::VellumKvQuantMode::TQ4;
};

struct HearthSlotState {
  bool allocated = false;
  uint64_t scope_id = 0;
  int32_t seq_len = 0;
  int32_t max_ctx = 0;
  uint64_t kv_generation = 0;
  uint32_t kv_pages_resident = 0;
  RingRows swa{};
};

// One decode or ragged ngram-map-k speculative-verify owner span inside a mixed frame.
struct HearthDecodeSpan {
  int32_t slot = -1;
  int32_t first_pos = 0;
  int32_t n_rows = 0;
  std::span<const int32_t> tokens{};
  bool emit_all_logits = true;  // true => emit logits for all n_rows; false => only last row
  int32_t adapter_id = 0;       // 0 = none/off; 1..N = dynamic_loras[adapter_id - 1]
};

// One chunked prefill owner span inside a mixed frame.
struct HearthPrefillSpan {
  int32_t slot = -1;
  int32_t first_pos = 0;
  int32_t n_rows = 0;
  std::span<const int32_t> tokens{};
  bool emit_last_logit = false;
  int32_t adapter_id = 0;       // 0 = none/off; 1..N = dynamic_loras[adapter_id - 1]
};

// Unified single-dispatch frame supporting:
//   - Pure ragged multi-owner decode / ngram-map-k verify (K_d in 1..64, K_p == 0)
//   - Pure multi-owner chunked prefill (K_d == 0, K_p in 1..16, total <= 2048)
//   - Mixed decode/verify + prefill in one dispatch (total tokens <= 2048 + decode)
struct HearthMixedFrame {
  int32_t decode_owners = 0;
  int32_t prefill_owners = 0;
  std::array<HearthDecodeSpan, kHearthMaxDecodeOwners> decode{};
  std::array<HearthPrefillSpan, kHearthMaxPrefillOwners> prefill{};

  [[nodiscard]] constexpr int32_t total_decode_rows() const noexcept {
    int32_t total = 0;
    for (int32_t i = 0; i < decode_owners && i < kHearthMaxDecodeOwners; ++i) {
      total += decode[static_cast<size_t>(i)].n_rows;
    }
    return total;
  }

  [[nodiscard]] constexpr int32_t total_prefill_rows() const noexcept {
    int32_t total = 0;
    for (int32_t i = 0; i < prefill_owners && i < kHearthMaxPrefillOwners; ++i) {
      total += prefill[static_cast<size_t>(i)].n_rows;
    }
    return total;
  }

  [[nodiscard]] constexpr int32_t total_rows() const noexcept {
    return total_decode_rows() + total_prefill_rows();
  }

  [[nodiscard]] constexpr int32_t total_logit_rows() const noexcept {
    int32_t total = 0;
    for (int32_t i = 0; i < decode_owners && i < kHearthMaxDecodeOwners; ++i) {
      const auto& d = decode[static_cast<size_t>(i)];
      total += d.emit_all_logits ? d.n_rows : 1;
    }
    for (int32_t i = 0; i < prefill_owners && i < kHearthMaxPrefillOwners; ++i) {
      if (prefill[static_cast<size_t>(i)].emit_last_logit) ++total;
    }
    return total;
  }

  [[nodiscard]] constexpr bool validate(int32_t max_slots,
                                        int32_t swa_ring = kHearthDefaultSwaRingTokens,
                                        int32_t swa_window = 128) const noexcept {
    if (max_slots <= 0 || max_slots > kHearthMaxSlots) return false;
    if (decode_owners < 0 || decode_owners > kHearthMaxDecodeOwners) return false;
    if (prefill_owners < 0 || prefill_owners > kHearthMaxPrefillOwners) return false;
    if (decode_owners == 0 && prefill_owners == 0) return false;

    const int32_t max_safe_chunk = swa_ring - swa_window;
    uint64_t used_slot_mask = 0;
    for (int32_t i = 0; i < decode_owners; ++i) {
      const auto& d = decode[static_cast<size_t>(i)];
      if (d.slot < 0 || d.slot >= max_slots) return false;
      const uint64_t bit = 1ull << static_cast<uint64_t>(d.slot);
      if ((used_slot_mask & bit) != 0) return false;
      used_slot_mask |= bit;
      if (d.first_pos < 0 || d.n_rows < 1 || d.n_rows > kHearthMaxVerifyRowsPerOwner) {
        return false;
      }
      if (d.n_rows > max_safe_chunk) return false;
      if (d.tokens.size() != static_cast<size_t>(d.n_rows)) return false;
    }

    int32_t prefill_total = 0;
    for (int32_t i = 0; i < prefill_owners; ++i) {
      const auto& p = prefill[static_cast<size_t>(i)];
      if (p.slot < 0 || p.slot >= max_slots) return false;
      const uint64_t bit = 1ull << static_cast<uint64_t>(p.slot);
      if ((used_slot_mask & bit) != 0) return false;
      used_slot_mask |= bit;
      if (p.first_pos < 0 || p.n_rows < 1 || p.n_rows > max_safe_chunk) return false;
      if (p.tokens.size() != static_cast<size_t>(p.n_rows)) return false;
      prefill_total += p.n_rows;
    }

    const int32_t prefill_cap =
        (decode_owners > 0) ? kHearthMaxMixedPrefillRows : kHearthMaxPurePrefillRows;
    if (prefill_total > prefill_cap) return false;
    return true;
  }
};

struct HearthForwardOutput {
  // Row-major [total_logit_rows(), vocab_size] FP32 logits written by backend.
  // Ordered: all requested decode logit rows (in decode_owners order), followed by
  // all prefill owners with emit_last_logit=true (in prefill_owners order).
  // Points into coherent pinned UMA buffer when supported (zero extra host copy).
  std::span<float> logits{};
  // Optional GPU-computed greedy argmax token IDs [total_logit_rows()] for O(1)
  // greedy sampling/verification without CPU GTT scans of 201K-float rows.
  std::span<const int32_t> argmax_ids{};
  double gpu_ms = 0.0;
  bool ring_replayed = false;
};

// Clean-room abstract execution backend for Hearth (gpt-oss-120b).
class HearthAqlBackend {
 public:
  virtual ~HearthAqlBackend() = default;

  virtual bool init(const HearthInitOptions& options, std::string& err) = 0;
  // Accepts either shard-1 path (auto-discovers all shards via split.count) or single GGUF.
  virtual bool load_model(std::string_view gguf_path, std::string& err) = 0;
  virtual void shutdown() noexcept = 0;

  [[nodiscard]] virtual const HearthArchConfig& arch() const noexcept = 0;
  [[nodiscard]] virtual const HearthDeviceInfo& device_info() const noexcept = 0;
  [[nodiscard]] virtual HearthKvPoolStats kv_pool_stats() const noexcept = 0;

  // Slot lifecycle with explicit monotonic 64-bit scope fencing.
  virtual bool alloc_slot(int32_t slot, int32_t max_ctx, uint64_t scope_id, std::string& err) = 0;
  virtual bool reset_slot(int32_t slot, uint64_t new_scope_id, std::string& err) = 0;
  virtual void free_slot(int32_t slot) noexcept = 0;
  [[nodiscard]] virtual HearthSlotState slot_state(int32_t slot) const noexcept = 0;

  // Speculative KV custody (commit accepted tokens or rollback rejected tail).
  virtual bool commit_slot(int32_t slot, int32_t new_seq_len, std::string& err) = 0;
  virtual bool rollback_slot(int32_t slot, int32_t target_seq_len, std::string& err) = 0;

  // Unified single-dispatch forward for pure prefill, pure ragged decode/verify, or mixed frames.
  virtual bool forward_mixed_frame(
      const HearthMixedFrame& frame,
      HearthForwardOutput& out,
      std::string& err) = 0;

  virtual void invalidate_rings() noexcept = 0;
  virtual bool synchronize(std::string& err) = 0;

  // Optional Biweave multimodal perception hooks (zero-overhead default no-ops for text-only backends).
  [[nodiscard]] virtual bool has_biweave_vision() const noexcept { return false; }
  [[nodiscard]] virtual bool has_biweave_audio() const noexcept { return false; }
  virtual bool encode_biweave_clips(
      std::span<const biweave_vision::PreprocessedBiweaveClip>,
      std::vector<float>&,
      std::string& err,
      std::string_view = {}) const {
    err = "HearthAqlBackend: Biweave vision is not supported by this backend";
    return false;
  }
  virtual bool encode_biweave_audio_chunks(
      std::span<const std::vector<float>>,
      std::vector<float>&,
      std::vector<int32_t>*,
      std::string& err,
      std::string_view = {}) const {
    err = "HearthAqlBackend: Biweave audio is not supported by this backend";
    return false;
  }
  virtual bool set_pending_embed_overrides(
      std::span<const float> vis_embeds_f32,
      std::span<const int32_t> vis_rows,
      std::span<const float> aud_embeds_f32,
      std::span<const int32_t> aud_rows,
      std::string& err) {
    if (vis_rows.empty() && aud_rows.empty() && vis_embeds_f32.empty() && aud_embeds_f32.empty()) {
      return true;
    }
    err = "HearthAqlBackend: Biweave embed overrides are not supported by this backend";
    return false;
  }
  virtual void clear_pending_embed_overrides() noexcept {}
};

}  // namespace kps::keel
