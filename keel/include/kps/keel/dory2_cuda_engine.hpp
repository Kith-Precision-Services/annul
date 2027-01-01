// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// KPS Keel — Clean-Room Catalyst-CUDA Dory 2.0 (Dory2ForCausalLM) Inference Engine.
//
// Supports:
//   * Stock BF16 safetensors (model-00001/00002-of-00002.safetensors)
//   * Raw F32 per-tensor weights directory (--weights-f32-dir + --stock-fallback)
//   * Native "FTQ2" (T1p5/T2/T2p5/T3/T3p5 + SUH Hadamard-128) + Q8_0 + BF16 GGUF
//   * Elastic Latent Recurrence K in {1, 2, 3, 4} with host-precomputed loop conditioning
//   * Host-mmap embed_tokens + strict <= 9.8 GiB VRAM budget enforcement
//   * Multi-slot FP16 KV cache (15 virtual full-attention layers) & FP32 GDP state (56 virtual layers)
//   * Exact host FP32 parity verification (K=1 & K=4), KLD/PPL witness evaluation, and
//     per-matrix block-128 + diagonal Hessian collection across K=1..4 loops.
//
// Zero libcudart, zero libcublas, zero third-party ML frameworks. Header-only C++20.

#pragma once

#include "kps/keel/catalyst_cuda_runtime.hpp"
#include "kps/keel/dory2_arch.hpp"
#include "kps/keel/dory2_biweave_adapter.hpp"
#include "kps/keel/dory2_gdp.hpp"
#include "kps/keel/dory2_loop.hpp"
#include "kps/keel/dory2_relu2_equalize_and_sensitivity.hpp"
#include "kps/keel/dory2_shard.hpp"
#include "kps/keel/dory2_stock_sequence.hpp"
#include "kps/keel/muse_fitq2_kernels.hpp"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <memory>
#include <numeric>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

namespace kps::keel::dory2 {

// ---------------------------------------------------------------------------
// 1. Device Weight Structures (CUDA Buffers; shared host types in dory2_stock_sequence.hpp)
// ---------------------------------------------------------------------------

struct DeviceMatrix {
  MatrixKind kind = MatrixKind::BF16;
  uint32_t rows = 0;
  uint32_t cols = 0;
  catalyst_cuda::CudaDeviceBuffer data;    // BF16 weights, Q8_0 SOA W_qs, or FTQ2 tiles
  catalyst_cuda::CudaDeviceBuffer scales;  // Q8_0 SOA W_d (FP16) or FTQ2 s_eff (FP32)
  catalyst_cuda::CudaDeviceBuffer suh;     // FTQ2 suh_bits[cols/8] (optional)
  uint8_t fitq2_code_id = 0;
  float fitq2_centre = 0.0f;
  bool fitq2_has_suh = false;
  uint64_t fitq2_suh_hash = 0;
  std::vector<uint8_t> fitq2_suh_host;
  uint32_t helix_rank = 0;                  // Optional DNA Helix rank-r BF16 residual strand (0 = off)
  catalyst_cuda::CudaDeviceBuffer helix_v;  // [rank, cols] BF16 ("<name>.helix_v")
  catalyst_cuda::CudaDeviceBuffer helix_u;  // [rows, rank] BF16 ("<name>.helix_u")

  [[nodiscard]] bool valid() const noexcept { return data.valid() && rows > 0 && cols > 0; }
};

// ---------------------------------------------------------------------------
// 2. Clean-Room Catalyst-CUDA Dory 2.0 Engine
// ---------------------------------------------------------------------------

class Dory2CudaEngine {
 public:
  static constexpr bool kSupportsCausalRewind = true;
  static constexpr bool kSupportsLoopTelemetry = true;

  Dory2CudaEngine() = default;
  ~Dory2CudaEngine() { shutdown(); }
  Dory2CudaEngine(const Dory2CudaEngine&) = delete;
  Dory2CudaEngine& operator=(const Dory2CudaEngine&) = delete;

  [[nodiscard]] bool load(const EngineOptions& opts, std::string& err) {
    shutdown();
    opts_ = opts;
    if (opts_.default_loops < 1 || opts_.default_loops > 4) {
      err = "dory2: --loops must be in 1..4";
      return false;
    }
    if (opts_.num_slots < 1 || opts_.max_ctx < 16 || opts_.max_chunk < 1) {
      err = "dory2: invalid slots / ctx / chunk parameters";
      return false;
    }
    if (opts_.elastic_kv && !dory2_is_tq_kv(opts_.kv_quant)) {
      err = "dory2: elastic_kv requires BlendQ or TQ8 KV (--kv-quant blendq|tq8)";
      return false;
    }
    if (opts_.cubin_path.empty()) {
      err = "dory2: --cubin <path> is required";
      return false;
    }

    // 1. Open requested weight source(s).
    cfg_ = Config{};
    cfg_.layer_types = default_dory2_layer_types();

    if (!opts_.gguf_path.empty()) {
      gguf_file_ = std::make_unique<muse_exl3::MixAGgufFile>();
      if (!gguf_file_->open(opts_.gguf_path, err)) {
        err = "dory2: failed to open GGUF: " + err;
        gguf_file_.reset();
        return false;
      }
      source_mode_ = SourceMode::Gguf;
    } else if (!opts_.weights_f32_dir.empty()) {
      if (!std::filesystem::is_directory(opts_.weights_f32_dir)) {
        err = "dory2: weights-f32-dir not found: " + opts_.weights_f32_dir;
        return false;
      }
      if (!opts_.stock_fallback.empty()) {
        if (!fallback_sf_.open(opts_.stock_fallback, err)) return false;
      }
      source_mode_ = SourceMode::F32Dir;
    } else if (!opts_.model_dir.empty()) {
      if (!primary_sf_.open(opts_.model_dir, err)) return false;
      source_mode_ = SourceMode::Safetensors;
    } else {
      err = "dory2: must specify --model, --gguf, or --weights-f32-dir";
      return false;
    }

    // 2. Initialize Catalyst-CUDA runtime & load offline sm_80 cubin.
    if (!rt_.init(opts_.device_ordinal, err)) return false;
    free_vram_at_init_ = rt_.query_free_vram_bytes();
    if (!rt_.load_cubin_file(opts_.cubin_path, mod_, err)) {
      shutdown();
      return false;
    }
    if (!resolve_kernels(err)) {
      shutdown();
      return false;
    }

    // 3. Build layer & virtual-state index maps.
    build_layer_maps();

    // 4. Keep embed_tokens on host (mmap zero-copy when possible -> saves 768 MiB VRAM!).
    if (!bind_host_embeddings(err)) {
      shutdown();
      return false;
    }

    // 5. Precompute loop-conditioning vectors and per-layer/seam modulations on host (K=1..4).
    if (!precompute_conditioning_and_seam(err)) {
      shutdown();
      return false;
    }

    // 6. Upload model weights (BF16 / Q8_0 / FTQ2) under strict VRAM cap.
    if (!upload_model_weights(err)) {
      shutdown();
      return false;
    }

    // 7. Allocate per-slot KV caches, GDP states, and execution scratch buffers.
    if (!allocate_runtime_state(err)) {
      shutdown();
      return false;
    }

    free_vram_after_load_ = rt_.query_free_vram_bytes();
    const char* ng = std::getenv("ANNUL_DORY2_NO_CUDA_GRAPH");
    no_cuda_graph_ = (ng != nullptr && *ng != '\0' && *ng != '0');
    loaded_ = true;
    return true;
  }

  void shutdown() noexcept {
    loaded_ = false;
    recording_graph_ = false;
    active_seq_ = nullptr;
    if (rt_.is_initialized()) {
      std::string dummy_err;
      (void)rt_.synchronize(dummy_err);
      for (auto& kv : snapshots_) free_snapshot(kv.second);
      snapshots_.clear();
      for (auto& kv : graph_cache_) {
        rt_.destroy_sequence(kv.second);
      }
      graph_cache_.clear();

      free_matrix(lm_head_);
      free_matrix(state_update_proj_w_);
      rt_.free_device(state_update_proj_b_);
      rt_.free_device(state_update_base_alpha_);
      rt_.free_device(seam_entry_norm_);
      rt_.free_device(norm_f_);
      rt_.free_device(seam_entry_gamma_);
      rt_.free_device(seam_entry_beta_);
      rt_.free_device(seam_input_mix_);
      rt_.free_device(seam_exit_gate_);

      for (auto& lw : layers_) {
        rt_.free_device(lw.norm_w);
        free_matrix(lw.q_proj);
        free_matrix(lw.k_proj);
        free_matrix(lw.v_proj);
        free_matrix(lw.o_proj);
        free_matrix(lw.z_proj);
        free_matrix(lw.a_proj);
        free_matrix(lw.b_proj);
        free_matrix(lw.up_proj);
        free_matrix(lw.down_proj);
        rt_.free_device(lw.conv_w);
        rt_.free_device(lw.a_log);
        rt_.free_device(lw.dt_bias);
        rt_.free_device(lw.gdp_norm_w);
        free_matrix(lw.cond_down_proj);
        free_matrix(lw.cond_up_proj);
        rt_.free_device(lw.cond_gamma);
        rt_.free_device(lw.cond_beta);
        rt_.free_device(lw.cond_gate);
        rt_.free_device(lw.cond_adapter_gate);
      }
      layers_.clear();

      for (auto& sl : slots_) {
        rt_.free_device(sl.k_cache);
        rt_.free_device(sl.v_cache);
        rt_.free_device(sl.gdp_s);
        rt_.free_device(sl.gdp_conv);
      }
      slots_.clear();
      rt_.free_device(k_pool_);
      rt_.free_device(v_pool_);
      rt_.free_device(d_page_table_);
      kv_pool_.reset();

      rt_.free_device(d_hidden_);
      rt_.free_device(d_h_in_);
      rt_.free_device(d_state_);
      rt_.free_device(d_loop_input_);
      rt_.free_device(d_normed_);
      rt_.free_device(d_x_hat_);
      rt_.free_device(d_adapter_);
      rt_.free_device(d_helix_mid_);
      rt_.free_device(d_mixer_out_);
      rt_.free_device(d_mlp_buf_);
      rt_.free_device(d_conv_raw_);
      rt_.free_device(d_conv_out_);
      rt_.free_device(d_q_norm_);
      rt_.free_device(d_k_norm_);
      rt_.free_device(d_a_raw_);
      rt_.free_device(d_b_raw_);
      rt_.free_device(d_decay_);
      rt_.free_device(d_beta_);
      rt_.free_device(d_z_buf_);
      rt_.free_device(d_readout_);
      rt_.free_device(d_q_attn_);
      rt_.free_device(d_k_attn_);
      rt_.free_device(d_v_attn_);
      rt_.free_device(d_attn_out_);
      rt_.free_device(d_bf16_x_);
      rt_.free_device(d_bf16_x_lo_);
      rt_.free_device(d_q8_x_i32_);
      rt_.free_device(d_q8_x_d_);
      rt_.free_device(d_fitq2_xq8_);
      rt_.free_device(d_fitq2_xds_);
      rt_.free_device(d_logits_);
      rt_.free_device(d_argmax_);
      rt_.free_device(d_gram_diag_);
      rt_.free_device(d_gram_blk128_);
      rt_.free_device(d_s3_last_);
      rt_.free_device(d_s4_last_);
      rt_.free_device(d_z3_hidden_);
      rt_.free_device(d_z3_gdp_s_);
      rt_.free_device(d_z3_gdp_conv_);
      rt_.free_device(d_z3_gdp_s_post_);
      rt_.free_device(d_z3_gdp_conv_post_);
      rt_.free_device(d_z3_kv_k_post_);
      rt_.free_device(d_z3_kv_v_post_);
      rt_.free_device(d_opt_ids_);
      rt_.free_device(d_opt_row_ids_);
      rt_.free_device(d_z4_opt_logits_);
      rt_.free_device(d_z3_opt_logits_);
      rt_.free_device(d_z3_full_logits_);
      rt_.free_device(d_slot_gdp_s_ptrs_);
      rt_.free_device(d_slot_gdp_conv_ptrs_);
      rt_.free_device(d_slot_kv_k_ptrs_);
      rt_.free_device(d_slot_kv_v_ptrs_);
      rt_.free_device(d_batch_slots_);
      rt_.free_device(d_batch_pos_);
      rt_.free_device(d_batch_row_idx_);
      rt_.free_device(d_batch_s3_);
      rt_.free_device(d_batch_s4_);
      rt_.free_device(d_batch_h_final_);
      rt_.free_device(d_batch_logits_);
      rt_.free_device(d_spec_gdp_s_);
      rt_.free_device(d_spec_gdp_conv_);

      rt_.unload_module(mod_);
      rt_.shutdown();
    }
    vram_allocated_bytes_ = 0;
    weights_vram_bytes_ = 0;
    kv_vram_bytes_ = 0;
    gdp_vram_bytes_ = 0;
    scratch_vram_bytes_ = 0;
    layer_k_bytes_ = 0;
    layer_v_bytes_ = 0;
    kv_pool_.reset();
    embed_f32_mmap_.close();
    embed_host_f32_.clear();
    gguf_file_.reset();
    biweave_mm_.clear_pending_multimodal_scatter();
  }

  // Biweave v0.2.0 shared Vision (Qwen4 ViT) & Hearing (Qwen3-ASR AuT) multimodal API.
  [[nodiscard]] bool has_vision() const noexcept { return biweave_mm_.has_vision(); }
  [[nodiscard]] bool has_biweave_vision() const noexcept { return biweave_mm_.has_biweave_vision(); }
  [[nodiscard]] bool has_audio() const noexcept { return biweave_mm_.has_audio(); }
  [[nodiscard]] bool has_biweave_audio() const noexcept { return biweave_mm_.has_biweave_audio(); }
  [[nodiscard]] bool has_ast_tagger() const noexcept { return biweave_mm_.has_ast_tagger(); }
  [[nodiscard]] const biweave::BiweaveModalityBank& modality_bank() const noexcept {
    return biweave_mm_.modality_bank();
  }
  [[nodiscard]] bool load_ast_audio_tagger(const std::filesystem::path& model_dir, std::string& err) {
    return biweave_mm_.load_ast_audio_tagger(model_dir, err);
  }
  [[nodiscard]] bool load_biweave_vision_model(
      const std::filesystem::path& trunk_path,
      const std::filesystem::path& projector_path,
      int32_t max_image_tokens,
      std::string& err) {
    return biweave_mm_.load_biweave_vision_model(
        trunk_path, projector_path, max_image_tokens, cfg_.hidden_size, err);
  }
  [[nodiscard]] bool load_biweave_audio_model(
      const std::filesystem::path& trunk_path,
      const std::filesystem::path& projector_path,
      std::string& err) {
    return biweave_mm_.load_biweave_audio_model(trunk_path, projector_path, cfg_.hidden_size, err);
  }
  [[nodiscard]] size_t vision_host_weights_bytes() const noexcept {
    return biweave_mm_.vision_host_weights_bytes();
  }
  [[nodiscard]] size_t audio_host_weights_bytes() const noexcept {
    return biweave_mm_.audio_host_weights_bytes();
  }
  [[nodiscard]] bool encode_biweave_clips(
      std::span<const biweave_vision::PreprocessedBiweaveClip> clips,
      std::vector<float>& out_embeds_f32,
      std::string& err) const {
    return biweave_mm_.encode_biweave_clips(clips, out_embeds_f32, err);
  }
  [[nodiscard]] bool encode_biweave_clips(
      std::span<const biweave_vision::PreprocessedBiweaveClip> clips,
      std::vector<float>& out_embeds_f32,
      double& out_encode_ms,
      std::string& err) const {
    return biweave_mm_.encode_biweave_clips(clips, out_embeds_f32, out_encode_ms, err);
  }
  [[nodiscard]] bool encode_biweave_audio(
      std::span<const float> pcm_16khz_f32,
      std::vector<float>& out_embeds_f32,
      int32_t& out_num_tokens,
      std::string& err) const {
    return biweave_mm_.encode_biweave_audio(pcm_16khz_f32, out_embeds_f32, out_num_tokens, err);
  }
  [[nodiscard]] bool encode_biweave_audio_chunks(
      std::span<const std::vector<float>> chunks_16khz,
      std::vector<float>& out_embeds_f32,
      std::vector<int32_t>* out_chunk_tokens,
      double& out_encode_ms,
      std::string& err) const {
    return biweave_mm_.encode_biweave_audio_chunks(
        chunks_16khz, out_embeds_f32, out_chunk_tokens, out_encode_ms, err);
  }
  [[nodiscard]] bool set_pending_multimodal_scatter(
      std::span<const float> vis_embeds_f32,
      std::span<const int32_t> vis_rows,
      std::span<const float> aud_embeds_f32,
      std::span<const int32_t> aud_rows,
      std::string& err) {
    return biweave_mm_.set_pending_multimodal_scatter(
        vis_embeds_f32, vis_rows, aud_embeds_f32, aud_rows, cfg_.hidden_size, err);
  }
  void clear_pending_multimodal_scatter() noexcept {
    biweave_mm_.clear_pending_multimodal_scatter();
  }

  [[nodiscard]] bool is_loaded() const noexcept { return loaded_; }
  [[nodiscard]] const Config& config() const noexcept { return cfg_; }
  [[nodiscard]] const EngineOptions& options() const noexcept { return opts_; }
  [[nodiscard]] size_t tracked_vram_bytes() const noexcept { return vram_allocated_bytes_; }
  [[nodiscard]] size_t driver_vram_delta_bytes() const noexcept {
    return (free_vram_at_init_ > free_vram_after_load_)
               ? (free_vram_at_init_ - free_vram_after_load_)
               : 0u;
  }
  [[nodiscard]] size_t vram_budget_bytes() const noexcept {
    return opts_.max_vram_mib * 1024ull * 1024ull;
  }
  [[nodiscard]] size_t weights_vram_bytes() const noexcept { return weights_vram_bytes_; }
  [[nodiscard]] size_t kv_vram_bytes() const noexcept { return kv_vram_bytes_; }
  [[nodiscard]] Dory2KvPoolStats kv_pool_stats() const noexcept { return kv_pool_.stats(); }
  [[nodiscard]] size_t gdp_vram_bytes() const noexcept { return gdp_vram_bytes_; }
  [[nodiscard]] size_t scratch_vram_bytes() const noexcept { return scratch_vram_bytes_; }
  [[nodiscard]] std::string device_name() const { return rt_.device_name(); }
  [[nodiscard]] int32_t slot_pos(int32_t slot) const noexcept {
    return (slot >= 0 && slot < static_cast<int32_t>(slots_.size())) ? slots_[slot].pos : 0;
  }

  [[nodiscard]] bool compute_embed_tokens_rms(
      size_t sample_rows, float& out_rms, std::string& err) const {
    if (!loaded_) {
      err = "dory2-cuda: engine not loaded";
      return false;
    }
    return compute_strided_embed_tokens_rms(
        cfg_.vocab_size, sample_rows,
        [this](int32_t tok, float* dst, std::string&) {
          gather_embedding_row(tok, dst);
          return true;
        },
        out_rms, err);
  }

  [[nodiscard]] bool reset_slot(int32_t slot, std::string& err) {
    if (slot < 0 || slot >= static_cast<int32_t>(slots_.size())) {
      err = "dory2: invalid slot index";
      return false;
    }
    auto& sl = slots_[slot];
    sl.pos = 0;
    if (!erase_slot_snapshots(slot, err)) return false;
    if (!rt_.memset_d8(sl.gdp_s.dev_void_ptr(), 0, sl.gdp_s.size, err)) return false;
    if (!rt_.memset_d8(sl.gdp_conv.dev_void_ptr(), 0, sl.gdp_conv.size, err)) return false;
    if (use_elastic_kv() && kv_pool_.release_slot(slot)) {
      if (!sync_slot_page_table(slot, err)) return false;
    }
    return true;
  }

  // -------------------------------------------------------------------------
  // Primitive 2: Two-Point Causal State Snapshot & Rewind (GPU-Resident D2D, 0 KV copy)
  // -------------------------------------------------------------------------
  [[nodiscard]] bool snapshot_slot(
      int32_t slot, const std::string& snapshot_id, int32_t& out_pos, std::string& err) {
    if (!loaded_ || slot < 0 || slot >= static_cast<int32_t>(slots_.size())) {
      err = "dory2: invalid slot index";
      return false;
    }
    if (snapshot_id.empty()) {
      err = "dory2: snapshot_id must be non-empty";
      return false;
    }
    auto& sl = slots_[slot];
    const size_t n_s = static_cast<size_t>(kNumVirtualGdp) * kGdpSFloats;
    const size_t n_c = static_cast<size_t>(kNumVirtualGdp) * kGdpConvFloats;
    const size_t bytes_s = n_s * sizeof(float);
    const size_t bytes_c = n_c * sizeof(float);

    // Fast path 1: reuse existing GPU-resident buffers in-place (zero alloc/free, zero PCIe!).
    if (const auto it = snapshots_.find(snapshot_id); it != snapshots_.end() && it->second.on_device) {
      auto& snap = it->second;
      snap.slot = slot;
      snap.pos = sl.pos;
      if (!rt_.copy_d2d_async(snap.gdp_s_dev.dev_void_ptr(), sl.gdp_s.dev_void_ptr(), bytes_s, err) ||
          !rt_.copy_d2d_async(snap.gdp_conv_dev.dev_void_ptr(), sl.gdp_conv.dev_void_ptr(), bytes_c, err)) {
        return false;
      }
      out_pos = snap.pos;
      return true;
    }

    // Fast path 2: allocate GPU-resident VRAM buffers if within VRAM ceiling.
    const size_t aligned_s = std::max<size_t>((bytes_s + 255u) & ~size_t{255u}, 256u);
    const size_t aligned_c = std::max<size_t>((bytes_c + 255u) & ~size_t{255u}, 256u);
    const size_t cap_bytes = vram_budget_bytes();
    const size_t ctx_reserve = (cap_bytes > 512ull * 1024ull * 1024ull)
                                   ? (512ull * 1024ull * 1024ull)
                                   : 0ull;
    if (vram_allocated_bytes_ + aligned_s + aligned_c + ctx_reserve <= cap_bytes) {
      catalyst_cuda::CudaDeviceBuffer s_dev{}, c_dev{};
      std::string alloc_err;
      if (alloc_vram(bytes_s, s_dev, alloc_err) && alloc_vram(bytes_c, c_dev, alloc_err)) {
        scratch_vram_bytes_ += s_dev.size + c_dev.size;
        if (const auto it = snapshots_.find(snapshot_id); it != snapshots_.end()) {
          free_snapshot(it->second);
        }
        SlotSnapshot snap{};
        snap.slot = slot;
        snap.pos = sl.pos;
        snap.on_device = true;
        snap.gdp_s_dev = s_dev;
        snap.gdp_conv_dev = c_dev;
        if (!rt_.copy_d2d_async(snap.gdp_s_dev.dev_void_ptr(), sl.gdp_s.dev_void_ptr(), bytes_s, err) ||
            !rt_.copy_d2d_async(snap.gdp_conv_dev.dev_void_ptr(), sl.gdp_conv.dev_void_ptr(), bytes_c, err)) {
          free_snapshot(snap);
          return false;
        }
        out_pos = snap.pos;
        snapshots_[snapshot_id] = std::move(snap);
        return true;
      }
      if (s_dev.valid()) {
        vram_allocated_bytes_ = (vram_allocated_bytes_ >= s_dev.size) ? (vram_allocated_bytes_ - s_dev.size) : 0u;
        rt_.free_device(s_dev);
      }
      if (c_dev.valid()) {
        vram_allocated_bytes_ = (vram_allocated_bytes_ >= c_dev.size) ? (vram_allocated_bytes_ - c_dev.size) : 0u;
        rt_.free_device(c_dev);
      }
    }

    // Host fallback when VRAM ceiling would be exceeded.
    if (const auto it = snapshots_.find(snapshot_id); it != snapshots_.end()) {
      free_snapshot(it->second);
    }
    SlotSnapshot snap{};
    snap.slot = slot;
    snap.pos = sl.pos;
    snap.gdp_s.resize(n_s);
    snap.gdp_conv.resize(n_c);
    if (!rt_.copy_d2h(snap.gdp_s.data(), sl.gdp_s.dev_void_ptr(), bytes_s, err) ||
        !rt_.copy_d2h(snap.gdp_conv.data(), sl.gdp_conv.dev_void_ptr(), bytes_c, err)) {
      return false;
    }
    out_pos = snap.pos;
    snapshots_[snapshot_id] = std::move(snap);
    return true;
  }

  bool erase_snapshot(std::string_view snapshot_id) noexcept {
    const auto it = snapshots_.find(std::string(snapshot_id));
    if (it == snapshots_.end()) return false;
    if (it->second.on_device && rt_.is_initialized()) {
      std::string dummy;
      (void)rt_.synchronize(dummy);
    }
    free_snapshot(it->second);
    snapshots_.erase(it);
    return true;
  }

  void erase_slot_snapshots(int32_t slot) noexcept {
    std::string dummy;
    (void)erase_slot_snapshots(slot, dummy);
  }

  [[nodiscard]] size_t snapshot_count() const noexcept { return snapshots_.size(); }

  [[nodiscard]] bool rewind_slot(
      int32_t slot, const std::string& snapshot_id, int32_t& out_pos, std::string& err) {
    if (!loaded_ || slot < 0 || slot >= static_cast<int32_t>(slots_.size())) {
      err = "dory2: invalid slot index";
      return false;
    }
    const auto it = snapshots_.find(snapshot_id);
    if (it == snapshots_.end()) {
      err = "dory2: unknown snapshot_id: " + snapshot_id;
      return false;
    }
    const auto& snap = it->second;
    auto& sl = slots_[slot];
    if (snap.slot != slot) {
      err = "dory2: snapshot '" + snapshot_id + "' belongs to slot " +
            std::to_string(snap.slot) + ", cannot rewind slot " + std::to_string(slot);
      return false;
    }
    if (sl.pos < snap.pos) {
      err = "dory2: slot " + std::to_string(slot) + " pos (" + std::to_string(sl.pos) +
            ") is behind snapshot '" + snapshot_id + "' pos (" + std::to_string(snap.pos) +
            "); KV prefix no longer matches";
      return false;
    }
    if (snap.on_device) {
      const size_t bytes_s = static_cast<size_t>(kNumVirtualGdp) * kGdpSFloats * sizeof(float);
      const size_t bytes_c = static_cast<size_t>(kNumVirtualGdp) * kGdpConvFloats * sizeof(float);
      if (!rt_.copy_d2d_async(sl.gdp_s.dev_void_ptr(), snap.gdp_s_dev.dev_void_ptr(), bytes_s, err) ||
          !rt_.copy_d2d_async(sl.gdp_conv.dev_void_ptr(), snap.gdp_conv_dev.dev_void_ptr(), bytes_c, err)) {
        return false;
      }
      sl.pos = snap.pos;
      if (use_elastic_kv() && kv_pool_.truncate_slot(slot, snap.pos)) {
        if (!sync_slot_page_table(slot, err)) return false;
      }
      out_pos = snap.pos;
      return true;
    }
    if (!rt_.copy_h2d(sl.gdp_s.dev_void_ptr(), snap.gdp_s.data(), snap.gdp_s.size() * sizeof(float), err) ||
        !rt_.copy_h2d(sl.gdp_conv.dev_void_ptr(), snap.gdp_conv.data(), snap.gdp_conv.size() * sizeof(float), err)) {
      return false;
    }
    sl.pos = snap.pos;
    if (use_elastic_kv() && kv_pool_.truncate_slot(slot, snap.pos)) {
      if (!sync_slot_page_table(slot, err)) return false;
    }
    out_pos = snap.pos;
    return true;
  }

  // Copies live prefix KV [0 .. src.pos) across all 15 virtual FullAttn layers plus full
  // GDP recurrent/conv state from src_slot -> dst_slot (GPU-resident D2D, stream-ordered).
  [[nodiscard]] bool clone_slot_prefix(
      int32_t src_slot, int32_t dst_slot, std::string& err) {
    if (!loaded_ ||
        src_slot < 0 || src_slot >= static_cast<int32_t>(slots_.size()) ||
        dst_slot < 0 || dst_slot >= static_cast<int32_t>(slots_.size()) ||
        src_slot == dst_slot) {
      err = "dory2: invalid src/dst slot index for clone_slot_prefix";
      return false;
    }
    const auto& src = slots_[src_slot];
    auto& dst = slots_[dst_slot];

    if (use_elastic_kv()) {
      if (src.pos == 0) {
        if (kv_pool_.release_slot(dst_slot)) {
          if (!sync_slot_page_table(dst_slot, err)) return false;
        }
      } else {
        const int32_t dst_old_pos = dst.pos;
        const bool trunc_dirty = kv_pool_.truncate_slot(dst_slot, src.pos);
        bool alloc_dirty = false;
        if (!kv_pool_.ensure_pages(dst_slot, src.pos, alloc_dirty, err)) {
          (void)kv_pool_.truncate_slot(dst_slot, dst_old_pos);
          if (trunc_dirty || alloc_dirty) {
            std::string ignored;
            (void)sync_slot_page_table(dst_slot, ignored);
          }
          return false;
        }
        if ((trunc_dirty || alloc_dirty) && !sync_slot_page_table(dst_slot, err)) return false;
      }
    }

    if (!erase_slot_snapshots(dst_slot, err)) return false;

    const size_t bytes_s = static_cast<size_t>(kNumVirtualGdp) * kGdpSFloats * sizeof(float);
    const size_t bytes_c = static_cast<size_t>(kNumVirtualGdp) * kGdpConvFloats * sizeof(float);
    if (!rt_.copy_d2d_async(dst.gdp_s.dev_void_ptr(), src.gdp_s.dev_void_ptr(), bytes_s, err) ||
        !rt_.copy_d2d_async(dst.gdp_conv.dev_void_ptr(), src.gdp_conv.dev_void_ptr(), bytes_c, err)) {
      return false;
    }
    if (src.pos > 0) {
      if (use_elastic_kv()) {
        const int32_t n_pages = (src.pos + kDory2KvPageTokens - 1) / kDory2KvPageTokens;
        const int32_t* src_row = kv_pool_.slot_row(src_slot);
        const int32_t* dst_row = kv_pool_.slot_row(dst_slot);
        const size_t page_k_bytes = static_cast<size_t>(kDory2KvPageTokens) * kv_k_row_bytes();
        const size_t page_v_bytes = static_cast<size_t>(kDory2KvPageTokens) * kv_v_row_bytes();
        for (int32_t vattn = 0; vattn < kNumVirtualAttn; ++vattn) {
          const size_t layer_k_off = static_cast<size_t>(vattn) * layer_k_bytes_;
          const size_t layer_v_off = static_cast<size_t>(vattn) * layer_v_bytes_;
          for (int32_t p = 0; p < n_pages; ++p) {
            const int32_t rem = src.pos - p * kDory2KvPageTokens;
            const size_t copy_toks = static_cast<size_t>(std::min<int32_t>(rem, kDory2KvPageTokens));
            const size_t copy_k_bytes = copy_toks * kv_k_row_bytes();
            const size_t copy_v_bytes = copy_toks * kv_v_row_bytes();
            const size_t src_k_off = layer_k_off + static_cast<size_t>(src_row[p]) * page_k_bytes;
            const size_t dst_k_off = layer_k_off + static_cast<size_t>(dst_row[p]) * page_k_bytes;
            const size_t src_v_off = layer_v_off + static_cast<size_t>(src_row[p]) * page_v_bytes;
            const size_t dst_v_off = layer_v_off + static_cast<size_t>(dst_row[p]) * page_v_bytes;
            if (!rt_.copy_d2d_async(ptr_off(k_pool_, dst_k_off), ptr_off(k_pool_, src_k_off),
                                    copy_k_bytes, err) ||
                !rt_.copy_d2d_async(ptr_off(v_pool_, dst_v_off), ptr_off(v_pool_, src_v_off),
                                    copy_v_bytes, err)) {
              return false;
            }
          }
        }
      } else {
        const size_t live_k_bytes = static_cast<size_t>(src.pos) * kv_k_row_bytes();
        const size_t live_v_bytes = static_cast<size_t>(src.pos) * kv_v_row_bytes();
        for (int32_t vattn = 0; vattn < kNumVirtualAttn; ++vattn) {
          const size_t off_k = static_cast<size_t>(vattn) * layer_k_bytes_;
          const size_t off_v = static_cast<size_t>(vattn) * layer_v_bytes_;
          void* dst_k = reinterpret_cast<void*>(static_cast<uintptr_t>(dst.k_cache.dptr + off_k));
          const void* src_k =
              reinterpret_cast<const void*>(static_cast<uintptr_t>(src.k_cache.dptr + off_k));
          void* dst_v = reinterpret_cast<void*>(static_cast<uintptr_t>(dst.v_cache.dptr + off_v));
          const void* src_v =
              reinterpret_cast<const void*>(static_cast<uintptr_t>(src.v_cache.dptr + off_v));
          if (!rt_.copy_d2d_async(dst_k, src_k, live_k_bytes, err) ||
              !rt_.copy_d2d_async(dst_v, src_v, live_v_bytes, err)) {
            return false;
          }
        }
      }
    }
    dst.pos = src.pos;
    return true;
  }

  // -------------------------------------------------------------------------
  // Primitive 1 & Core Forward: Multimodal Sequence + Optional DoryTelemetry (z4/s3/s4/z3_full/h_final/L37)
  // -------------------------------------------------------------------------
  [[nodiscard]] bool forward_sequence_with_telemetry(
      int32_t slot,
      std::span<const int32_t> tokens,
      std::span<const Dory2MediaSpan> media_spans,
      int32_t loops,
      std::span<const int32_t> option_token_ids,
      bool compute_z3_full,
      std::vector<float>* out_last_logits,
      DoryTelemetryResult* out_telemetry,
      std::string& err,
      std::vector<std::vector<float>>* out_all_logits = nullptr,
      std::map<std::string, HessianSpace>* hessians = nullptr,
      bool linear_depth_weighting = false,
      const DoryHiddenCaptureOptions& hidden_capture = {}) {
    if (!loaded_) {
      err = "dory2: engine not loaded";
      return false;
    }
    if (slot < 0 || slot >= static_cast<int32_t>(slots_.size())) {
      err = "dory2: invalid slot index";
      return false;
    }
    if (loops < 1 || loops > 4) {
      err = "dory2: loops must be 1..4";
      return false;
    }
    if (option_token_ids.size() > kMaxOptionIds) {
      err = "dory2: option_token_ids exceeds max " + std::to_string(kMaxOptionIds);
      return false;
    }
    if (!validate_dory2_media_spans(tokens.size(), media_spans, err)) return false;
    if (tokens.empty()) return true;

    auto& sl = slots_[slot];
    if (sl.pos + static_cast<int32_t>(tokens.size()) > opts_.max_ctx) {
      err = "dory2: sequence exceeds max_ctx (" + std::to_string(opts_.max_ctx) + ")";
      return false;
    }
    if (!ensure_slot_pages(slot, sl.pos + static_cast<int32_t>(tokens.size()), err)) {
      return false;
    }

    const uint32_t n_opts = static_cast<uint32_t>(option_token_ids.size());
    if (n_opts > 0u) {
      if (!rt_.copy_h2d_async(d_opt_ids_.dev_void_ptr(), option_token_ids.data(),
                              n_opts * sizeof(int32_t), err)) {
        return false;
      }
    }

    const bool want_tel = (out_telemetry != nullptr);
    const bool want_z3 = want_tel && compute_z3_full && (loops >= 2) && (n_opts > 0u);
    const bool want_last_hidden = want_tel && hidden_capture.capture_last_hidden;
    const bool want_l37_mean = want_tel && hidden_capture.capture_l37_mean;
    const size_t l37_start =
        (hidden_capture.l37_pool_end > hidden_capture.l37_pool_start &&
         hidden_capture.l37_pool_start < tokens.size())
            ? hidden_capture.l37_pool_start
            : 0u;
    const size_t l37_end =
        (hidden_capture.l37_pool_end > hidden_capture.l37_pool_start &&
         hidden_capture.l37_pool_start < tokens.size())
            ? std::min(hidden_capture.l37_pool_end, tokens.size())
            : tokens.size();
    std::vector<double> l37_sum(want_l37_mean ? 3072u : 0u, 0.0);
    size_t l37_count = 0u;
    std::vector<float> h_final_host;
    const int32_t total = static_cast<int32_t>(tokens.size());
    std::vector<float> host_emb;
    size_t span_idx = 0u;
    Dory2BiweaveMultimodal::ScopedScatterClear mm_clear_guard{&biweave_mm_};

    for (int32_t off = 0; off < total; off += opts_.max_chunk) {
      const int32_t chunk = std::min(opts_.max_chunk, total - off);
      const bool is_last_chunk = (off + chunk == total);

      // 1. Gather hard-token embeddings OR scatter soft-token embeddings on host & upload.
      host_emb.resize(static_cast<size_t>(chunk) * 3072u);
      for (int32_t t = 0; t < chunk; ++t) {
        const size_t seq_pos = static_cast<size_t>(off + t);
        while (span_idx < media_spans.size() &&
               seq_pos >= static_cast<size_t>(media_spans[span_idx].soft_start) +
                              media_spans[span_idx].soft_len) {
          ++span_idx;
        }
        float* row_dst = host_emb.data() + static_cast<size_t>(t) * 3072u;
        if (span_idx < media_spans.size() &&
            seq_pos >= static_cast<size_t>(media_spans[span_idx].soft_start) &&
            seq_pos < static_cast<size_t>(media_spans[span_idx].soft_start) +
                          media_spans[span_idx].soft_len) {
          const size_t rel = seq_pos - static_cast<size_t>(media_spans[span_idx].soft_start);
          std::memcpy(row_dst, media_spans[span_idx].embeddings + rel * 3072u,
                      3072u * sizeof(float));
        } else {
          const int32_t tok = tokens[seq_pos];
          if (tok < 0 || tok >= cfg_.vocab_size) {
            err = "dory2: token id out of range: " + std::to_string(tok);
            return false;
          }
          gather_embedding_row(tok, row_dst);
        }
      }
      if (biweave_mm_.has_pending_scatter()) {
        if (!biweave_mm_.apply_chunk_scatter(host_emb.data(), off, chunk, total, cfg_.hidden_size, err)) {
          return false;
        }
      }
      if (!rt_.copy_h2d_async(d_hidden_.dev_void_ptr(), host_emb.data(),
                              host_emb.size() * sizeof(float), err)) {
        return false;
      }
      if (chunk == 1) {
        const uint32_t upos = static_cast<uint32_t>(sl.pos);
        if (!rt_.copy_h2d_async(d_batch_slots_.dev_void_ptr(), &slot, sizeof(int32_t), err) ||
            !rt_.copy_h2d_async(d_batch_pos_.dev_void_ptr(), &upos, sizeof(uint32_t), err)) {
          return false;
        }
      }

      const bool capture_s3_s4 = is_last_chunk && want_tel && (loops >= 2);
      const bool do_z3_probe = is_last_chunk && want_z3;
      uint32_t l37_local_start = 0u;
      uint32_t l37_local_count = 0u;
      if (want_l37_mean) {
        const size_t c_lo = static_cast<size_t>(off);
        const size_t c_hi = c_lo + static_cast<size_t>(chunk);
        const size_t ov_lo = std::max(c_lo, l37_start);
        const size_t ov_hi = std::min(c_hi, l37_end);
        if (ov_hi > ov_lo) {
          l37_local_start = static_cast<uint32_t>(ov_lo - c_lo);
          l37_local_count = static_cast<uint32_t>(ov_hi - ov_lo);
        }
      }
      std::vector<float> h37_chunk;
      if (!run_chunk_gpu(sl, slot, chunk, sl.pos, loops, capture_s3_s4, do_z3_probe, n_opts,
                         hessians, linear_depth_weighting, err,
                         l37_local_count > 0u ? &h37_chunk : nullptr,
                         l37_local_start, l37_local_count)) {
        return false;
      }
      sl.pos += chunk;

      if (l37_local_count > 0u && h37_chunk.size() == static_cast<size_t>(l37_local_count) * 3072u) {
        for (uint32_t r = 0u; r < l37_local_count; ++r) {
          const float* row = h37_chunk.data() + static_cast<size_t>(r) * 3072u;
          for (size_t d = 0u; d < 3072u; ++d) l37_sum[d] += static_cast<double>(row[d]);
        }
        l37_count += l37_local_count;
      }
      if (is_last_chunk && want_last_hidden) {
        const void* h_ptr = ptr_off(d_hidden_, static_cast<size_t>(chunk - 1) * 3072u * sizeof(float));
        h_final_host.resize(3072u);
        if (!rt_.copy_d2h_async(h_final_host.data(), h_ptr, 3072u * sizeof(float), err)) {
          return false;
        }
      }

      if (out_all_logits != nullptr) {
        const size_t vocab = static_cast<size_t>(cfg_.vocab_size);
        if (hessians == nullptr && chunk > 1) {
          if (!ensure_batch_logits_buf(err)) return false;
          std::vector<float> tmp_logits(kBatchLogitsChunk * vocab);
          for (int32_t off_t = 0; off_t < chunk;
               off_t += static_cast<int32_t>(kBatchLogitsChunk)) {
            const uint32_t mb = static_cast<uint32_t>(
                std::min<int32_t>(static_cast<int32_t>(kBatchLogitsChunk), chunk - off_t));
            const void* h_ptr = ptr_off(d_hidden_, static_cast<size_t>(off_t) * 3072u * sizeof(float));
            if (!launch_linear(lm_head_, h_ptr, nullptr, d_batch_logits_.dev_void_ptr(),
                               mb, 0u, 0u, 0u, err) ||
                !rt_.copy_d2h(tmp_logits.data(), d_batch_logits_.dev_void_ptr(),
                              static_cast<size_t>(mb) * vocab * sizeof(float), err)) {
              return false;
            }
            for (uint32_t i = 0u; i < mb; ++i) {
              out_all_logits->emplace_back(tmp_logits.data() + static_cast<size_t>(i) * vocab,
                                           tmp_logits.data() + static_cast<size_t>(i + 1u) * vocab);
            }
          }
        } else {
          for (int32_t t = 0; t < chunk; ++t) {
            const void* h_ptr = ptr_off(d_hidden_, static_cast<size_t>(t) * 3072u * sizeof(float));
            if (hessians) {
              if (!record_hessian(*hessians, "lm_head.in_x", h_ptr, 1u, 3072u, err)) return false;
            }
            if (!launch_linear(lm_head_, h_ptr, nullptr, d_logits_.dev_void_ptr(),
                               1u, 0u, 0u, 0u, err)) {
              return false;
            }
            std::vector<float> lv(vocab);
            if (!rt_.copy_d2h(lv.data(), d_logits_.dev_void_ptr(), lv.size() * sizeof(float), err)) {
              return false;
            }
            out_all_logits->push_back(std::move(lv));
          }
        }
        if (is_last_chunk && out_last_logits != nullptr && !out_all_logits->empty()) {
          *out_last_logits = out_all_logits->back();
        }
      } else if (is_last_chunk && out_last_logits != nullptr) {
        const void* h_ptr = ptr_off(d_hidden_, static_cast<size_t>(chunk - 1) * 3072u * sizeof(float));
        if (hessians) {
          if (!record_hessian(*hessians, "lm_head.in_x", h_ptr, 1u, 3072u, err)) return false;
        }
        if (!launch_linear(lm_head_, h_ptr, nullptr, d_logits_.dev_void_ptr(),
                           1u, 0u, 0u, 0u, err)) {
          return false;
        }
        out_last_logits->resize(static_cast<size_t>(cfg_.vocab_size));
        if (!rt_.copy_d2h(out_last_logits->data(), d_logits_.dev_void_ptr(),
                          out_last_logits->size() * sizeof(float), err)) {
          return false;
        }
      } else if (is_last_chunk && want_tel && n_opts > 0u) {
        const void* h_ptr = ptr_off(d_hidden_, static_cast<size_t>(chunk - 1) * 3072u * sizeof(float));
        if (!launch_option_logits(h_ptr, n_opts, d_z4_opt_logits_.dev_void_ptr(),
                                  d_logits_.dev_void_ptr(), err)) {
          return false;
        }
      } else if (hessians) {
        if (!record_hessian(*hessians, "lm_head.in_x", d_hidden_.dev_void_ptr(),
                            static_cast<uint32_t>(chunk), 3072u, err)) {
          return false;
        }
      }
    }

    if (!rt_.synchronize(err)) return false;

    if (want_tel) {
      DoryTelemetryResult tel{};
      tel.valid = true;
      tel.loops = loops;
      tel.option_token_ids.assign(option_token_ids.begin(), option_token_ids.end());

      if (loops >= 2) {
        std::array<float, 3072> s3{}, s4{};
        if (!rt_.copy_d2h(s3.data(), d_s3_last_.dev_void_ptr(), sizeof(s3), err) ||
            !rt_.copy_d2h(s4.data(), d_s4_last_.dev_void_ptr(), sizeof(s4), err)) {
          return false;
        }
        compute_s3_s4_metrics(s3.data(), s4.data(), tel.loop_delta_norm, tel.cos_s3_s4);
      }

      if (want_last_hidden) {
        tel.h_final = std::move(h_final_host);
        tel.last_hidden = tel.h_final;
      }
      if (want_l37_mean && l37_count > 0u) {
        tel.l37_mean_hidden.resize(3072u);
        const double inv_n = 1.0 / static_cast<double>(l37_count);
        for (size_t d = 0u; d < 3072u; ++d) {
          tel.l37_mean_hidden[d] = static_cast<float>(l37_sum[d] * inv_n);
        }
      }

      if (n_opts > 0u) {
        tel.z4_options.resize(n_opts);
        if (out_last_logits != nullptr) {
          for (uint32_t i = 0; i < n_opts; ++i) {
            const int32_t tok = option_token_ids[i];
            tel.z4_options[i] = (tok >= 0 && tok < cfg_.vocab_size)
                                    ? (*out_last_logits)[static_cast<size_t>(tok)]
                                    : -1e30f;
          }
        } else if (can_fast_gather_options()) {
          if (!rt_.copy_d2h(tel.z4_options.data(), d_z4_opt_logits_.dev_void_ptr(),
                            n_opts * sizeof(float), err)) {
            return false;
          }
        } else {
          std::vector<float> full(static_cast<size_t>(cfg_.vocab_size));
          if (!rt_.copy_d2h(full.data(), d_logits_.dev_void_ptr(), full.size() * sizeof(float), err)) {
            return false;
          }
          for (uint32_t i = 0; i < n_opts; ++i) {
            const int32_t tok = option_token_ids[i];
            tel.z4_options[i] = (tok >= 0 && tok < cfg_.vocab_size) ? full[static_cast<size_t>(tok)] : -1e30f;
          }
        }

        if (want_z3) {
          tel.has_z3_full = true;
          tel.z3_full_options.resize(n_opts);
          if (can_fast_gather_options()) {
            if (!rt_.copy_d2h(tel.z3_full_options.data(), d_z3_opt_logits_.dev_void_ptr(),
                              n_opts * sizeof(float), err)) {
              return false;
            }
          } else {
            std::vector<float> full(static_cast<size_t>(cfg_.vocab_size));
            if (!rt_.copy_d2h(full.data(), d_z3_full_logits_.dev_void_ptr(), full.size() * sizeof(float), err)) {
              return false;
            }
            for (uint32_t i = 0; i < n_opts; ++i) {
              const int32_t tok = option_token_ids[i];
              tel.z3_full_options[i] = (tok >= 0 && tok < cfg_.vocab_size) ? full[static_cast<size_t>(tok)] : -1e30f;
            }
          }
        }
      }
      *out_telemetry = std::move(tel);
    }
    return true;
  }

  [[nodiscard]] bool forward_tokens_with_telemetry(
      int32_t slot,
      std::span<const int32_t> tokens,
      int32_t loops,
      std::span<const int32_t> option_token_ids,
      bool compute_z3_full,
      std::vector<float>* out_last_logits,
      DoryTelemetryResult* out_telemetry,
      std::string& err,
      std::vector<std::vector<float>>* out_all_logits = nullptr,
      std::map<std::string, HessianSpace>* hessians = nullptr,
      bool linear_depth_weighting = false,
      const DoryHiddenCaptureOptions& hidden_capture = {}) {
    return forward_sequence_with_telemetry(
        slot, tokens, {}, loops, option_token_ids, compute_z3_full,
        out_last_logits, out_telemetry, err, out_all_logits, hessians,
        linear_depth_weighting, hidden_capture);
  }

  [[nodiscard]] bool forward_tokens_with_telemetry(
      int32_t slot,
      std::span<const int32_t> tokens,
      int32_t loops,
      std::span<const int32_t> option_token_ids,
      bool compute_z3_full,
      std::vector<float>* out_last_logits,
      DoryTelemetryResult* out_telemetry,
      std::string& err,
      std::vector<std::vector<float>>* out_all_logits,
      std::map<std::string, HessianSpace>* hessians,
      bool linear_depth_weighting,
      bool return_hidden) {
    DoryHiddenCaptureOptions hcap{};
    hcap.capture_last_hidden = return_hidden;
    return forward_sequence_with_telemetry(
        slot, tokens, {}, loops, option_token_ids, compute_z3_full,
        out_last_logits, out_telemetry, err, out_all_logits, hessians,
        linear_depth_weighting, hcap);
  }

  // Standard forward_tokens matching Dory2AqlEngine / Dory2ZeEngine signature.
  [[nodiscard]] bool forward_tokens(
      int32_t slot,
      std::span<const int32_t> tokens,
      int32_t loops,
      std::vector<float>* out_last_logits,
      std::vector<std::vector<float>>* out_all_logits,
      std::string& err,
      std::map<std::string, HessianSpace>* hessians = nullptr,
      bool linear_depth_weighting = false) {
    return forward_sequence_with_telemetry(
        slot, tokens, {}, loops, {}, false, out_last_logits, nullptr, err,
        out_all_logits, hessians, linear_depth_weighting);
  }

  // -------------------------------------------------------------------------
  // Batched Multi-Slot 1-Token Forward (with native CUDA Graph Replay!)
  // -------------------------------------------------------------------------
  [[nodiscard]] bool forward_batch_1tok(
      std::span<const BatchTokenItem> items,
      int32_t loops,
      std::vector<std::vector<float>>* out_logits,
      std::vector<DoryTelemetryResult>* out_telemetry,
      std::string& err) {
    if (out_logits) out_logits->clear();
    if (out_telemetry) out_telemetry->clear();
    if (items.empty()) return true;
    if (!loaded_) {
      err = "dory2: engine not loaded";
      return false;
    }
    if (loops < 1 || loops > 4) {
      err = "dory2: loops must be 1..4";
      return false;
    }
    const size_t B = items.size();
    if (B > static_cast<size_t>(opts_.max_chunk)) {
      err = "dory2: forward_batch_1tok batch size exceeds max_chunk";
      return false;
    }
    std::vector<uint8_t> seen(slots_.size(), 0u);
    for (size_t b = 0; b < B; ++b) {
      const auto& it = items[b];
      if (it.slot < 0 || it.slot >= static_cast<int32_t>(slots_.size())) {
        err = "dory2: invalid slot index in forward_batch_1tok";
        return false;
      }
      if (seen[static_cast<size_t>(it.slot)]) {
        err = "dory2: duplicate slot in forward_batch_1tok";
        return false;
      }
      seen[static_cast<size_t>(it.slot)] = 1u;
      if (it.token < 0 || it.token >= cfg_.vocab_size) {
        err = "dory2: token id out of range in forward_batch_1tok";
        return false;
      }
      if (slots_[static_cast<size_t>(it.slot)].pos + 1 > opts_.max_ctx) {
        err = "dory2: slot exceeds max_ctx in forward_batch_1tok";
        return false;
      }
      if (it.option_token_ids.size() > kMaxOptionIds) {
        err = "dory2: option_token_ids exceeds max in forward_batch_1tok";
        return false;
      }
    }
    if (use_elastic_kv()) {
      std::vector<std::pair<int32_t, int32_t>> reqs;
      reqs.reserve(B);
      for (size_t b = 0; b < B; ++b) {
        reqs.emplace_back(items[b].slot, slots_[static_cast<size_t>(items[b].slot)].pos + 1);
      }
      if (!ensure_batch_pages(reqs, err)) return false;
    }

    const bool want_tel = (out_telemetry != nullptr);
    bool any_z3 = false;
    bool any_h_final = false;
    std::vector<PackedSlice> slices;
    slices.reserve(B);
    std::vector<float> host_emb(B * 3072u);
    std::vector<int32_t> host_slots(B);
    std::vector<uint32_t> host_pos(B);
    std::vector<int32_t> host_rows(B);

    for (size_t b = 0; b < B; ++b) {
      const auto& it = items[b];
      const uint32_t pos = static_cast<uint32_t>(slots_[static_cast<size_t>(it.slot)].pos);
      gather_embedding_row(it.token, host_emb.data() + b * 3072u);
      host_slots[b] = it.slot;
      host_pos[b] = pos;
      host_rows[b] = static_cast<int32_t>(b);
      PackedSlice ps{};
      ps.item_idx = b;
      ps.slot = it.slot;
      ps.tok_off = static_cast<uint32_t>(b);
      ps.tok_len = 1u;
      ps.start_pos = pos;
      ps.is_final = true;
      ps.final_rank = static_cast<uint32_t>(b);
      ps.capture_s3_s4 = want_tel && (loops >= 2);
      ps.compute_z3_full = want_tel && it.compute_z3_full && (loops >= 2) && !it.option_token_ids.empty();
      ps.return_hidden = want_tel && it.return_hidden;
      if (ps.compute_z3_full) any_z3 = true;
      if (ps.return_hidden) any_h_final = true;
      slices.push_back(ps);
    }

    if (!rt_.copy_h2d_async(d_hidden_.dev_void_ptr(), host_emb.data(), host_emb.size() * sizeof(float), err) ||
        !rt_.copy_h2d_async(d_batch_slots_.dev_void_ptr(), host_slots.data(), B * sizeof(int32_t), err) ||
        !rt_.copy_h2d_async(d_batch_pos_.dev_void_ptr(), host_pos.data(), B * sizeof(uint32_t), err) ||
        !rt_.copy_h2d_async(d_batch_row_idx_.dev_void_ptr(), host_rows.data(), B * sizeof(int32_t), err)) {
      return false;
    }

    std::vector<std::vector<float>> z3_opts_out(B);
    if (!any_z3 && !no_cuda_graph_ && !catalyst_cuda::CudaRuntime::kprof_enabled()) {
      const uint32_t mode = (want_tel && loops >= 2) ? 2u : 1u;
      const uint64_t gkey = (static_cast<uint64_t>(loops) << 24u) | (static_cast<uint64_t>(B) << 4u) | mode;
      auto it_g = graph_cache_.find(gkey);
      if (it_g == graph_cache_.end()) {
        catalyst_cuda::PrebakedCudaSequence seq{};
        recording_graph_ = true;
        active_seq_ = &seq;
        const bool rec_ok = run_packed_chunk_gpu(
            slices, static_cast<uint32_t>(B), /*all_len1=*/true, loops,
            [&](size_t idx) { return items[idx].option_token_ids; },
            z3_opts_out, err);
        recording_graph_ = false;
        active_seq_ = nullptr;
        if (!rec_ok) return false;
        if (!rt_.capture_sequence(seq, err)) return false;
        it_g = graph_cache_.emplace(gkey, std::move(seq)).first;
      }
      if (!rt_.replay_sequence(it_g->second, /*wait=*/false, err)) return false;
    } else {
      if (!run_packed_chunk_gpu(
              slices, static_cast<uint32_t>(B), /*all_len1=*/true, loops,
              [&](size_t idx) { return items[idx].option_token_ids; },
              z3_opts_out, err)) {
        return false;
      }
    }

    for (size_t b = 0; b < B; ++b) {
      ++slots_[static_cast<size_t>(items[b].slot)].pos;
    }

    std::vector<float> h_final_all;
    if (any_h_final) {
      h_final_all.resize(B * 3072u);
      if (!rt_.copy_d2h_async(h_final_all.data(), d_hidden_.dev_void_ptr(),
                              B * 3072u * sizeof(float), err)) {
        return false;
      }
    }

    const size_t vocab = static_cast<size_t>(cfg_.vocab_size);
    if (out_logits != nullptr) {
      out_logits->resize(B);
      if (B == 1u) {
        if (!launch_linear(lm_head_, d_hidden_.dev_void_ptr(), nullptr, d_logits_.dev_void_ptr(),
                           1u, 0u, 0u, 0u, err)) {
          return false;
        }
        (*out_logits)[0].resize(vocab);
        if (!rt_.copy_d2h((*out_logits)[0].data(), d_logits_.dev_void_ptr(), vocab * sizeof(float), err)) {
          return false;
        }
      } else {
        if (!ensure_batch_logits_buf(err)) return false;
        std::vector<float> tmp_logits(kBatchLogitsChunk * vocab);
        for (size_t off = 0; off < B; off += kBatchLogitsChunk) {
          const uint32_t mb = static_cast<uint32_t>(std::min(kBatchLogitsChunk, B - off));
          const void* h_ptr = ptr_off(d_hidden_, off * 3072u * sizeof(float));
          if (!launch_linear(lm_head_, h_ptr, nullptr, d_batch_logits_.dev_void_ptr(),
                             mb, 0u, 0u, 0u, err) ||
              !rt_.copy_d2h(tmp_logits.data(), d_batch_logits_.dev_void_ptr(),
                            static_cast<size_t>(mb) * vocab * sizeof(float), err)) {
            return false;
          }
          for (uint32_t i = 0; i < mb; ++i) {
            (*out_logits)[off + i].assign(tmp_logits.data() + static_cast<size_t>(i) * vocab,
                                          tmp_logits.data() + static_cast<size_t>(i + 1u) * vocab);
          }
        }
      }
    }

    if (want_tel) {
      out_telemetry->resize(B);
      if (out_logits == nullptr) {
        if (!compute_packed_option_logits(
                slices, static_cast<uint32_t>(B),
                [&](size_t idx) { return items[idx].option_token_ids; },
                *out_telemetry, err)) {
          return false;
        }
      } else {
        for (size_t b = 0; b < B; ++b) {
          auto& tel = (*out_telemetry)[b];
          const auto opts = items[b].option_token_ids;
          tel.z4_options.resize(opts.size());
          for (size_t i = 0; i < opts.size(); ++i) {
            const int32_t tok = opts[i];
            tel.z4_options[i] = (tok >= 0 && tok < cfg_.vocab_size)
                                    ? (*out_logits)[b][static_cast<size_t>(tok)]
                                    : -1e30f;
          }
        }
      }
      std::vector<float> s3_all, s4_all;
      if (loops >= 2) {
        s3_all.resize(B * 3072u);
        s4_all.resize(B * 3072u);
        if (!rt_.copy_d2h(s3_all.data(), d_batch_s3_.dev_void_ptr(), B * 3072u * sizeof(float), err) ||
            !rt_.copy_d2h(s4_all.data(), d_batch_s4_.dev_void_ptr(), B * 3072u * sizeof(float), err)) {
          return false;
        }
      }
      if (!rt_.synchronize(err)) return false;
      for (size_t b = 0; b < B; ++b) {
        auto& tel = (*out_telemetry)[b];
        tel.valid = true;
        tel.loops = loops;
        tel.option_token_ids.assign(items[b].option_token_ids.begin(), items[b].option_token_ids.end());
        if (loops >= 2) {
          compute_s3_s4_metrics(s3_all.data() + b * 3072u, s4_all.data() + b * 3072u,
                                tel.loop_delta_norm, tel.cos_s3_s4);
        }
        if (slices[b].compute_z3_full) {
          tel.has_z3_full = true;
          tel.z3_full_options = std::move(z3_opts_out[b]);
        }
        if (slices[b].return_hidden) {
          tel.h_final.assign(h_final_all.data() + b * 3072u, h_final_all.data() + (b + 1u) * 3072u);
          tel.last_hidden = tel.h_final;
        }
      }
      return true;
    }
    return rt_.synchronize(err);
  }

  // -------------------------------------------------------------------------
  // Batched Multi-Slot Zero-Generated-Token Prompt Scoring (C=32 Rocket!)
  // -------------------------------------------------------------------------
  [[nodiscard]] bool flush_pending(std::string& err) {
    if (!loaded_) return true;
    return rt_.synchronize(err);
  }

  [[nodiscard]] bool score_batch_prompts(
      std::span<const BatchPromptItem> items,
      int32_t loops,
      std::vector<DoryTelemetryResult>& out_telemetry,
      std::string& err) {
    Dory2BiweaveMultimodal::ScopedScatterClear mm_guard{&biweave_mm_};
    out_telemetry.clear();
    if (items.empty()) return true;
    if (!loaded_) {
      err = "dory2: engine not loaded";
      return false;
    }
    if (loops < 1 || loops > 4) {
      err = "dory2: loops must be 1..4";
      return false;
    }
    if (biweave_mm_.has_pending_scatter() && items.size() != 1u) {
      err = "dory2: multimodal scatter requires single-item score_batch_prompts";
      return false;
    }
    const size_t B = items.size();
    std::vector<uint8_t> seen(slots_.size(), 0u);
    std::vector<std::vector<double>> l37_sums(B);
    std::vector<size_t> l37_counts(B, 0u);
    std::vector<size_t> l37_starts(B, 0u);
    std::vector<size_t> l37_ends(B, 0u);
    for (size_t b = 0; b < B; ++b) {
      const auto& it = items[b];
      if (it.tokens.empty()) {
        err = "dory2: empty token span in score_batch_prompts";
        return false;
      }
      if (it.slot < 0 || it.slot >= static_cast<int32_t>(slots_.size())) {
        err = "dory2: invalid slot index in score_batch_prompts";
        return false;
      }
      if (seen[static_cast<size_t>(it.slot)]) {
        err = "dory2: duplicate slot in score_batch_prompts";
        return false;
      }
      seen[static_cast<size_t>(it.slot)] = 1u;
      if (slots_[static_cast<size_t>(it.slot)].pos + static_cast<int32_t>(it.tokens.size()) > opts_.max_ctx) {
        err = "dory2: slot exceeds max_ctx in score_batch_prompts";
        return false;
      }
      if (it.option_token_ids.size() > kMaxOptionIds) {
        err = "dory2: option_token_ids exceeds max in score_batch_prompts";
        return false;
      }
      if (!validate_dory2_media_spans(it.tokens.size(), it.media_spans, err)) return false;
      if (it.capture_l37_mean) {
        l37_sums[b].assign(3072u, 0.0);
        const bool has_span =
            (it.l37_pool_end > it.l37_pool_start && it.l37_pool_start < it.tokens.size());
        l37_starts[b] = has_span ? it.l37_pool_start : 0u;
        l37_ends[b] = has_span ? std::min(it.l37_pool_end, it.tokens.size()) : it.tokens.size();
      }
    }
    if (use_elastic_kv()) {
      std::vector<std::pair<int32_t, int32_t>> reqs;
      reqs.reserve(B);
      for (size_t b = 0; b < B; ++b) {
        reqs.emplace_back(
            items[b].slot,
            slots_[static_cast<size_t>(items[b].slot)].pos +
                static_cast<int32_t>(items[b].tokens.size()));
      }
      if (!ensure_batch_pages(reqs, err)) return false;
    }

    out_telemetry.assign(B, DoryTelemetryResult{});
    for (size_t b = 0; b < B; ++b) {
      out_telemetry[b].loops = loops;
      out_telemetry[b].option_token_ids.assign(items[b].option_token_ids.begin(),
                                               items[b].option_token_ids.end());
    }

    std::vector<size_t> consumed(B, 0u);
    const size_t max_chunk = static_cast<size_t>(opts_.max_chunk);
    std::vector<float> host_emb;

    for (;;) {
      std::vector<size_t> active;
      size_t total_rem = 0u;
      for (size_t b = 0; b < B; ++b) {
        const size_t rem = items[b].tokens.size() - consumed[b];
        if (rem > 0u) {
          active.push_back(b);
          total_rem += rem;
        }
      }
      if (active.empty()) break;

      const size_t n_pack = std::min(active.size(), max_chunk);
      std::vector<size_t> take(n_pack, 0u);
      if (total_rem <= max_chunk) {
        for (size_t i = 0; i < n_pack; ++i) {
          take[i] = items[active[i]].tokens.size() - consumed[active[i]];
        }
      } else {
        const size_t fair = std::max<size_t>(1u, max_chunk / n_pack);
        size_t used = 0u;
        for (size_t i = 0; i < n_pack; ++i) {
          const size_t rem = items[active[i]].tokens.size() - consumed[active[i]];
          take[i] = std::min(rem, fair);
          used += take[i];
        }
        for (size_t i = 0; i < n_pack && used < max_chunk; ++i) {
          const size_t rem = items[active[i]].tokens.size() - consumed[active[i]];
          const size_t add = std::min(rem - take[i], max_chunk - used);
          take[i] += add;
          used += add;
        }
      }

      uint32_t tok_cursor = 0u;
      for (size_t i = 0; i < n_pack; ++i) tok_cursor += static_cast<uint32_t>(take[i]);
      host_emb.resize(static_cast<size_t>(tok_cursor) * 3072u);

      std::vector<PackedSlice> slices;
      slices.reserve(n_pack);
      std::vector<int32_t> host_slots(n_pack);
      std::vector<uint32_t> host_pos(n_pack);
      std::vector<int32_t> host_rows;
      host_rows.reserve(n_pack);
      tok_cursor = 0u;
      bool all_len1 = true;
      uint32_t n_finals = 0u;
      bool any_h_final = false;
      bool any_l37_in_chunk = false;
      std::vector<size_t> slice_seq_off(n_pack, 0u);

      for (size_t i = 0; i < n_pack; ++i) {
        const size_t b = active[i];
        const auto& it = items[b];
        const uint32_t len = static_cast<uint32_t>(take[i]);
        if (len != 1u) all_len1 = false;
        const uint32_t start_pos = static_cast<uint32_t>(slots_[static_cast<size_t>(it.slot)].pos);
        const bool is_fin = (consumed[b] + len == it.tokens.size());
        slice_seq_off[i] = consumed[b];
        if (it.capture_l37_mean) {
          const size_t ov_lo = std::max(consumed[b], l37_starts[b]);
          const size_t ov_hi = std::min(consumed[b] + len, l37_ends[b]);
          if (ov_hi > ov_lo) any_l37_in_chunk = true;
        }
        size_t sp_idx = 0u;
        for (uint32_t t = 0u; t < len; ++t) {
          const size_t seq_pos = consumed[b] + t;
          float* row_dst = host_emb.data() + static_cast<size_t>(tok_cursor + t) * 3072u;
          while (sp_idx < it.media_spans.size() &&
                 seq_pos >= static_cast<size_t>(it.media_spans[sp_idx].soft_start) +
                                it.media_spans[sp_idx].soft_len) {
            ++sp_idx;
          }
          if (sp_idx < it.media_spans.size() &&
              seq_pos >= static_cast<size_t>(it.media_spans[sp_idx].soft_start) &&
              seq_pos < static_cast<size_t>(it.media_spans[sp_idx].soft_start) +
                            it.media_spans[sp_idx].soft_len) {
            const size_t rel = seq_pos - static_cast<size_t>(it.media_spans[sp_idx].soft_start);
            std::memcpy(row_dst, it.media_spans[sp_idx].embeddings + rel * 3072u,
                        3072u * sizeof(float));
          } else {
            const int32_t tok = it.tokens[seq_pos];
            if (tok < 0 || tok >= cfg_.vocab_size) {
              err = "dory2: token id out of range in score_batch_prompts";
              return false;
            }
            gather_embedding_row(tok, row_dst);
          }
        }
        if (biweave_mm_.has_pending_scatter()) {
          if (!biweave_mm_.apply_chunk_scatter(
                  host_emb.data() + static_cast<size_t>(tok_cursor) * 3072u,
                  static_cast<int32_t>(consumed[b]),
                  static_cast<int32_t>(len),
                  static_cast<int32_t>(it.tokens.size()),
                  cfg_.hidden_size,
                  err)) {
            return false;
          }
        }
        host_slots[i] = it.slot;
        host_pos[i] = start_pos;
        PackedSlice ps{};
        ps.item_idx = b;
        ps.slot = it.slot;
        ps.tok_off = tok_cursor;
        ps.tok_len = len;
        ps.start_pos = start_pos;
        ps.is_final = is_fin;
        ps.capture_s3_s4 = is_fin && (loops >= 2);
        ps.compute_z3_full = is_fin && it.compute_z3_full && (loops >= 2) && !it.option_token_ids.empty();
        ps.return_hidden = is_fin && it.return_hidden;
        if (is_fin) {
          ps.final_rank = n_finals;
          host_rows.push_back(static_cast<int32_t>(tok_cursor + len - 1u));
          ++n_finals;
          if (ps.return_hidden) any_h_final = true;
        }
        slices.push_back(ps);
        tok_cursor += len;
      }

      if (!rt_.copy_h2d_async(d_hidden_.dev_void_ptr(), host_emb.data(), host_emb.size() * sizeof(float), err) ||
          !rt_.copy_h2d_async(d_batch_slots_.dev_void_ptr(), host_slots.data(), n_pack * sizeof(int32_t), err) ||
          !rt_.copy_h2d_async(d_batch_pos_.dev_void_ptr(), host_pos.data(), n_pack * sizeof(uint32_t), err)) {
        return false;
      }
      if (n_finals > 0u) {
        if (!rt_.copy_h2d_async(d_batch_row_idx_.dev_void_ptr(), host_rows.data(),
                                static_cast<size_t>(n_finals) * sizeof(int32_t), err)) {
          return false;
        }
      }

      std::vector<std::vector<float>> z3_opts_out(B);
      std::vector<float> h37_all;
      if (!run_packed_chunk_gpu(
              slices, tok_cursor, all_len1, loops,
              [&](size_t idx) { return items[idx].option_token_ids; },
              z3_opts_out, err, any_l37_in_chunk ? &h37_all : nullptr)) {
        return false;
      }
      for (const auto& ps : slices) {
        slots_[static_cast<size_t>(ps.slot)].pos += static_cast<int32_t>(ps.tok_len);
        consumed[ps.item_idx] += ps.tok_len;
      }

      if (any_l37_in_chunk && h37_all.size() == static_cast<size_t>(tok_cursor) * 3072u) {
        for (size_t i = 0; i < slices.size(); ++i) {
          const auto& ps = slices[i];
          const size_t b = ps.item_idx;
          if (!items[b].capture_l37_mean) continue;
          const size_t s_lo = slice_seq_off[i];
          const size_t s_hi = s_lo + ps.tok_len;
          const size_t ov_lo = std::max(s_lo, l37_starts[b]);
          const size_t ov_hi = std::min(s_hi, l37_ends[b]);
          for (size_t p = ov_lo; p < ov_hi; ++p) {
            const size_t row_idx = ps.tok_off + (p - s_lo);
            const float* row = h37_all.data() + row_idx * 3072u;
            for (size_t d = 0u; d < 3072u; ++d) {
              l37_sums[b][d] += static_cast<double>(row[d]);
            }
            ++l37_counts[b];
          }
        }
      }

      if (n_finals > 0u) {
        std::vector<float> h_final_all;
        if (any_h_final) {
          if (!launch_k(*k_gather_rows_f32_, n_finals, 1u, 1u, 256u, 1u, 1u, err,
                        d_hidden_.dev_void_ptr(), d_batch_row_idx_.dev_void_ptr(),
                        d_batch_h_final_.dev_void_ptr(), n_finals, uint32_t{3072u})) {
            return false;
          }
          h_final_all.resize(static_cast<size_t>(n_finals) * 3072u);
          if (!rt_.copy_d2h_async(h_final_all.data(), d_batch_h_final_.dev_void_ptr(),
                                  h_final_all.size() * sizeof(float), err)) {
            return false;
          }
        }
        if (!compute_packed_option_logits(
                slices, tok_cursor,
                [&](size_t idx) { return items[idx].option_token_ids; },
                out_telemetry, err)) {
          return false;
        }
        std::vector<float> s3_all, s4_all;
        if (loops >= 2) {
          s3_all.resize(static_cast<size_t>(n_finals) * 3072u);
          s4_all.resize(static_cast<size_t>(n_finals) * 3072u);
          if (!rt_.copy_d2h(s3_all.data(), d_batch_s3_.dev_void_ptr(), s3_all.size() * sizeof(float), err) ||
              !rt_.copy_d2h(s4_all.data(), d_batch_s4_.dev_void_ptr(), s4_all.size() * sizeof(float), err)) {
            return false;
          }
        }
        if (!rt_.synchronize(err)) return false;
        for (const auto& ps : slices) {
          if (!ps.is_final) continue;
          auto& tel = out_telemetry[ps.item_idx];
          tel.valid = true;
          if (loops >= 2) {
            compute_s3_s4_metrics(s3_all.data() + static_cast<size_t>(ps.final_rank) * 3072u,
                                  s4_all.data() + static_cast<size_t>(ps.final_rank) * 3072u,
                                  tel.loop_delta_norm, tel.cos_s3_s4);
          }
          if (ps.compute_z3_full) {
            tel.has_z3_full = true;
            tel.z3_full_options = std::move(z3_opts_out[ps.item_idx]);
          }
          if (ps.return_hidden) {
            const float* src_h = h_final_all.data() + static_cast<size_t>(ps.final_rank) * 3072u;
            tel.h_final.assign(src_h, src_h + 3072u);
            tel.last_hidden = tel.h_final;
          }
          if (items[ps.item_idx].capture_l37_mean && l37_counts[ps.item_idx] > 0u) {
            tel.l37_mean_hidden.resize(3072u);
            const double inv_n = 1.0 / static_cast<double>(l37_counts[ps.item_idx]);
            for (size_t d = 0u; d < 3072u; ++d) {
              tel.l37_mean_hidden[d] = static_cast<float>(l37_sums[ps.item_idx][d] * inv_n);
            }
          }
        }
      } else {
        if (!rt_.synchronize(err)) return false;
      }
    }
    return true;
  }

  // Fast single-token greedy decode step (CUDA Graph replayed across ALL slots & ALL positions!).
  [[nodiscard]] bool decode_token_argmax(
      int32_t slot, int32_t token, int32_t loops, int32_t& out_next_token, std::string& err) {
    if (!loaded_ || slot < 0 || slot >= static_cast<int32_t>(slots_.size())) {
      err = "dory2: invalid engine/slot";
      return false;
    }
    auto& sl = slots_[slot];
    if (sl.pos >= opts_.max_ctx) {
      err = "dory2: context full";
      return false;
    }
    if (!ensure_slot_pages(slot, sl.pos + 1, err)) {
      return false;
    }
    std::array<float, 3072> emb{};
    gather_embedding_row(token, emb.data());
    const uint32_t upos = static_cast<uint32_t>(sl.pos);
    if (!rt_.copy_h2d_async(d_hidden_.dev_void_ptr(), emb.data(), sizeof(emb), err) ||
        !rt_.copy_h2d_async(d_batch_slots_.dev_void_ptr(), &slot, sizeof(int32_t), err) ||
        !rt_.copy_h2d_async(d_batch_pos_.dev_void_ptr(), &upos, sizeof(uint32_t), err)) {
      return false;
    }

    auto emit_body_and_argmax = [&]() -> bool {
      if (!run_chunk_gpu(sl, slot, 1, sl.pos, loops, false, false, 0u, nullptr, false, err)) {
        return false;
      }
      if (!launch_linear(lm_head_, d_hidden_.dev_void_ptr(), nullptr, d_logits_.dev_void_ptr(),
                         1u, 0u, 0u, 0u, err)) {
        return false;
      }
      return launch_k(*k_argmax_, 1u, 1u, 1u, 256u, 1u, 1u, err,
                      d_logits_.dev_void_ptr(), d_argmax_.dev_void_ptr(),
                      static_cast<uint32_t>(cfg_.vocab_size));
    };

    if (!no_cuda_graph_ && !catalyst_cuda::CudaRuntime::kprof_enabled()) {
      const uint64_t gkey = (static_cast<uint64_t>(loops) << 24u) | (1ull << 4u) | 0u;
      auto it_g = graph_cache_.find(gkey);
      if (it_g == graph_cache_.end()) {
        catalyst_cuda::PrebakedCudaSequence seq{};
        recording_graph_ = true;
        active_seq_ = &seq;
        const bool rec_ok = emit_body_and_argmax();
        recording_graph_ = false;
        active_seq_ = nullptr;
        if (!rec_ok) return false;
        if (!rt_.capture_sequence(seq, err)) return false;
        it_g = graph_cache_.emplace(gkey, std::move(seq)).first;
      }
      if (!rt_.replay_sequence(it_g->second, /*wait=*/false, err)) return false;
    } else {
      if (!emit_body_and_argmax()) return false;
    }
    ++sl.pos;
    return rt_.copy_d2h(&out_next_token, d_argmax_.dev_void_ptr(), sizeof(int32_t), err);
  }

  // Wave-2.5 Roofline: Dedicated on-device GPU-resident speculative checkpoint (ZERO PCIe x1
  // host-RAM spill, 2.43x smaller D2D copy on draft_loops=1 rewind!) + CUDA-Graph M=2..8 verify!
  void spec_clear_checkpoint(int32_t slot) noexcept {
    if (slot < 0 || spec_slot_ == slot) {
      spec_active_ = false;
      spec_slot_ = -1;
      spec_base_pos_ = 0;
      spec_draft_loops_ = 1;
    }
  }

  [[nodiscard]] bool ensure_spec_buffers(std::string& err) {
    if (d_spec_gdp_s_.valid() && d_spec_gdp_conv_.valid()) return true;
    const size_t bytes_s = static_cast<size_t>(kNumVirtualGdp) * kGdpSFloats * sizeof(float);
    const size_t bytes_c = static_cast<size_t>(kNumVirtualGdp) * kGdpConvFloats * sizeof(float);
    if (!alloc_vram(bytes_s, d_spec_gdp_s_, err) ||
        !alloc_vram(bytes_c, d_spec_gdp_conv_, err)) {
      return false;
    }
    scratch_vram_bytes_ += d_spec_gdp_s_.size + d_spec_gdp_conv_.size;
    return true;
  }

  [[nodiscard]] bool spec_save_checkpoint(int32_t slot, int32_t draft_loops, std::string& err) {
    if (!loaded_ || slot < 0 || slot >= static_cast<int32_t>(slots_.size())) {
      err = "dory2-cuda: invalid slot in spec_save_checkpoint";
      return false;
    }
    if (!ensure_spec_buffers(err)) {
      // Fallback to snapshot_slot only if VRAM cannot fit dedicated 49 MiB buffer.
      int32_t out_p = 0;
      spec_active_ = false;
      return snapshot_slot(slot, "__w2_spec_s" + std::to_string(slot), out_p, err);
    }
    auto& sl = slots_[slot];
    const size_t bytes_s = static_cast<size_t>(kNumVirtualGdp) * kGdpSFloats * sizeof(float);
    const size_t bytes_c = static_cast<size_t>(kNumVirtualGdp) * kGdpConvFloats * sizeof(float);
    if (!rt_.copy_d2d_async(d_spec_gdp_s_.dev_void_ptr(), sl.gdp_s.dev_void_ptr(), bytes_s, err) ||
        !rt_.copy_d2d_async(d_spec_gdp_conv_.dev_void_ptr(), sl.gdp_conv.dev_void_ptr(), bytes_c, err)) {
      return false;
    }
    spec_active_ = true;
    spec_slot_ = slot;
    spec_base_pos_ = sl.pos;
    spec_draft_loops_ = std::clamp(draft_loops, 1, 2);
    return true;
  }

  [[nodiscard]] bool spec_rewind_to_checkpoint(
      int32_t slot, std::string& err, bool full_loop_restore = false) {
    if (!spec_active_ || spec_slot_ != slot) {
      int32_t out_p = 0;
      return rewind_slot(slot, "__w2_spec_s" + std::to_string(slot), out_p, err);
    }
    auto& sl = slots_[slot];
    if (full_loop_restore) {
      const size_t bytes_s = static_cast<size_t>(kNumVirtualGdp) * kGdpSFloats * sizeof(float);
      const size_t bytes_c = static_cast<size_t>(kNumVirtualGdp) * kGdpConvFloats * sizeof(float);
      if (!rt_.copy_d2d_async(sl.gdp_s.dev_void_ptr(), d_spec_gdp_s_.dev_void_ptr(), bytes_s, err) ||
          !rt_.copy_d2d_async(sl.gdp_conv.dev_void_ptr(), d_spec_gdp_conv_.dev_void_ptr(), bytes_c, err)) {
        return false;
      }
    } else {
      // Only restore slots touched by K=draft_loops: input [0..5] + rec [6..6+11*dl-1] + out [50..55].
      const size_t head_slots = static_cast<size_t>(6 + 11 * spec_draft_loops_);
      const size_t out_off_slots = 50u;
      const size_t out_slots = static_cast<size_t>(kNumVirtualGdp - 50);
      const size_t s_slot_b = kGdpSFloats * sizeof(float);
      const size_t c_slot_b = kGdpConvFloats * sizeof(float);
      if (!rt_.copy_d2d_async(sl.gdp_s.dev_void_ptr(), d_spec_gdp_s_.dev_void_ptr(),
                              head_slots * s_slot_b, err) ||
          !rt_.copy_d2d_async(ptr_off(sl.gdp_s, out_off_slots * s_slot_b),
                              ptr_off(d_spec_gdp_s_, out_off_slots * s_slot_b),
                              out_slots * s_slot_b, err) ||
          !rt_.copy_d2d_async(sl.gdp_conv.dev_void_ptr(), d_spec_gdp_conv_.dev_void_ptr(),
                              head_slots * c_slot_b, err) ||
          !rt_.copy_d2d_async(ptr_off(sl.gdp_conv, out_off_slots * c_slot_b),
                              ptr_off(d_spec_gdp_conv_, out_off_slots * c_slot_b),
                              out_slots * c_slot_b, err)) {
        return false;
      }
    }
    sl.pos = spec_base_pos_;
    return true;
  }

  // Wave-2.5 Roofline: Fast batched greedy verify with native CUDA Graph Replay for M=2..8!
  // Single cuGraphLaunch (<20 us CPU overhead instead of ~1,400 un-graphed launches on slow CPUs)
  // + single MR8 lm_head pass + device argmax (32-byte PCIe D2H readback!).
  [[nodiscard]] bool forward_tokens_argmax_batch(
      int32_t slot,
      std::span<const int32_t> tokens,
      int32_t loops,
      std::vector<int32_t>& out_argmax_ids,
      std::string& err) {
    out_argmax_ids.clear();
    if (tokens.empty()) return true;
    if (!loaded_ || slot < 0 || slot >= static_cast<int32_t>(slots_.size())) {
      err = "dory2: invalid engine/slot";
      return false;
    }
    if (loops < 1 || loops > 4) {
      err = "dory2: loops must be 1..4";
      return false;
    }
    auto& sl = slots_[slot];
    const int32_t total = static_cast<int32_t>(tokens.size());
    if (sl.pos + total > opts_.max_ctx) {
      err = "dory2: sequence exceeds max_ctx";
      return false;
    }
    for (int32_t tok : tokens) {
      if (tok < 0 || tok >= cfg_.vocab_size) {
        err = "dory2: token id out of range";
        return false;
      }
    }
    if (!ensure_batch_logits_buf(err)) return false;
    if (!ensure_slot_pages(slot, sl.pos + total, err)) return false;
    out_argmax_ids.resize(static_cast<size_t>(total));
    const uint32_t vocab = static_cast<uint32_t>(cfg_.vocab_size);
    const int32_t max_step = std::min<int32_t>(
        opts_.max_chunk, std::min<int32_t>(static_cast<int32_t>(kBatchLogitsChunk), 64));
    std::vector<float> emb_buf;
    for (int32_t off = 0; off < total; off += max_step) {
      const int32_t chunk = std::min<int32_t>(max_step, total - off);
      emb_buf.resize(static_cast<size_t>(chunk) * 3072u);
      for (int32_t i = 0; i < chunk; ++i) {
        gather_embedding_row(tokens[static_cast<size_t>(off + i)], emb_buf.data() + static_cast<size_t>(i) * 3072u);
      }
      if (!rt_.copy_h2d_async(d_hidden_.dev_void_ptr(), emb_buf.data(), emb_buf.size() * sizeof(float), err)) {
        return false;
      }
      const uint32_t mb = static_cast<uint32_t>(chunk);
      const bool can_graph_m =
          (chunk >= 1 && chunk <= 8 && !no_cuda_graph_ && !catalyst_cuda::CudaRuntime::kprof_enabled());
      if (can_graph_m) {
        std::array<int32_t, 8> h_slots{};
        std::array<uint32_t, 8> h_pos{};
        for (int32_t i = 0; i < chunk; ++i) {
          h_slots[static_cast<size_t>(i)] = slot;
          h_pos[static_cast<size_t>(i)] = static_cast<uint32_t>(sl.pos + i);
        }
        // Use synchronous copy_h2d for tiny 32-byte pageable stack arrays so cuMemcpyHtoDAsync
        // never reads freed/reused stack memory!
        if (!rt_.copy_h2d(d_batch_slots_.dev_void_ptr(), h_slots.data(),
                          static_cast<size_t>(chunk) * sizeof(int32_t), err) ||
            !rt_.copy_h2d(d_batch_pos_.dev_void_ptr(), h_pos.data(),
                          static_cast<size_t>(chunk) * sizeof(uint32_t), err)) {
          return false;
        }
        // Key includes slot because GDP scan/conv pointers are slot-specific; pos is 100% device-side!
        const uint64_t gkey = (1ull << 48u) | (static_cast<uint64_t>(slot) << 32u) |
                              (static_cast<uint64_t>(loops) << 24u) |
                              (static_cast<uint64_t>(chunk) << 4u) | 3u;
        auto it_g = graph_cache_.find(gkey);
        if (it_g == graph_cache_.end()) {
          catalyst_cuda::PrebakedCudaSequence seq{};
          recording_graph_ = true;
          active_seq_ = &seq;
          const bool ok =
              run_chunk_gpu(sl, slot, chunk, sl.pos, loops, false, false, 0u, nullptr,
                            /*use_batched_m1_state=*/true, err) &&
              launch_linear(lm_head_, d_hidden_.dev_void_ptr(), nullptr,
                            d_batch_logits_.dev_void_ptr(), mb, 0u, 0u, 0u, err) &&
              launch_k(*k_argmax_, mb, 1u, 1u, 256u, 1u, 1u, err,
                       d_batch_logits_.dev_void_ptr(), d_argmax_.dev_void_ptr(), vocab);
          recording_graph_ = false;
          active_seq_ = nullptr;
          if (!ok) return false;
          if (!rt_.capture_sequence(seq, err)) return false;
          it_g = graph_cache_.emplace(gkey, std::move(seq)).first;
        }
        if (!rt_.replay_sequence(it_g->second, false, err)) return false;
      } else {
        if (!run_chunk_gpu(sl, slot, chunk, sl.pos, loops, false, false, 0u, nullptr, false, err) ||
            !launch_linear(lm_head_, d_hidden_.dev_void_ptr(), nullptr,
                           d_batch_logits_.dev_void_ptr(), mb, 0u, 0u, 0u, err) ||
            !launch_k(*k_argmax_, mb, 1u, 1u, 256u, 1u, 1u, err,
                      d_batch_logits_.dev_void_ptr(), d_argmax_.dev_void_ptr(), vocab)) {
          return false;
        }
      }
      sl.pos += chunk;
      if (!rt_.copy_d2h(out_argmax_ids.data() + off, d_argmax_.dev_void_ptr(),
                        static_cast<size_t>(chunk) * sizeof(int32_t), err)) {
        return false;
      }
    }
    return true;
  }

  // -------------------------------------------------------------------------
  // 4. Built-in Host FP32 Oracle Parity Check (Text & Multimodal, K=1 & K=4)
  // -------------------------------------------------------------------------
  [[nodiscard]] bool run_parity_check(
      std::span<const int32_t> tokens,
      int32_t loops,
      std::vector<ParityPositionStats>& out_stats,
      std::string& err) {
    return run_multimodal_parity_check(tokens, {}, loops, out_stats, err);
  }

  [[nodiscard]] bool run_multimodal_parity_check(
      std::span<const int32_t> tokens,
      std::span<const Dory2MediaSpan> media_spans,
      int32_t loops,
      std::vector<ParityPositionStats>& out_stats,
      std::string& err) {
    out_stats.clear();
    if (source_mode_ == SourceMode::Gguf) {
      err = "parity-check against FP32 host oracle requires safetensors or weights-f32-dir";
      return false;
    }
    if (!validate_dory2_media_spans(tokens.size(), media_spans, err)) return false;
    if (!reset_slot(0, err)) return false;

    std::vector<std::vector<float>> gpu_logits;
    if (!forward_sequence_with_telemetry(
            0, tokens, media_spans, loops, {}, false, nullptr, nullptr, err, &gpu_logits)) {
      return false;
    }

    StockTensorLoader host_load = [this](const std::string& name, ShardTensor& t, std::string& e) -> bool {
      return load_host_tensor_f32(name, t.values, &t.shape, e);
    };
    auto embed_fn = [this](int32_t tok, float* dst, std::string& e) -> bool {
      if (tok < 0 || tok >= cfg_.vocab_size) {
        e = "dory2-cuda: token id out of range";
        return false;
      }
      gather_embedding_row(tok, dst);
      return true;
    };
    return compare_gpu_logits_against_host_fp32_oracle(
        cfg_, std::move(host_load), std::move(embed_fn),
        tokens, media_spans, loops, gpu_logits, out_stats, err);
  }

  // -------------------------------------------------------------------------
  // 5. Logit Dump (D2LG single-seq & D2L2 multi-seq) & Full-Vocab KLD / ΔPPL
  // -------------------------------------------------------------------------
  [[nodiscard]] bool dump_logits_binary(
      const std::string& path,
      std::span<const int32_t> tokens,
      int32_t loops,
      std::string& err) {
    if (!reset_slot(0, err)) return false;
    std::vector<std::vector<float>> all_logits;
    if (!forward_tokens(0, tokens, loops, nullptr, &all_logits, err)) return false;
    std::ofstream ofs(path, std::ios::binary);
    if (!ofs) {
      err = "dory2: cannot write logits dump: " + path;
      return false;
    }
    const char magic[4] = {'D', '2', 'L', 'G'};
    const uint32_t n_tok = static_cast<uint32_t>(tokens.size());
    const uint32_t vocab = static_cast<uint32_t>(cfg_.vocab_size);
    ofs.write(magic, 4);
    ofs.write(reinterpret_cast<const char*>(&n_tok), sizeof(n_tok));
    ofs.write(reinterpret_cast<const char*>(&vocab), sizeof(vocab));
    ofs.write(reinterpret_cast<const char*>(&loops), sizeof(loops));
    ofs.write(reinterpret_cast<const char*>(tokens.data()),
              static_cast<std::streamsize>(tokens.size() * sizeof(int32_t)));
    for (const auto& lv : all_logits) {
      ofs.write(reinterpret_cast<const char*>(lv.data()),
                static_cast<std::streamsize>(lv.size() * sizeof(float)));
    }
    if (!ofs) {
      err = "dory2: short write to logits dump: " + path;
      return false;
    }
    return true;
  }

  // Multi-sequence "D2L2" dump: resets Slot 0 before every sequence so KV/GDP state
  // never contaminates across independent prompts.
  [[nodiscard]] bool dump_logits_sequences(
      const std::string& path,
      const std::vector<std::vector<int32_t>>& sequences,
      int32_t loops,
      std::string& err) {
    if (sequences.empty()) {
      err = "dory2: dump_logits_sequences requires at least one sequence";
      return false;
    }
    for (size_t s = 0; s < sequences.size(); ++s) {
      if (sequences[s].empty()) {
        err = "dory2: empty sequence at index " + std::to_string(s);
        return false;
      }
    }
    std::ofstream ofs(path, std::ios::binary);
    if (!ofs) {
      err = "dory2: cannot write logits dump: " + path;
      return false;
    }
    const char magic[4] = {'D', '2', 'L', '2'};
    const uint32_t n_seqs = static_cast<uint32_t>(sequences.size());
    const uint32_t vocab = static_cast<uint32_t>(cfg_.vocab_size);
    ofs.write(magic, 4);
    ofs.write(reinterpret_cast<const char*>(&n_seqs), sizeof(n_seqs));
    ofs.write(reinterpret_cast<const char*>(&vocab), sizeof(vocab));
    ofs.write(reinterpret_cast<const char*>(&loops), sizeof(loops));
    for (const auto& seq : sequences) {
      const uint32_t len = static_cast<uint32_t>(seq.size());
      ofs.write(reinterpret_cast<const char*>(&len), sizeof(len));
      ofs.write(reinterpret_cast<const char*>(seq.data()),
                static_cast<std::streamsize>(seq.size() * sizeof(int32_t)));
    }
    for (const auto& seq : sequences) {
      if (!reset_slot(0, err)) return false;
      std::vector<std::vector<float>> seq_logits;
      if (!forward_tokens(0, seq, loops, nullptr, &seq_logits, err)) return false;
      for (const auto& lv : seq_logits) {
        ofs.write(reinterpret_cast<const char*>(lv.data()),
                  static_cast<std::streamsize>(lv.size() * sizeof(float)));
      }
    }
    if (!ofs) {
      err = "dory2: short write to multi-sequence logits dump: " + path;
      return false;
    }
    return true;
  }

  [[nodiscard]] bool eval_kld_against_ref(
      const std::string& ref_path,
      int32_t loops_override,
      KldEvalReport& out,
      std::string& err) {
    out = {};
    std::ifstream ifs(ref_path, std::ios::binary);
    if (!ifs) {
      err = "dory2: cannot open ref logits file: " + ref_path;
      return false;
    }
    char magic[4]{};
    uint32_t count_field = 0, vocab = 0;
    int32_t ref_loops = 1;
    ifs.read(magic, 4);
    ifs.read(reinterpret_cast<char*>(&count_field), sizeof(count_field));
    ifs.read(reinterpret_cast<char*>(&vocab), sizeof(vocab));
    ifs.read(reinterpret_cast<char*>(&ref_loops), sizeof(ref_loops));
    if (!ifs || vocab != static_cast<uint32_t>(cfg_.vocab_size) || count_field == 0u) {
      err = "dory2: invalid ref logits binary header: " + ref_path;
      return false;
    }

    std::vector<std::vector<int32_t>> sequences;
    if (std::memcmp(magic, "D2LG", 4) == 0) {
      sequences.resize(1);
      sequences[0].resize(count_field);
      ifs.read(reinterpret_cast<char*>(sequences[0].data()),
               static_cast<std::streamsize>(sequences[0].size() * sizeof(int32_t)));
      if (!ifs) {
        err = "dory2: truncated tokens in D2LG ref logits file";
        return false;
      }
    } else if (std::memcmp(magic, "D2L2", 4) == 0) {
      sequences.resize(count_field);
      for (uint32_t s = 0; s < count_field; ++s) {
        uint32_t len = 0;
        ifs.read(reinterpret_cast<char*>(&len), sizeof(len));
        if (!ifs || len == 0u) {
          err = "dory2: invalid sequence length in D2L2 ref logits file at seq " + std::to_string(s);
          return false;
        }
        sequences[s].resize(len);
        ifs.read(reinterpret_cast<char*>(sequences[s].data()),
                 static_cast<std::streamsize>(sequences[s].size() * sizeof(int32_t)));
        if (!ifs) {
          err = "dory2: truncated tokens in D2L2 ref logits file at seq " + std::to_string(s);
          return false;
        }
      }
    } else {
      err = "dory2: invalid ref logits binary magic (expected D2LG or D2L2): " + ref_path;
      return false;
    }

    const int32_t loops = (loops_override > 0) ? loops_override : ref_loops;
    std::vector<float> ref_row(vocab);
    double sum_kld = 0.0, max_kld = 0.0;
    uint64_t total_tokens = 0;
    uint64_t top1_hits = 0;
    double ref_nll_sum = 0.0, test_nll_sum = 0.0;
    uint64_t nll_count = 0;

    for (size_t s = 0; s < sequences.size(); ++s) {
      const auto& seq = sequences[s];
      if (!reset_slot(0, err)) return false;
      std::vector<std::vector<float>> test_logits;
      if (!forward_tokens(0, seq, loops, nullptr, &test_logits, err)) return false;

      for (size_t t = 0; t < seq.size(); ++t) {
        ifs.read(reinterpret_cast<char*>(ref_row.data()),
                 static_cast<std::streamsize>(vocab * sizeof(float)));
        if (!ifs) {
          err = "dory2: truncated logits in ref file at seq " + std::to_string(s) +
                " pos " + std::to_string(t);
          return false;
        }
        const auto& test_row = test_logits[t];
        double r_max = -1e300, q_max = -1e300;
        uint32_t r_top = 0, q_top = 0;
        for (uint32_t i = 0; i < vocab; ++i) {
          if (ref_row[i] > r_max) { r_max = ref_row[i]; r_top = i; }
          if (test_row[i] > q_max) { q_max = test_row[i]; q_top = i; }
        }
        if (r_top == q_top) ++top1_hits;
        double r_sum = 0.0, q_sum = 0.0;
        for (uint32_t i = 0; i < vocab; ++i) {
          r_sum += std::exp(static_cast<double>(ref_row[i]) - r_max);
          q_sum += std::exp(static_cast<double>(test_row[i]) - q_max);
        }
        const double r_lse = r_max + std::log(r_sum);
        const double q_lse = q_max + std::log(q_sum);
        double kld = 0.0;
        for (uint32_t i = 0; i < vocab; ++i) {
          const double log_p = static_cast<double>(ref_row[i]) - r_lse;
          const double log_q = static_cast<double>(test_row[i]) - q_lse;
          const double p = std::exp(log_p);
          if (p > 1e-30) kld += p * (log_p - log_q);
        }
        sum_kld += kld;
        max_kld = std::max(max_kld, kld);
        // Strictly intra-sequence NLL: never score cross-sequence boundaries.
        if (t + 1u < seq.size()) {
          const int32_t target = seq[t + 1u];
          ref_nll_sum += -(static_cast<double>(ref_row[target]) - r_lse);
          test_nll_sum += -(static_cast<double>(test_row[target]) - q_lse);
          ++nll_count;
        }
        ++total_tokens;
      }
    }

    out.n_tokens = static_cast<int32_t>(total_tokens);
    out.loops = loops;
    out.mean_kld = sum_kld / static_cast<double>(std::max<uint64_t>(1, total_tokens));
    out.max_kld = max_kld;
    out.top1_match_pct = 100.0 * static_cast<double>(top1_hits) /
                         static_cast<double>(std::max<uint64_t>(1, total_tokens));
    if (nll_count > 0) {
      out.ref_nll = ref_nll_sum / static_cast<double>(nll_count);
      out.test_nll = test_nll_sum / static_cast<double>(nll_count);
      out.ref_ppl = std::exp(out.ref_nll);
      out.test_ppl = std::exp(out.test_nll);
      out.delta_ppl = out.test_ppl - out.ref_ppl;
    }
    return true;
  }

  // -------------------------------------------------------------------------
  // 6. Calibration Hessian Collection (Diagonal + Block-128 across K=1..4)
  // -------------------------------------------------------------------------
  [[nodiscard]] bool collect_hessians(
      const std::string& out_dir,
      const std::vector<std::vector<int32_t>>& sequences,
      int32_t loops,
      std::string& err,
      bool linear_depth_weighting = false) {
    if (sequences.empty()) {
      err = "dory2: collect_hessians requires at least one token sequence";
      return false;
    }
    std::filesystem::create_directories(out_dir);
    std::map<std::string, HessianSpace> spaces;
    for (const auto& seq : sequences) {
      if (!reset_slot(0, err)) return false;
      if (!forward_tokens(0, seq, loops, nullptr, nullptr, err, &spaces, linear_depth_weighting)) {
        return false;
      }
    }

    // Write normalized FP32 .diag.f32 and .blk128.f32 files + manifest.json.
    std::ofstream man(out_dir + "/manifest.json");
    if (!man) {
      err = "dory2: cannot write Hessian manifest.json";
      return false;
    }
    man << "{\n  \"loops\": " << loops
        << ",\n  \"depth_weighting\": \"" << (linear_depth_weighting ? "linear" : "uniform")
        << "\",\n  \"spaces\": {\n";
    size_t idx = 0;
    for (const auto& [key, sp] : spaces) {
      const double denom = (sp.weighted_samples > 0.0)
                               ? sp.weighted_samples
                               : static_cast<double>(std::max<uint64_t>(1, sp.n_samples));
      const double inv_n = 1.0 / denom;
      std::vector<float> diag_f32(sp.diag.size());
      for (size_t i = 0; i < sp.diag.size(); ++i) {
        diag_f32[i] = static_cast<float>(sp.diag[i] * inv_n);
      }
      std::vector<float> blk_f32(sp.blk128.size());
      for (size_t i = 0; i < sp.blk128.size(); ++i) {
        blk_f32[i] = static_cast<float>(sp.blk128[i] * inv_n);
      }
      {
        std::ofstream df(out_dir + "/" + key + ".diag.f32", std::ios::binary);
        df.write(reinterpret_cast<const char*>(diag_f32.data()),
                 static_cast<std::streamsize>(diag_f32.size() * sizeof(float)));
        if (!df) { err = "dory2: failed writing diag for " + key; return false; }
      }
      {
        std::ofstream bf(out_dir + "/" + key + ".blk128.f32", std::ios::binary);
        bf.write(reinterpret_cast<const char*>(blk_f32.data()),
                 static_cast<std::streamsize>(blk_f32.size() * sizeof(float)));
        if (!bf) { err = "dory2: failed writing blk128 for " + key; return false; }
      }
      man << "    \"" << key << "\": {\"K\": " << sp.K << ", \"n_samples\": " << sp.n_samples
          << ", \"weighted_samples\": " << sp.weighted_samples
          << ", \"n_blocks128\": " << (sp.K / 128u) << "}"
          << (++idx < spaces.size() ? "," : "") << "\n";
    }
    man << "  }\n}\n";
    return static_cast<bool>(man);
  }

 private:
  enum class SourceMode : uint8_t { Safetensors = 0, F32Dir = 1, Gguf = 2 };
  enum class LayerKind : uint8_t { Gdp = 0, FullAttn = 1, Mlp = 2 };

  struct LayerDeviceWeights {
    LayerKind kind = LayerKind::Mlp;
    bool conditioned = false;
    catalyst_cuda::CudaDeviceBuffer norm_w;  // [3072] FP32

    // Linear attention (GDP) or Full attention or MLP projections
    DeviceMatrix q_proj;
    DeviceMatrix k_proj;
    DeviceMatrix v_proj;
    DeviceMatrix o_proj;   // out_proj (GDP) or o_proj (Attn)
    DeviceMatrix z_proj;
    DeviceMatrix a_proj;
    DeviceMatrix b_proj;
    DeviceMatrix up_proj;
    DeviceMatrix down_proj;

    // GDP small FP32 tensors
    catalyst_cuda::CudaDeviceBuffer conv_w;      // [11264, 4] FP32
    catalyst_cuda::CudaDeviceBuffer a_log;       // [96] FP32
    catalyst_cuda::CudaDeviceBuffer dt_bias;     // [96] FP32
    catalyst_cuda::CudaDeviceBuffer gdp_norm_w;  // [3072] FP32

    // Per-layer loop conditioning (layers 14..51):
    // down_proj [256, 3072], up_proj [3072, 256], plus precomputed FP32 mod vectors!
    // Recurrent layers store 10 states (K=1..4, d=0..K-1); output layers store 4 states (K=1..4).
    DeviceMatrix cond_down_proj;
    DeviceMatrix cond_up_proj;
    catalyst_cuda::CudaDeviceBuffer cond_gamma;         // [n_states, 3072] FP32
    catalyst_cuda::CudaDeviceBuffer cond_beta;          // [n_states, 3072] FP32
    catalyst_cuda::CudaDeviceBuffer cond_gate;          // [n_states, 3072] FP32
    catalyst_cuda::CudaDeviceBuffer cond_adapter_gate;  // [n_states, 256] FP32
  };

  struct SlotState {
    int32_t pos = 0;
    catalyst_cuda::CudaDeviceBuffer k_cache;   // [15, max_ctx, kv_k_row_bytes()] (FP16 2048B or TQ8 1040B)
    catalyst_cuda::CudaDeviceBuffer v_cache;   // [15, max_ctx, kv_v_row_bytes()] (FP16 2048B or TQ4 528B)
    catalyst_cuda::CudaDeviceBuffer gdp_s;     // [56, 96*64*32] FP32
    catalyst_cuda::CudaDeviceBuffer gdp_conv;  // [56, 3*11264] FP32
  };

  struct SlotSnapshot {
    int32_t slot = 0;
    int32_t pos = 0;
    bool on_device = false;
    catalyst_cuda::CudaDeviceBuffer gdp_s_dev{};
    catalyst_cuda::CudaDeviceBuffer gdp_conv_dev{};
    std::vector<float> gdp_s;
    std::vector<float> gdp_conv;
  };

  struct PackedSlice {
    size_t item_idx = 0;
    int32_t slot = 0;
    uint32_t tok_off = 0;
    uint32_t tok_len = 0;
    uint32_t start_pos = 0;
    uint32_t final_rank = 0;
    bool is_final = false;
    bool capture_s3_s4 = false;
    bool compute_z3_full = false;
    bool return_hidden = false;
  };

  static constexpr int32_t kNumVirtualAttn = 15;
  static constexpr int32_t kNumVirtualGdp = 56;
  static constexpr int32_t kOutGdpFirstSlot = 50;
  static constexpr int32_t kOutGdpCount = 6;
  static constexpr size_t kGdpSFloats = 96ull * 64ull * 32ull;
  static constexpr size_t kGdpConvFloats = 3ull * 11264ull;
  static constexpr size_t kMaxOptionIds = 1024u;
  static constexpr size_t kMaxBatchOpts = 4096u;
  static constexpr size_t kBatchLogitsChunk = 8u;

  static void compute_s3_s4_metrics(
      const float* s3, const float* s4, double& out_delta_norm, double& out_cos) noexcept {
    double dot = 0.0, n3 = 0.0, n4 = 0.0, diff2 = 0.0;
    for (size_t i = 0; i < 3072u; ++i) {
      const double a = static_cast<double>(s3[i]);
      const double b = static_cast<double>(s4[i]);
      dot += a * b;
      n3 += a * a;
      n4 += b * b;
      const double d = b - a;
      diff2 += d * d;
    }
    out_delta_norm = (n3 > 0.0) ? std::sqrt(diff2 / n3) : 0.0;
    out_cos = (n3 > 0.0 && n4 > 0.0) ? (dot / (std::sqrt(n3) * std::sqrt(n4))) : 1.0;
  }

  [[nodiscard]] bool ensure_batch_logits_buf(std::string& err) {
    if (d_batch_logits_.valid()) return true;
    const size_t bytes = kBatchLogitsChunk * static_cast<size_t>(cfg_.vocab_size) * sizeof(float);
    if (!alloc_vram(bytes, d_batch_logits_, err)) return false;
    scratch_vram_bytes_ += d_batch_logits_.size;
    return true;
  }

  template <typename... Args>
  [[nodiscard]] bool launch_k(
      const catalyst_cuda::CudaKernelInfo& k,
      uint32_t gx, uint32_t gy, uint32_t gz,
      uint16_t bx, uint16_t by, uint16_t bz,
      std::string& err,
      Args... args) {
    if (recording_graph_ && active_seq_ != nullptr) {
      catalyst_cuda::CudaDispatch d{};
      d.kernel = &k;
      d.gx = gx; d.gy = gy; d.gz = gz;
      d.bx = bx; d.by = by; d.bz = bz;
      d.arg_data_offset = static_cast<uint32_t>(active_seq_->arg_blob.size());
      d.arg_offsets_begin = static_cast<uint32_t>(active_seq_->arg_offsets.size());
      auto push_arg = [&](const auto& v) {
        using T = std::decay_t<decltype(v)>;
        const size_t align = std::max<size_t>(alignof(T), 8u);
        const size_t off = (active_seq_->arg_blob.size() + align - 1u) & ~(align - 1u);
        active_seq_->arg_blob.resize(off + sizeof(T));
        std::memcpy(active_seq_->arg_blob.data() + off, &v, sizeof(T));
        active_seq_->arg_offsets.push_back(static_cast<uint32_t>(off));
        ++d.arg_count;
      };
      (push_arg(args), ...);
      active_seq_->dispatches.push_back(d);
      return true;
    }
    auto tup = std::make_tuple(args...);
    return std::apply(
        [&](auto&... unpacked) -> bool {
          void* ptrs[sizeof...(Args)] = {static_cast<void*>(&unpacked)...};
          return rt_.launch_raw(k, gx, gy, gz, bx, by, bz, ptrs, err);
        },
        tup);
  }

  [[nodiscard]] static int32_t cond_state_index(int32_t loops, int32_t depth) noexcept {
    return (loops * (loops - 1)) / 2 + depth;  // 0..9
  }

  [[nodiscard]] static void* ptr_off(const catalyst_cuda::CudaDeviceBuffer& b, size_t byte_off) noexcept {
    return reinterpret_cast<void*>(static_cast<uintptr_t>(b.dptr + byte_off));
  }

  void free_snapshot(SlotSnapshot& snap) noexcept {
    if (snap.on_device && rt_.is_initialized()) {
      if (snap.gdp_s_dev.valid()) {
        const size_t sz = snap.gdp_s_dev.size;
        vram_allocated_bytes_ = (vram_allocated_bytes_ >= sz) ? (vram_allocated_bytes_ - sz) : 0u;
        scratch_vram_bytes_ = (scratch_vram_bytes_ >= sz) ? (scratch_vram_bytes_ - sz) : 0u;
        rt_.free_device(snap.gdp_s_dev);
      }
      if (snap.gdp_conv_dev.valid()) {
        const size_t sz = snap.gdp_conv_dev.size;
        vram_allocated_bytes_ = (vram_allocated_bytes_ >= sz) ? (vram_allocated_bytes_ - sz) : 0u;
        scratch_vram_bytes_ = (scratch_vram_bytes_ >= sz) ? (scratch_vram_bytes_ - sz) : 0u;
        rt_.free_device(snap.gdp_conv_dev);
      }
    }
    snap.on_device = false;
    snap.gdp_s.clear();
    snap.gdp_conv.clear();
  }

  [[nodiscard]] bool erase_slot_snapshots(int32_t slot, std::string& err) {
    bool has_dev = false;
    for (const auto& kv : snapshots_) {
      if (kv.second.slot == slot && kv.second.on_device) {
        has_dev = true;
        break;
      }
    }
    if (has_dev) {
      if (!rt_.synchronize(err)) return false;
    }
    for (auto it = snapshots_.begin(); it != snapshots_.end();) {
      if (it->second.slot == slot) {
        free_snapshot(it->second);
        it = snapshots_.erase(it);
      } else {
        ++it;
      }
    }
    return true;
  }

  void free_matrix(DeviceMatrix& m) noexcept {
    rt_.free_device(m.data);
    rt_.free_device(m.scales);
    rt_.free_device(m.suh);
    rt_.free_device(m.helix_v);
    rt_.free_device(m.helix_u);
    m = {};
  }

  [[nodiscard]] bool alloc_vram(size_t bytes, catalyst_cuda::CudaDeviceBuffer& out, std::string& err) {
    const size_t aligned = std::max<size_t>((bytes + 255u) & ~size_t{255u}, 256u);
    const size_t cap_bytes = opts_.max_vram_mib * 1024ull * 1024ull;
    const size_t ctx_reserve = (cap_bytes > 512ull * 1024ull * 1024ull)
                                   ? (512ull * 1024ull * 1024ull)
                                   : 0ull;
    if (vram_allocated_bytes_ + aligned + ctx_reserve > cap_bytes) {
      err = "dory2: hard VRAM ceiling exceeded (" +
            std::to_string((vram_allocated_bytes_ + aligned + ctx_reserve) / (1024ull * 1024ull)) +
            " MiB > --max-vram-mib " + std::to_string(opts_.max_vram_mib) + ")";
      return false;
    }
    if (!rt_.alloc_device(aligned, out, err)) return false;
    vram_allocated_bytes_ += out.size;
    return true;
  }

  [[nodiscard]] bool upload_f32_vec(const std::vector<float>& v, catalyst_cuda::CudaDeviceBuffer& dst,
                                    std::string& err, size_t* counter = nullptr) {
    const size_t bytes = v.size() * sizeof(float);
    if (!alloc_vram(bytes, dst, err)) return false;
    if (counter) *counter += dst.size;
    return rt_.copy_h2d(dst.dev_void_ptr(), v.data(), bytes, err);
  }

  [[nodiscard]] bool resolve_kernels(std::string& err) {
    auto req = [&](const char* name, const catalyst_cuda::CudaKernelInfo*& dst) -> bool {
      for (const auto& k : mod_.kernels) {
        if (k.name == name) {
          dst = &k;
          return true;
        }
      }
      err = std::string("dory2: missing kernel in cubin: ") + name;
      return false;
    };
    auto opt = [&](const char* name, const catalyst_cuda::CudaKernelInfo*& dst) {
      dst = nullptr;
      for (const auto& k : mod_.kernels) {
        if (k.name == name) {
          dst = &k;
          return;
        }
      }
    };
    if (use_blendq_kv()) {
      const char* sfx = (opts_.kv_quant == Dory2KvQuant::TQ8) ? "_tq8" : "_blendq";
      if (!req((std::string("k_dory2_kv_append") + sfx).c_str(), k_kv_append_blendq_) ||
          !req((std::string("k_dory2_kv_append") + sfx + "_batched").c_str(),
               k_kv_append_blendq_batched_) ||
          !req((std::string("k_dory2_gqa_attn") + sfx).c_str(), k_gqa_attn_blendq_) ||
          !req((std::string("k_dory2_gqa_decode_fast") + sfx).c_str(),
               k_gqa_decode_fast_blendq_) ||
          !req((std::string("k_dory2_gqa_prefill_fa2") + sfx).c_str(),
               k_gqa_prefill_fa2_blendq_) ||
          !req((std::string("k_dory2_gqa_attn_batched") + sfx).c_str(),
               k_gqa_attn_batched_blendq_)) {
        return false;
      }
    } else {
      opt("k_dory2_kv_append_blendq", k_kv_append_blendq_);
      opt("k_dory2_kv_append_blendq_batched", k_kv_append_blendq_batched_);
      opt("k_dory2_gqa_attn_blendq", k_gqa_attn_blendq_);
      opt("k_dory2_gqa_decode_fast_blendq", k_gqa_decode_fast_blendq_);
      opt("k_dory2_gqa_prefill_fa2_blendq", k_gqa_prefill_fa2_blendq_);
      opt("k_dory2_gqa_attn_batched_blendq", k_gqa_attn_batched_blendq_);
    }
    return req("k_dory2_copy_f32", k_copy_f32_) &&
           req("k_dory2_zero_f32", k_zero_f32_) &&
           req("k_dory2_gather_rows_f32", k_gather_rows_f32_) &&
           req("k_dory2_f32_to_bf16", k_f32_to_bf16_) &&
           req("k_dory2_gemv_bf16", k_gemv_bf16_) &&
           req("k_dory2_gemm_bf16_mma", k_gemm_bf16_mma_) &&
           req("k_dory2_gemv_q8_0", k_gemv_q8_0_) &&
           req("k_dory2_quant_x_q8_1", k_quant_x_q8_1_) &&
           req("k_dory2_gemv_q8_0_dp4a", k_gemv_q8_0_dp4a_) &&
           req("k_dory2_gemm_q8_0_mma", k_gemm_q8_0_mma_) &&
           req("k_dory2_gemv_q8_0_soa_dp4a", k_gemv_q8_0_soa_dp4a_) &&
           req("k_dory2_gemm_q8_0_soa_mma", k_gemm_q8_0_soa_mma_) &&
           req("k_dory2_fitq2_prep_x", k_fitq2_prep_x_) &&
           req("k_dory2_gemv_fitq2", k_gemv_fitq2_) &&
           req("k_dory2_gemm_fitq2_mma", k_gemm_fitq2_mma_) &&
           ([&]() {
             opt("k_dory2_gemv_fitq2_t5p5_mr8_quad", k_gemv_fitq2_t5p5_mr8_quad_);
             opt("k_dory2_gemv_q8_0_soa_mr8", k_gemv_q8_0_soa_mr8_);
             opt("k_dory2_gemv_bf16_mr8_pair", k_gemv_bf16_mr8_pair_);
             opt("k_dory2_relu2_fitq2_prep_x", k_relu2_fitq2_prep_x_);
             return true;
           })() &&
           req("k_dory2_gemv_fitq2_t5p5", k_gemv_fitq2_t5p5_) &&
           req("k_dory2_gemm_fitq2_t5p5_mma", k_gemm_fitq2_t5p5_mma_) &&
           req("k_dory2_lm_head_exact_slice_bf16", k_lm_head_exact_slice_bf16_) &&
           req("k_dory2_lm_head_gather_bf16_packed", k_lm_head_gather_bf16_packed_) &&
           req("k_dory2_lm_head_gather_q8_0_soa_packed", k_lm_head_gather_q8_0_soa_packed_) &&
           req("k_dory2_rmsnorm", k_rmsnorm_) &&
           req("k_dory2_affine_mod", k_affine_mod_) &&
           req("k_dory2_rmsnorm_affine_mod", k_rmsnorm_affine_mod_) &&
           req("k_dory2_add_rmsnorm", k_add_rmsnorm_) &&
           req("k_dory2_gated_residual_rmsnorm_affine", k_gated_residual_rmsnorm_affine_) &&
           req("k_dory2_adapter_scale", k_adapter_scale_) &&
           req("k_dory2_adapter_scale_up_bf16", k_adapter_scale_up_bf16_) &&
           req("k_dory2_gated_residual", k_gated_residual_) &&
           req("k_dory2_add", k_add_) &&
           req("k_dory2_relu2", k_relu2_) &&
           req("k_dory2_gdp_conv1d_silu", k_gdp_conv1d_silu_) &&
           req("k_dory2_gdp_qk_norm", k_gdp_qk_norm_) &&
           req("k_dory2_gdp_scalars", k_gdp_scalars_) &&
           req("k_dory2_gdp_scan", k_gdp_scan_) &&
           req("k_dory2_gdp_gated_rmsnorm", k_gdp_gated_rmsnorm_) &&
           req("k_dory2_gdp_step_m1_fused", k_gdp_step_m1_fused_) &&
           req("k_dory2_kv_append_fp16", k_kv_append_fp16_) &&
           req("k_dory2_kv_append_fp16_batched", k_kv_append_fp16_batched_) &&
           req("k_dory2_gqa_attn", k_gqa_attn_) &&
           req("k_dory2_gqa_decode_fast", k_gqa_decode_fast_) &&
           req("k_dory2_gqa_prefill_fa2", k_gqa_prefill_fa2_) &&
           req("k_dory2_gqa_attn_batched", k_gqa_attn_batched_) &&
           req("k_dory2_seam_entry", k_seam_entry_) &&
           req("k_dory2_state_update_exit", k_state_update_exit_) &&
           req("k_dory2_argmax", k_argmax_) &&
           req("k_dory2_gram_diag", k_gram_diag_) &&
           req("k_dory2_gram_block128", k_gram_blk128_);
  }

  void build_layer_maps() {
    local_gdp_idx_.assign(52, -1);
    local_attn_idx_.assign(52, -1);
    int32_t in_g = 0, rec_g = 0, out_g = 0;
    int32_t in_a = 0, rec_a = 0, out_a = 0;
    for (int32_t l = 0; l < 52; ++l) {
      const auto& t = cfg_.layer_types[static_cast<size_t>(l)];
      if (t == "linear_attention") {
        if (l < 14) local_gdp_idx_[l] = in_g++;
        else if (l < 38) local_gdp_idx_[l] = rec_g++;
        else local_gdp_idx_[l] = out_g++;
      } else if (t == "full_attention") {
        if (l < 14) local_attn_idx_[l] = in_a++;
        else if (l < 38) local_attn_idx_[l] = rec_a++;
        else local_attn_idx_[l] = out_a++;
      }
    }
  }

  [[nodiscard]] int32_t virtual_gdp_slot(int32_t layer, int32_t depth) const noexcept {
    if (layer < 14) return local_gdp_idx_[layer];
    if (layer < 38) return 6 + depth * 11 + local_gdp_idx_[layer];
    return 50 + local_gdp_idx_[layer];
  }

  [[nodiscard]] int32_t virtual_attn_slot(int32_t layer, int32_t depth) const noexcept {
    if (layer < 14) return local_attn_idx_[layer];
    if (layer < 38) return 2 + depth * 3 + local_attn_idx_[layer];
    return 14;
  }

  // Locate a GGUF tensor supporting HF names directly or standard GGUF aliases.
  [[nodiscard]] const muse_exl3::MixAGgufTensor* find_gguf_tensor(const std::string& hf_name) const noexcept {
    if (!gguf_file_) return nullptr;
    if (const auto* tv = gguf_file_->find_tensor(hf_name)) return tv;
    if (hf_name == "model.embed_tokens.weight") return gguf_file_->find_tensor("token_embd.weight");
    if (hf_name == "lm_head.weight") return gguf_file_->find_tensor("output.weight");
    if (hf_name == "model.norm_f.weight") return gguf_file_->find_tensor("output_norm.weight");
    return nullptr;
  }

  // Load any 1D/small/host-decoded tensor to host FP32 from active source.
  [[nodiscard]] bool load_host_tensor_f32(
      const std::string& name, std::vector<float>& out,
      std::vector<int64_t>* out_shape, std::string& err) const {
    if (source_mode_ == SourceMode::Safetensors) {
      return primary_sf_.load_f32(name, out, out_shape, err);
    }
    if (source_mode_ == SourceMode::F32Dir) {
      const std::string p = opts_.weights_f32_dir + "/" + name + ".f32";
      if (std::filesystem::exists(p)) {
        const auto sz = std::filesystem::file_size(p);
        if ((sz & 3u) != 0u) {
          err = "dory2: invalid f32 file size: " + p;
          return false;
        }
        out.resize(sz / 4u);
        std::ifstream ifs(p, std::ios::binary);
        if (!ifs.read(reinterpret_cast<char*>(out.data()), static_cast<std::streamsize>(sz))) {
          err = "dory2: failed reading: " + p;
          return false;
        }
        if (out_shape) {
          const auto exp = expected_shape(name, cfg_);
          *out_shape = exp.shape;
        }
        return true;
      }
      if (fallback_sf_.open() && fallback_sf_.has(name)) {
        return fallback_sf_.load_f32(name, out, out_shape, err);
      }
      err = "dory2: missing tensor in weights-f32-dir (and no fallback): " + name;
      return false;
    }
    // GGUF
    const muse_exl3::MixAGgufTensor* tv = find_gguf_tensor(name);
    if (!tv || tv->data == nullptr || tv->n_bytes == 0u) {
      err = "dory2: missing tensor in GGUF: " + name;
      return false;
    }
    size_t count = 1;
    for (uint32_t d = 0; d < tv->n_dims; ++d) count *= static_cast<size_t>(tv->ne[d]);
    out.resize(count);
    if (tv->gguf_type == muse_exl3::kGgufTypeF32) {
      std::memcpy(out.data(), tv->data, count * sizeof(float));
    } else if (tv->gguf_type == muse_exl3::kGgufTypeBF16) {
      const auto* w = reinterpret_cast<const uint16_t*>(tv->data);
      for (size_t i = 0; i < count; ++i) out[i] = bf16_bits_to_f32(w[i]);
    } else if (tv->gguf_type == muse_exl3::kGgufTypeF16) {
      const auto* w = reinterpret_cast<const uint16_t*>(tv->data);
      for (size_t i = 0; i < count; ++i) out[i] = fp16_bits_to_f32_host(w[i]);
    } else if (tv->gguf_type == muse_exl3::kGgufTypeQ8_0) {
      const size_t nblk = count / 32u;
      for (size_t b = 0; b < nblk; ++b) {
        const uint8_t* blk = tv->data + b * 34u;
        const uint16_t db = static_cast<uint16_t>(blk[0]) | (static_cast<uint16_t>(blk[1]) << 8u);
        const float d = fp16_bits_to_f32_host(db);
        const auto* q = reinterpret_cast<const int8_t*>(blk + 2);
        for (int i = 0; i < 32; ++i) out[b * 32u + i] = d * static_cast<float>(q[i]);
      }
    } else if (tv->gguf_type == muse_exl3::kGgufTypeQ6_K) {
      if ((count % 256u) != 0u || tv->n_bytes != (count / 256u) * 210u) {
        err = "dory2: invalid Q6_K tensor alignment/size for: " + name;
        return false;
      }
      dory2_fitq2_gems::dequant_q6_k_row(tv->data, count, out.data());
    } else {
      err = "dory2: unsupported host F32 decode format (" + std::to_string(tv->gguf_type) +
            ") for tensor: " + name;
      return false;
    }
    if (out_shape) {
      out_shape->clear();
      for (int32_t d = static_cast<int32_t>(tv->n_dims) - 1; d >= 0; --d) {
        out_shape->push_back(static_cast<int64_t>(tv->ne[d]));
      }
    }
    return true;
  }

  // Bind host-resident embeddings (ZERO GPU VRAM!), fail-closed on unsupported formats.
  [[nodiscard]] bool bind_host_embeddings(std::string& err) {
    embed_kind_ = EmbedKind::None;
    const std::string name = "model.embed_tokens.weight";
    if (source_mode_ == SourceMode::Safetensors) {
      const auto* e = primary_sf_.find(name);
      if (!e || e->dtype != "BF16") {
        err = "dory2: missing BF16 model.embed_tokens.weight";
        return false;
      }
      embed_bf16_ptr_ = reinterpret_cast<const uint16_t*>(primary_sf_.raw_ptr(*e));
      embed_kind_ = EmbedKind::MmapBF16;
      return true;
    }
    if (source_mode_ == SourceMode::F32Dir) {
      const std::string p = opts_.weights_f32_dir + "/" + name + ".f32";
      if (std::filesystem::exists(p)) {
        if (!embed_f32_mmap_.open(p, err)) return false;
        if (embed_f32_mmap_.size() != static_cast<size_t>(cfg_.vocab_size) * 3072u * sizeof(float)) {
          err = "dory2: embed_tokens.weight.f32 unexpected byte size";
          return false;
        }
        embed_f32_ptr_ = reinterpret_cast<const float*>(embed_f32_mmap_.data());
        embed_kind_ = EmbedKind::MmapF32;
        return true;
      }
      if (fallback_sf_.open() && fallback_sf_.has(name)) {
        const auto* e = fallback_sf_.find(name);
        embed_bf16_ptr_ = reinterpret_cast<const uint16_t*>(fallback_sf_.raw_ptr(*e));
        embed_kind_ = EmbedKind::MmapBF16;
        return true;
      }
      err = "dory2: missing embed_tokens.weight";
      return false;
    }
    // GGUF
    const muse_exl3::MixAGgufTensor* tv = find_gguf_tensor(name);
    if (!tv || tv->data == nullptr || tv->n_bytes == 0u) {
      err = "dory2: missing embed_tokens in GGUF";
      return false;
    }
    const size_t vocab = static_cast<size_t>(cfg_.vocab_size);
    size_t expect_bytes = 0u;
    switch (tv->gguf_type) {
      case muse_exl3::kGgufTypeBF16:
      case muse_exl3::kGgufTypeF16:
        expect_bytes = vocab * 3072u * 2u;
        break;
      case muse_exl3::kGgufTypeF32:
        expect_bytes = vocab * 3072u * 4u;
        break;
      case muse_exl3::kGgufTypeQ8_0:
        expect_bytes = vocab * (3072u / 32u) * 34u;
        break;
      case muse_exl3::kGgufTypeQ6_K:
        expect_bytes = vocab * (3072u / 256u) * 210u;
        break;
      default:
        err = "dory2: unsupported GGUF embed_tokens format type=" + std::to_string(tv->gguf_type) +
              " (supported: BF16, F16, F32, Q8_0, Q6_K)";
        return false;
    }
    if (tv->n_bytes != expect_bytes) {
      err = "dory2: GGUF embed_tokens byte size mismatch (got " + std::to_string(tv->n_bytes) +
            ", expected " + std::to_string(expect_bytes) + ")";
      return false;
    }
    embed_gguf_tv_ = *tv;
    embed_kind_ = EmbedKind::GgufView;
    return true;
  }

  void gather_embedding_row(int32_t tok, float* dst_3072) const noexcept {
    const size_t row = static_cast<size_t>(tok);
    if (embed_kind_ == EmbedKind::MmapBF16) {
      const uint16_t* src = embed_bf16_ptr_ + row * 3072u;
      for (size_t i = 0; i < 3072u; ++i) dst_3072[i] = bf16_bits_to_f32(src[i]);
    } else if (embed_kind_ == EmbedKind::MmapF32) {
      const float* src = embed_f32_ptr_ + row * 3072u;
      std::memcpy(dst_3072, src, 3072u * sizeof(float));
    } else if (embed_kind_ == EmbedKind::GgufView) {
      if (embed_gguf_tv_.gguf_type == muse_exl3::kGgufTypeBF16) {
        const uint16_t* src = reinterpret_cast<const uint16_t*>(embed_gguf_tv_.data) + row * 3072u;
        for (size_t i = 0; i < 3072u; ++i) dst_3072[i] = bf16_bits_to_f32(src[i]);
      } else if (embed_gguf_tv_.gguf_type == muse_exl3::kGgufTypeF32) {
        const float* src = reinterpret_cast<const float*>(embed_gguf_tv_.data) + row * 3072u;
        std::memcpy(dst_3072, src, 3072u * sizeof(float));
      } else if (embed_gguf_tv_.gguf_type == muse_exl3::kGgufTypeF16) {
        const uint16_t* src = reinterpret_cast<const uint16_t*>(embed_gguf_tv_.data) + row * 3072u;
        for (size_t i = 0; i < 3072u; ++i) dst_3072[i] = fp16_bits_to_f32_host(src[i]);
      } else if (embed_gguf_tv_.gguf_type == muse_exl3::kGgufTypeQ8_0) {
        const size_t blocks_per_row = 3072u / 32u;
        const uint8_t* rptr = embed_gguf_tv_.data + row * blocks_per_row * 34u;
        for (size_t b = 0; b < blocks_per_row; ++b) {
          const uint8_t* blk = rptr + b * 34u;
          const uint16_t db = static_cast<uint16_t>(blk[0]) | (static_cast<uint16_t>(blk[1]) << 8u);
          const float d = fp16_bits_to_f32_host(db);
          const auto* q = reinterpret_cast<const int8_t*>(blk + 2);
          for (int i = 0; i < 32; ++i) dst_3072[b * 32u + i] = d * static_cast<float>(q[i]);
        }
      } else if (embed_gguf_tv_.gguf_type == muse_exl3::kGgufTypeQ6_K) {
        dory2_fitq2_gems::dequant_q6_k_row(
            embed_gguf_tv_.data + row * (3072u / 256u) * 210u, 3072u, dst_3072);
      } else {
        std::fill_n(dst_3072, 3072u, 0.0f);
      }
    } else {
      std::fill_n(dst_3072, 3072u, 0.0f);
    }
  }

  [[nodiscard]] bool maybe_upload_gguf_helix_strand(
      const std::string& name, uint32_t expected_rows, uint32_t expected_cols,
      DeviceMatrix& dst, std::string& err) {
    const muse_exl3::MixAGgufTensor* tv_v = find_gguf_tensor(name + ".helix_v");
    const muse_exl3::MixAGgufTensor* tv_u = find_gguf_tensor(name + ".helix_u");
    if (tv_v == nullptr || tv_u == nullptr) return true;
    if (tv_v->data == nullptr || tv_u->data == nullptr ||
        tv_v->gguf_type != muse_exl3::kGgufTypeBF16 ||
        tv_u->gguf_type != muse_exl3::kGgufTypeBF16 ||
        tv_v->n_dims != 2u || tv_u->n_dims != 2u ||
        tv_v->ne[0] != expected_cols || tv_u->ne[1] != expected_rows ||
        tv_v->ne[1] != tv_u->ne[0]) {
      err = "dory2: malformed Helix strand metadata/dims for: " + name;
      return false;
    }
    const uint64_t r64 = tv_v->ne[1];
    if (r64 == 0u || r64 > 64u || (r64 & 7u) != 0u) {
      err = "dory2: unsupported Helix rank (" + std::to_string(r64) + ") for: " + name;
      return false;
    }
    const uint32_t rank = static_cast<uint32_t>(r64);
    const size_t expect_v_bytes = static_cast<size_t>(rank) * expected_cols * 2u;
    const size_t expect_u_bytes = static_cast<size_t>(expected_rows) * rank * 2u;
    if (tv_v->n_bytes != expect_v_bytes || tv_u->n_bytes != expect_u_bytes) {
      err = "dory2: Helix strand byte size mismatch for: " + name;
      return false;
    }
    if (!alloc_vram(expect_v_bytes, dst.helix_v, err)) return false;
    weights_vram_bytes_ += dst.helix_v.size;
    if (!rt_.copy_h2d(dst.helix_v.dev_void_ptr(), tv_v->data, expect_v_bytes, err)) return false;
    if (!alloc_vram(expect_u_bytes, dst.helix_u, err)) return false;
    weights_vram_bytes_ += dst.helix_u.size;
    if (!rt_.copy_h2d(dst.helix_u.dev_void_ptr(), tv_u->data, expect_u_bytes, err)) return false;
    dst.helix_rank = rank;
    return true;
  }

  // Upload a 2D weight matrix `[rows, cols]` in native BF16, Q8_0, or FTQ2 format.
  [[nodiscard]] bool upload_matrix(
      const std::string& name, uint32_t expected_rows, uint32_t expected_cols,
      DeviceMatrix& dst, std::string& err) {
    dst = {};
    dst.rows = expected_rows;
    dst.cols = expected_cols;

    if (source_mode_ == SourceMode::Safetensors) {
      const auto* e = primary_sf_.find(name);
      if (!e || e->dtype != "BF16") {
        err = "dory2: missing BF16 matrix: " + name;
        return false;
      }
      const size_t bytes = static_cast<size_t>(expected_rows) * expected_cols * 2u;
      if (e->byte_len != bytes) {
        err = "dory2: byte size mismatch for " + name;
        return false;
      }
      dst.kind = MatrixKind::BF16;
      if (!alloc_vram(bytes, dst.data, err)) return false;
      weights_vram_bytes_ += dst.data.size;
      return rt_.copy_h2d(dst.data.dev_void_ptr(), primary_sf_.raw_ptr(*e), bytes, err);
    }

    if (source_mode_ == SourceMode::F32Dir) {
      const std::string p = opts_.weights_f32_dir + "/" + name + ".f32";
      const size_t elems = static_cast<size_t>(expected_rows) * expected_cols;
      const size_t bf16_bytes = elems * 2u;
      if (std::filesystem::exists(p)) {
        if (std::filesystem::file_size(p) != elems * sizeof(float)) {
          err = "dory2: unexpected f32 size for: " + name;
          return false;
        }
        std::vector<float> tmp_f32(elems);
        std::ifstream ifs(p, std::ios::binary);
        if (!ifs.read(reinterpret_cast<char*>(tmp_f32.data()),
                      static_cast<std::streamsize>(elems * sizeof(float)))) {
          err = "dory2: failed reading f32 matrix: " + p;
          return false;
        }
        std::vector<uint16_t> tmp_bf16(elems);
        for (size_t i = 0; i < elems; ++i) tmp_bf16[i] = f32_to_bf16_rne_host(tmp_f32[i]);
        dst.kind = MatrixKind::BF16;
        if (!alloc_vram(bf16_bytes, dst.data, err)) return false;
        weights_vram_bytes_ += dst.data.size;
        return rt_.copy_h2d(dst.data.dev_void_ptr(), tmp_bf16.data(), bf16_bytes, err);
      }
      if (fallback_sf_.open() && fallback_sf_.has(name)) {
        const auto* e = fallback_sf_.find(name);
        if (e->dtype != "BF16" || e->byte_len != bf16_bytes) {
          err = "dory2: fallback BF16 mismatch for: " + name;
          return false;
        }
        dst.kind = MatrixKind::BF16;
        if (!alloc_vram(bf16_bytes, dst.data, err)) return false;
        weights_vram_bytes_ += dst.data.size;
        return rt_.copy_h2d(dst.data.dev_void_ptr(), fallback_sf_.raw_ptr(*e), bf16_bytes, err);
      }
      err = "dory2: missing matrix in f32 dir: " + name;
      return false;
    }

    // GGUF mode: supports native FTQ2, Q8_0, BF16, Q6_K, F16, F32!
    const muse_exl3::MixAGgufTensor* tv = find_gguf_tensor(name);
    if (!tv || tv->data == nullptr || tv->n_bytes == 0u) {
      err = "dory2: missing matrix in GGUF: " + name;
      return false;
    }

    // Check FTQ2 magic ("FTQ2", gguf_type == 24 or custom blob)
    if (tv->n_bytes >= 32u && tv->data[0] == 'F' && tv->data[1] == 'T' &&
        tv->data[2] == 'Q' && tv->data[3] == '2') {
      muse_fitq2::Fitq2TensorHeader hdr{};
      muse_fitq2::Fitq2BlobLayout lay{};
      if (!muse_fitq2::parse_fitq2_header(tv->data, tv->n_bytes, hdr, lay)) {
        err = "dory2: malformed FTQ2 header in GGUF for: " + name;
        return false;
      }
      if (hdr.rows != expected_rows || hdr.cols != expected_cols) {
        err = "dory2: FTQ2 shape mismatch for " + name + " (got " +
              std::to_string(hdr.rows) + "x" + std::to_string(hdr.cols) + ")";
        return false;
      }
      dst.kind = MatrixKind::FTQ2;
      dst.fitq2_code_id = hdr.code_id;
      dst.fitq2_centre = hdr.centre_f32;
      dst.fitq2_has_suh = (hdr.flags & muse_fitq2::kFitq2FlagHasSuhHad128) != 0u;
      if (!alloc_vram(lay.tiles_bytes, dst.data, err)) return false;
      weights_vram_bytes_ += dst.data.size;
      if (!rt_.copy_h2d(dst.data.dev_void_ptr(), tv->data + lay.tiles_off, lay.tiles_bytes, err)) {
        return false;
      }
      if (!alloc_vram(lay.scales_bytes, dst.scales, err)) return false;
      weights_vram_bytes_ += dst.scales.size;
      if (!rt_.copy_h2d(dst.scales.dev_void_ptr(), tv->data + lay.scales_off, lay.scales_bytes, err)) {
        return false;
      }
      if (dst.fitq2_has_suh && lay.suh_bytes > 0u) {
        const uint8_t* suh_ptr = tv->data + lay.suh_off;
        dst.fitq2_suh_host.assign(suh_ptr, suh_ptr + lay.suh_bytes);
        uint64_t h = 14695981039346656037ull;
        for (size_t bi = 0; bi < lay.suh_bytes; ++bi) {
          h ^= static_cast<uint64_t>(suh_ptr[bi]);
          h *= 1099511628211ull;
        }
        dst.fitq2_suh_hash = h;
        if (!alloc_vram(lay.suh_bytes, dst.suh, err)) return false;
        weights_vram_bytes_ += dst.suh.size;
        if (!rt_.copy_h2d(dst.suh.dev_void_ptr(), suh_ptr, lay.suh_bytes, err)) {
          return false;
        }
      }
      return maybe_upload_gguf_helix_strand(name, expected_rows, expected_cols, dst, err);
    }

    if (tv->gguf_type == muse_exl3::kGgufTypeQ8_0) {
      if ((expected_cols & 31u) != 0u) {
        err = "dory2: Q8_0 cols must be multiple of 32 for: " + name;
        return false;
      }
      const size_t nblk = static_cast<size_t>(expected_cols) / 32u;
      const size_t expect_bytes = static_cast<size_t>(expected_rows) * nblk * 34u;
      if (tv->n_bytes != expect_bytes) {
        err = "dory2: Q8_0 byte size mismatch for: " + name;
        return false;
      }
      // Unpack 34B Q8_0 blocks into 32B-aligned SOA (W_qs + W_d FP16) for coalesced uint4/MMA loads!
      std::vector<uint8_t> w_qs(static_cast<size_t>(expected_rows) * expected_cols);
      std::vector<uint16_t> w_d(static_cast<size_t>(expected_rows) * nblk);
      for (size_t r = 0; r < expected_rows; ++r) {
        const uint8_t* src_row = tv->data + r * nblk * 34u;
        uint8_t* dq = w_qs.data() + r * expected_cols;
        uint16_t* dd = w_d.data() + r * nblk;
        for (size_t b = 0; b < nblk; ++b) {
          const uint8_t* blk = src_row + b * 34u;
          dd[b] = static_cast<uint16_t>(blk[0]) | (static_cast<uint16_t>(blk[1]) << 8u);
          std::memcpy(dq + b * 32u, blk + 2u, 32u);
        }
      }
      dst.kind = MatrixKind::Q8_0;
      if (!alloc_vram(w_qs.size(), dst.data, err) ||
          !alloc_vram(w_d.size() * sizeof(uint16_t), dst.scales, err)) {
        return false;
      }
      weights_vram_bytes_ += dst.data.size + dst.scales.size;
      if (!rt_.copy_h2d(dst.data.dev_void_ptr(), w_qs.data(), w_qs.size(), err) ||
          !rt_.copy_h2d(dst.scales.dev_void_ptr(), w_d.data(), w_d.size() * sizeof(uint16_t), err)) {
        return false;
      }
      return maybe_upload_gguf_helix_strand(name, expected_rows, expected_cols, dst, err);
    }

    if (tv->gguf_type == muse_exl3::kGgufTypeBF16) {
      const size_t expect_bytes = static_cast<size_t>(expected_rows) * expected_cols * 2u;
      if (tv->n_bytes != expect_bytes) {
        err = "dory2: BF16 GGUF size mismatch for: " + name;
        return false;
      }
      dst.kind = MatrixKind::BF16;
      if (!alloc_vram(tv->n_bytes, dst.data, err)) return false;
      weights_vram_bytes_ += dst.data.size;
      if (!rt_.copy_h2d(dst.data.dev_void_ptr(), tv->data, tv->n_bytes, err)) return false;
      return maybe_upload_gguf_helix_strand(name, expected_rows, expected_cols, dst, err);
    }

    // Fallback: convert Q6_K / F32 / F16 GGUF matrix to BF16 on host and upload.
    std::vector<float> tmp_f32;
    if (!load_host_tensor_f32(name, tmp_f32, nullptr, err)) return false;
    const size_t elems = static_cast<size_t>(expected_rows) * expected_cols;
    if (tmp_f32.size() != elems) {
      err = "dory2: matrix element count mismatch for: " + name;
      return false;
    }
    std::vector<uint16_t> tmp_bf16(elems);
    for (size_t i = 0; i < elems; ++i) tmp_bf16[i] = f32_to_bf16_rne_host(tmp_f32[i]);
    dst.kind = MatrixKind::BF16;
    if (!alloc_vram(elems * 2u, dst.data, err)) return false;
    weights_vram_bytes_ += dst.data.size;
    if (!rt_.copy_h2d(dst.data.dev_void_ptr(), tmp_bf16.data(), elems * 2u, err)) return false;
    return maybe_upload_gguf_helix_strand(name, expected_rows, expected_cols, dst, err);
  }

  // Host-precompute c[0..9] (all K=1..4, d=0..K-1) and global loop seam vectors!
  [[nodiscard]] bool precompute_conditioning_and_seam(std::string& err) {
    std::vector<float> m0w, m0b, m2w, m2b;
    if (!load_host_tensor_f32("model.loop_conditioner.mlp.0.weight", m0w, nullptr, err) ||
        !load_host_tensor_f32("model.loop_conditioner.mlp.0.bias", m0b, nullptr, err) ||
        !load_host_tensor_f32("model.loop_conditioner.mlp.2.weight", m2w, nullptr, err) ||
        !load_host_tensor_f32("model.loop_conditioner.mlp.2.bias", m2b, nullptr, err)) {
      return false;
    }
    cond_vecs_.resize(10);
    for (int32_t k = 1; k <= 4; ++k) {
      for (int32_t d = 0; d < k; ++d) {
        auto c = stock_conditioning_vector(
            static_cast<double>(d + 1) / static_cast<double>(k),
            static_cast<double>(k) / 4.0,
            m0w, m0b, m2w, m2b, err);
        if (c.size() != 256u) return false;
        cond_vecs_[static_cast<size_t>(cond_state_index(k, d))] = std::move(c);
      }
    }

    auto precomp_head = [&](const std::string& prefix, uint32_t out_dim,
                            std::span<const int32_t> state_ids,
                            catalyst_cuda::CudaDeviceBuffer& dst) -> bool {
      std::vector<float> w, b;
      if (!load_host_tensor_f32(prefix + ".weight", w, nullptr, err) ||
          !load_host_tensor_f32(prefix + ".bias", b, nullptr, err)) {
        return false;
      }
      std::vector<float> packed(state_ids.size() * out_dim);
      for (size_t s = 0; s < state_ids.size(); ++s) {
        const auto& c = cond_vecs_[static_cast<size_t>(state_ids[s])];
        auto y = gemv_row_major(w, c, static_cast<int32_t>(out_dim), 256);
        for (uint32_t j = 0; j < out_dim; ++j) {
          packed[s * out_dim + j] = y[j] + b[j];
        }
      }
      return upload_f32_vec(packed, dst, err, &weights_vram_bytes_);
    };

    const std::array<int32_t, 10> all10 = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9};
    if (!precomp_head("model.loop_seam.entry_gamma", 3072u, all10, seam_entry_gamma_) ||
        !precomp_head("model.loop_seam.entry_beta", 3072u, all10, seam_entry_beta_) ||
        !precomp_head("model.loop_seam.input_mix", 3072u, all10, seam_input_mix_) ||
        !precomp_head("model.loop_seam.exit_gate", 3072u, all10, seam_exit_gate_)) {
      return false;
    }

    std::vector<float> en, b_upd, alpha, nf;
    if (!load_host_tensor_f32("model.loop_seam.entry_norm.weight", en, nullptr, err) ||
        !load_host_tensor_f32("model.state_update.proj.bias", b_upd, nullptr, err) ||
        !load_host_tensor_f32("model.state_update.base_alpha_raw", alpha, nullptr, err) ||
        !load_host_tensor_f32("model.norm_f.weight", nf, nullptr, err)) {
      return false;
    }
    if (!upload_f32_vec(en, seam_entry_norm_, err, &weights_vram_bytes_) ||
        !upload_f32_vec(b_upd, state_update_proj_b_, err, &weights_vram_bytes_) ||
        !upload_f32_vec(alpha, state_update_base_alpha_, err, &weights_vram_bytes_) ||
        !upload_f32_vec(nf, norm_f_, err, &weights_vram_bytes_)) {
      return false;
    }
    if (!upload_matrix("model.state_update.proj.weight", 3072u, 3072u, state_update_proj_w_, err)) {
      return false;
    }
    return true;
  }

  [[nodiscard]] bool upload_model_weights(std::string& err) {
    layers_.resize(52);
    const std::array<int32_t, 10> rec_states = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9};
    const std::array<int32_t, 4> out_states = {0, 2, 5, 9};  // (K=1,d=0), (K=2,d=1), (K=3,d=2), (K=4,d=3)

    auto precomp_layer_head = [&](const std::string& prefix, uint32_t out_dim,
                                  std::span<const int32_t> state_ids,
                                  catalyst_cuda::CudaDeviceBuffer& dst) -> bool {
      std::vector<float> w, b;
      if (!load_host_tensor_f32(prefix + ".weight", w, nullptr, err) ||
          !load_host_tensor_f32(prefix + ".bias", b, nullptr, err)) {
        return false;
      }
      std::vector<float> packed(state_ids.size() * out_dim);
      for (size_t s = 0; s < state_ids.size(); ++s) {
        const auto& c = cond_vecs_[static_cast<size_t>(state_ids[s])];
        auto y = gemv_row_major(w, c, static_cast<int32_t>(out_dim), 256);
        for (uint32_t j = 0; j < out_dim; ++j) packed[s * out_dim + j] = y[j] + b[j];
      }
      return upload_f32_vec(packed, dst, err, &weights_vram_bytes_);
    };

    for (int32_t l = 0; l < 52; ++l) {
      auto& lw = layers_[static_cast<size_t>(l)];
      const std::string base = "model.layers." + std::to_string(l) + ".";
      const auto& t = cfg_.layer_types[static_cast<size_t>(l)];
      lw.conditioned = (l >= 14);

      std::vector<float> nw;
      if (!load_host_tensor_f32(base + "norm.weight", nw, nullptr, err)) return false;
      if (!upload_f32_vec(nw, lw.norm_w, err, &weights_vram_bytes_)) return false;

      if (t == "linear_attention") {
        lw.kind = LayerKind::Gdp;
        if (!upload_matrix(base + "mixer.v_proj.weight", 9216u, 3072u, lw.v_proj, err) ||
            !upload_matrix(base + "mixer.k_proj.weight", 1536u, 3072u, lw.k_proj, err) ||
            !upload_matrix(base + "mixer.q_proj.weight", 512u, 3072u, lw.q_proj, err) ||
            !upload_matrix(base + "mixer.z_proj.weight", 3072u, 3072u, lw.z_proj, err) ||
            !upload_matrix(base + "mixer.a_proj.weight", 96u, 3072u, lw.a_proj, err) ||
            !upload_matrix(base + "mixer.b_proj.weight", 288u, 3072u, lw.b_proj, err) ||
            !upload_matrix(base + "mixer.out_proj.weight", 3072u, 3072u, lw.o_proj, err)) {
          return false;
        }
        std::vector<float> cw, al, dt, gn;
        if (!load_host_tensor_f32(base + "mixer.conv1d.weight", cw, nullptr, err) ||
            !load_host_tensor_f32(base + "mixer.A_log", al, nullptr, err) ||
            !load_host_tensor_f32(base + "mixer.dt_bias", dt, nullptr, err) ||
            !load_host_tensor_f32(base + "mixer.norm.weight", gn, nullptr, err)) {
          return false;
        }
        if (!upload_f32_vec(cw, lw.conv_w, err, &weights_vram_bytes_) ||
            !upload_f32_vec(al, lw.a_log, err, &weights_vram_bytes_) ||
            !upload_f32_vec(dt, lw.dt_bias, err, &weights_vram_bytes_) ||
            !upload_f32_vec(gn, lw.gdp_norm_w, err, &weights_vram_bytes_)) {
          return false;
        }
      } else if (t == "full_attention") {
        lw.kind = LayerKind::FullAttn;
        if (!upload_matrix(base + "mixer.q_proj.weight", 3072u, 3072u, lw.q_proj, err) ||
            !upload_matrix(base + "mixer.k_proj.weight", 1024u, 3072u, lw.k_proj, err) ||
            !upload_matrix(base + "mixer.v_proj.weight", 1024u, 3072u, lw.v_proj, err) ||
            !upload_matrix(base + "mixer.o_proj.weight", 3072u, 3072u, lw.o_proj, err)) {
          return false;
        }
      } else {
        lw.kind = LayerKind::Mlp;
        if (!upload_matrix(base + "mixer.up_proj.weight", 12288u, 3072u, lw.up_proj, err) ||
            !upload_matrix(base + "mixer.down_proj.weight", 3072u, 12288u, lw.down_proj, err)) {
          return false;
        }
      }

      if (lw.conditioned) {
        const std::string cbase = base + "loop_conditioning.";
        if (!upload_matrix(cbase + "down_proj.weight", 256u, 3072u, lw.cond_down_proj, err) ||
            !upload_matrix(cbase + "up_proj.weight", 3072u, 256u, lw.cond_up_proj, err)) {
          return false;
        }
        const std::span<const int32_t> st =
            (l < 38) ? std::span<const int32_t>(rec_states) : std::span<const int32_t>(out_states);
        if (!precomp_layer_head(cbase + "gamma_head", 3072u, st, lw.cond_gamma) ||
            !precomp_layer_head(cbase + "beta_head", 3072u, st, lw.cond_beta) ||
            !precomp_layer_head(cbase + "gate_head", 3072u, st, lw.cond_gate) ||
            !precomp_layer_head(cbase + "adapter_gate", 256u, st, lw.cond_adapter_gate)) {
          return false;
        }
      }
    }

    if (!upload_matrix("lm_head.weight", static_cast<uint32_t>(cfg_.vocab_size), 3072u,
                       lm_head_, err)) {
      return false;
    }
    return true;
  }

  [[nodiscard]] bool allocate_runtime_state(std::string& err) {
    kv_pool_.reset();
    slots_.resize(static_cast<size_t>(opts_.num_slots));
    const size_t gdp_s_bytes = static_cast<size_t>(kNumVirtualGdp) * kGdpSFloats * sizeof(float);
    const size_t gdp_c_bytes = static_cast<size_t>(kNumVirtualGdp) * kGdpConvFloats * sizeof(float);

    if (opts_.elastic_kv) {
      if (!kv_pool_.init(opts_.num_slots, opts_.max_ctx, opts_.kv_pool_tokens, err)) {
        return false;
      }
      layer_k_bytes_ = static_cast<size_t>(kv_pool_.total_tokens()) * kv_k_row_bytes();
      layer_v_bytes_ = static_cast<size_t>(kv_pool_.total_tokens()) * kv_v_row_bytes();
      const size_t pool_k_bytes = static_cast<size_t>(kNumVirtualAttn) * layer_k_bytes_;
      const size_t pool_v_bytes = static_cast<size_t>(kNumVirtualAttn) * layer_v_bytes_;
      if (!alloc_vram(pool_k_bytes, k_pool_, err) ||
          !alloc_vram(pool_v_bytes, v_pool_, err) ||
          !alloc_vram(kv_pool_.host_table_bytes(), d_page_table_, err)) {
        return false;
      }
      kv_vram_bytes_ += k_pool_.size + v_pool_.size + d_page_table_.size;
      if (!rt_.copy_h2d(d_page_table_.dev_void_ptr(), kv_pool_.host_table_data(),
                        kv_pool_.host_table_bytes(), err)) {
        return false;
      }
    } else {
      layer_k_bytes_ = static_cast<size_t>(opts_.max_ctx) * kv_k_row_bytes();
      layer_v_bytes_ = static_cast<size_t>(opts_.max_ctx) * kv_v_row_bytes();
    }
    const size_t k_bytes_per_slot = static_cast<size_t>(kNumVirtualAttn) * layer_k_bytes_;
    const size_t v_bytes_per_slot = static_cast<size_t>(kNumVirtualAttn) * layer_v_bytes_;

    for (int32_t s = 0; s < opts_.num_slots; ++s) {
      auto& sl = slots_[static_cast<size_t>(s)];
      sl.pos = 0;
      if (!opts_.elastic_kv) {
        if (!alloc_vram(k_bytes_per_slot, sl.k_cache, err) ||
            !alloc_vram(v_bytes_per_slot, sl.v_cache, err)) {
          return false;
        }
        kv_vram_bytes_ += sl.k_cache.size + sl.v_cache.size;
      }
      if (!alloc_vram(gdp_s_bytes, sl.gdp_s, err) ||
          !alloc_vram(gdp_c_bytes, sl.gdp_conv, err)) {
        return false;
      }
      gdp_vram_bytes_ += sl.gdp_s.size + sl.gdp_conv.size;
      if (!rt_.memset_d8(sl.gdp_s.dev_void_ptr(), 0, sl.gdp_s.size, err) ||
          !rt_.memset_d8(sl.gdp_conv.dev_void_ptr(), 0, sl.gdp_conv.size, err)) {
        return false;
      }
    }

    const size_t C = static_cast<size_t>(opts_.max_chunk);
    const size_t max_b = static_cast<size_t>(std::max<int32_t>(8, opts_.num_slots));
    const size_t z3_gdp_s_bytes = static_cast<size_t>(kOutGdpCount) * kGdpSFloats * sizeof(float);
    const size_t z3_gdp_c_bytes = static_cast<size_t>(kOutGdpCount) * kGdpConvFloats * sizeof(float);
    auto alloc_s = [&](size_t bytes, catalyst_cuda::CudaDeviceBuffer& b) -> bool {
      if (!alloc_vram(bytes, b, err)) return false;
      scratch_vram_bytes_ += b.size;
      return true;
    };
    const bool ok =
           alloc_s(C * 3072u * 4u, d_hidden_) &&
           alloc_s(C * 3072u * 4u, d_h_in_) &&
           alloc_s(C * 3072u * 4u, d_state_) &&
           alloc_s(C * 3072u * 4u, d_loop_input_) &&
           alloc_s(C * 3072u * 4u, d_normed_) &&
           alloc_s(C * 3072u * 4u, d_x_hat_) &&
           alloc_s(C * 256u * 4u, d_adapter_) &&
           alloc_s(C * 64u * sizeof(float), d_helix_mid_) &&
           alloc_s(C * 3072u * 4u, d_mixer_out_) &&
           alloc_s(C * 12288u * 4u, d_mlp_buf_) &&
           alloc_s(C * 11264u * 4u, d_conv_raw_) &&
           alloc_s(C * 11264u * 4u, d_conv_out_) &&
           alloc_s(C * 512u * 4u, d_q_norm_) &&
           alloc_s(C * 1536u * 4u, d_k_norm_) &&
           alloc_s(C * 96u * 4u, d_a_raw_) &&
           alloc_s(C * 288u * 4u, d_b_raw_) &&
           alloc_s(C * 96u * 4u, d_decay_) &&
           alloc_s(C * 288u * 4u, d_beta_) &&
           alloc_s(C * 3072u * 4u, d_z_buf_) &&
           alloc_s(C * 3072u * 4u, d_readout_) &&
           alloc_s(C * 3072u * 4u, d_q_attn_) &&
           alloc_s(C * 1024u * 4u, d_k_attn_) &&
           alloc_s(C * 1024u * 4u, d_v_attn_) &&
           alloc_s(C * 3072u * 4u, d_attn_out_) &&
           alloc_s(C * 12288u * 2u, d_bf16_x_) &&
           alloc_s(C * 12288u * 2u, d_bf16_x_lo_) &&
           alloc_s(C * 12288u, d_q8_x_i32_) &&
           alloc_s(C * (12288u / 32u) * 4u, d_q8_x_d_) &&
           alloc_s(C * 12288u, d_fitq2_xq8_) &&
           alloc_s(C * (12288u / 128u) * 8u, d_fitq2_xds_) &&
           alloc_s(static_cast<size_t>(cfg_.vocab_size) * 4u, d_logits_) &&
           alloc_s(256u, d_argmax_) &&
           alloc_s(12288u * 4u, d_gram_diag_) &&
           alloc_s((12288u / 128u) * 128u * 128u * 4u, d_gram_blk128_) &&
           alloc_s(3072u * 4u, d_s3_last_) &&
           alloc_s(3072u * 4u, d_s4_last_) &&
           alloc_s(3072u * 4u, d_z3_hidden_) &&
           alloc_s(z3_gdp_s_bytes, d_z3_gdp_s_) &&
           alloc_s(z3_gdp_c_bytes, d_z3_gdp_conv_) &&
           alloc_s(z3_gdp_s_bytes, d_z3_gdp_s_post_) &&
           alloc_s(z3_gdp_c_bytes, d_z3_gdp_conv_post_) &&
           alloc_s(C * kv_k_row_bytes(), d_z3_kv_k_post_) &&
           alloc_s(C * kv_v_row_bytes(), d_z3_kv_v_post_) &&
           alloc_s(kMaxBatchOpts * sizeof(int32_t), d_opt_ids_) &&
           alloc_s(kMaxBatchOpts * sizeof(int32_t), d_opt_row_ids_) &&
           alloc_s(kMaxBatchOpts * sizeof(float), d_z4_opt_logits_) &&
           alloc_s(kMaxOptionIds * sizeof(float), d_z3_opt_logits_) &&
           alloc_s(static_cast<size_t>(cfg_.vocab_size) * 4u, d_z3_full_logits_) &&
           alloc_s(max_b * sizeof(uint64_t), d_slot_gdp_s_ptrs_) &&
           alloc_s(max_b * sizeof(uint64_t), d_slot_gdp_conv_ptrs_) &&
           alloc_s(max_b * sizeof(uint64_t), d_slot_kv_k_ptrs_) &&
           alloc_s(max_b * sizeof(uint64_t), d_slot_kv_v_ptrs_) &&
           alloc_s(max_b * sizeof(int32_t), d_batch_slots_) &&
           alloc_s(max_b * sizeof(uint32_t), d_batch_pos_) &&
           alloc_s(max_b * sizeof(int32_t), d_batch_row_idx_) &&
           alloc_s(max_b * 3072u * sizeof(float), d_batch_s3_) &&
           alloc_s(max_b * 3072u * sizeof(float), d_batch_s4_) &&
           alloc_s(max_b * 3072u * sizeof(float), d_batch_h_final_);
    if (!ok) return false;
    std::vector<uint64_t> ps(slots_.size()), pc(slots_.size()), pk(slots_.size()), pv(slots_.size());
    for (size_t s = 0; s < slots_.size(); ++s) {
      ps[s] = slots_[s].gdp_s.dptr;
      pc[s] = slots_[s].gdp_conv.dptr;
      pk[s] = use_elastic_kv() ? k_pool_.dptr : slots_[s].k_cache.dptr;
      pv[s] = use_elastic_kv() ? v_pool_.dptr : slots_[s].v_cache.dptr;
    }
    return rt_.copy_h2d(d_slot_gdp_s_ptrs_.dev_void_ptr(), ps.data(), ps.size() * sizeof(uint64_t), err) &&
           rt_.copy_h2d(d_slot_gdp_conv_ptrs_.dev_void_ptr(), pc.data(), pc.size() * sizeof(uint64_t), err) &&
           rt_.copy_h2d(d_slot_kv_k_ptrs_.dev_void_ptr(), pk.data(), pk.size() * sizeof(uint64_t), err) &&
           rt_.copy_h2d(d_slot_kv_v_ptrs_.dev_void_ptr(), pv.data(), pv.size() * sizeof(uint64_t), err);
  }

  [[nodiscard]] bool can_fast_gather_options() const noexcept {
    return (lm_head_.kind == MatrixKind::BF16 || lm_head_.kind == MatrixKind::Q8_0) &&
           lm_head_.helix_rank == 0u;
  }

  [[nodiscard]] bool launch_option_logits(
      const void* h_ptr, uint32_t n_opts, void* out_opt_ptr, void* fallback_full_ptr,
      std::string& err) {
    if (can_fast_gather_options()) {
      const uint32_t cols = 3072u;
      const uint32_t vocab = static_cast<uint32_t>(cfg_.vocab_size);
      void* null_rows = nullptr;
      if (lm_head_.kind == MatrixKind::BF16) {
        return launch_k(*k_lm_head_gather_bf16_packed_, (n_opts + 3u) / 4u, 1u, 1u, 128u, 1u, 1u, err,
                        lm_head_.data.dev_void_ptr(), d_opt_ids_.dev_void_ptr(), null_rows,
                        const_cast<void*>(h_ptr), out_opt_ptr, n_opts, cols, vocab);
      }
      if (!launch_k(*k_quant_x_q8_1_, (cols + 1023u) / 1024u, 1u, 1u, 256u, 1u, 1u, err,
                    const_cast<void*>(h_ptr), d_q8_x_i32_.dev_void_ptr(), d_q8_x_d_.dev_void_ptr(),
                    uint32_t{1u}, cols)) {
        return false;
      }
      return launch_k(*k_lm_head_gather_q8_0_soa_packed_, (n_opts + 3u) / 4u, 1u, 1u, 128u, 1u, 1u, err,
                      lm_head_.data.dev_void_ptr(), lm_head_.scales.dev_void_ptr(),
                      d_opt_ids_.dev_void_ptr(), null_rows,
                      d_q8_x_i32_.dev_void_ptr(), d_q8_x_d_.dev_void_ptr(),
                      out_opt_ptr, n_opts, cols, vocab);
    }
    return launch_linear(lm_head_, h_ptr, nullptr, fallback_full_ptr, 1u, 0u, 0u, 0u, err);
  }

  template <typename OptGetterFn>
  [[nodiscard]] bool compute_packed_option_logits(
      const std::vector<PackedSlice>& slices,
      uint32_t total_tok,
      OptGetterFn&& get_opts,
      std::vector<DoryTelemetryResult>& out_telemetry,
      std::string& err) {
    uint32_t total_opts = 0u;
    for (const auto& ps : slices) {
      if (ps.is_final) total_opts += static_cast<uint32_t>(get_opts(ps.item_idx).size());
    }
    if (total_opts == 0u) return true;
    if (can_fast_gather_options() && total_opts <= kMaxBatchOpts) {
      std::vector<int32_t> tok_ids(total_opts);
      std::vector<int32_t> row_ids(total_opts);
      uint32_t cur = 0u;
      for (const auto& ps : slices) {
        if (!ps.is_final) continue;
        const auto opts = get_opts(ps.item_idx);
        const int32_t row = static_cast<int32_t>(ps.tok_off + ps.tok_len - 1u);
        for (int32_t tok : opts) {
          tok_ids[cur] = tok;
          row_ids[cur] = row;
          ++cur;
        }
      }
      if (!rt_.copy_h2d_async(d_opt_ids_.dev_void_ptr(), tok_ids.data(), total_opts * sizeof(int32_t), err) ||
          !rt_.copy_h2d_async(d_opt_row_ids_.dev_void_ptr(), row_ids.data(), total_opts * sizeof(int32_t), err)) {
        return false;
      }
      const uint32_t cols = 3072u;
      const uint32_t vocab = static_cast<uint32_t>(cfg_.vocab_size);
      if (lm_head_.kind == MatrixKind::BF16) {
        if (!launch_k(*k_lm_head_gather_bf16_packed_, (total_opts + 3u) / 4u, 1u, 1u, 128u, 1u, 1u, err,
                      lm_head_.data.dev_void_ptr(), d_opt_ids_.dev_void_ptr(),
                      d_opt_row_ids_.dev_void_ptr(), d_hidden_.dev_void_ptr(),
                      d_z4_opt_logits_.dev_void_ptr(), total_opts, cols, vocab)) {
          return false;
        }
      } else {
        if (!launch_k(*k_quant_x_q8_1_, (cols + 1023u) / 1024u, total_tok, 1u, 256u, 1u, 1u, err,
                      d_hidden_.dev_void_ptr(), d_q8_x_i32_.dev_void_ptr(),
                      d_q8_x_d_.dev_void_ptr(), total_tok, cols) ||
            !launch_k(*k_lm_head_gather_q8_0_soa_packed_, (total_opts + 3u) / 4u, 1u, 1u,
                      128u, 1u, 1u, err,
                      lm_head_.data.dev_void_ptr(), lm_head_.scales.dev_void_ptr(),
                      d_opt_ids_.dev_void_ptr(), d_opt_row_ids_.dev_void_ptr(),
                      d_q8_x_i32_.dev_void_ptr(), d_q8_x_d_.dev_void_ptr(),
                      d_z4_opt_logits_.dev_void_ptr(), total_opts, cols, vocab)) {
          return false;
        }
      }
      std::vector<float> z4(total_opts);
      if (!rt_.copy_d2h(z4.data(), d_z4_opt_logits_.dev_void_ptr(), total_opts * sizeof(float), err)) {
        return false;
      }
      cur = 0u;
      for (const auto& ps : slices) {
        if (!ps.is_final) continue;
        const size_t n = get_opts(ps.item_idx).size();
        out_telemetry[ps.item_idx].z4_options.assign(z4.data() + cur, z4.data() + cur + n);
        cur += static_cast<uint32_t>(n);
      }
      return true;
    }

    for (const auto& ps : slices) {
      if (!ps.is_final) continue;
      const auto opts = get_opts(ps.item_idx);
      if (opts.empty()) continue;
      const uint32_t n_opts = static_cast<uint32_t>(opts.size());
      const void* h_ptr =
          ptr_off(d_hidden_, static_cast<size_t>(ps.tok_off + ps.tok_len - 1u) * 3072u * sizeof(float));
      if (!rt_.copy_h2d_async(d_opt_ids_.dev_void_ptr(), opts.data(), n_opts * sizeof(int32_t), err) ||
          !launch_option_logits(h_ptr, n_opts, d_z4_opt_logits_.dev_void_ptr(),
                                d_logits_.dev_void_ptr(), err)) {
        return false;
      }
      auto& dst = out_telemetry[ps.item_idx].z4_options;
      dst.resize(n_opts);
      if (can_fast_gather_options()) {
        if (!rt_.copy_d2h(dst.data(), d_z4_opt_logits_.dev_void_ptr(), n_opts * sizeof(float), err)) {
          return false;
        }
      } else {
        std::vector<float> full(static_cast<size_t>(cfg_.vocab_size));
        if (!rt_.copy_d2h(full.data(), d_logits_.dev_void_ptr(), full.size() * sizeof(float), err)) {
          return false;
        }
        for (uint32_t i = 0; i < n_opts; ++i) {
          const int32_t tok = opts[i];
          dst[i] = (tok >= 0 && tok < cfg_.vocab_size) ? full[static_cast<size_t>(tok)] : -1e30f;
        }
      }
    }
    return true;
  }

  [[nodiscard]] static bool same_fitq2_suh(const DeviceMatrix& a, const DeviceMatrix& b) noexcept {
    return a.kind == MatrixKind::FTQ2 && b.kind == MatrixKind::FTQ2 &&
           a.cols == b.cols && a.fitq2_has_suh == b.fitq2_has_suh &&
           a.fitq2_suh_hash == b.fitq2_suh_hash &&
           a.fitq2_suh_host == b.fitq2_suh_host;
  }

  [[nodiscard]] bool launch_fitq2_prepped(
      const DeviceMatrix& mat,
      const void* bias_f32,
      void* y_f32,
      uint32_t M,
      uint32_t out_stride,
      uint32_t col_offset,
      uint32_t add_mode,
      std::string& err) {
    void* tiles = mat.data.dev_void_ptr();
    void* scales = mat.scales.dev_void_ptr();
    void* xq8 = d_fitq2_xq8_.dev_void_ptr();
    void* xds = d_fitq2_xds_.dev_void_ptr();
    void* b = const_cast<void*>(bias_f32);
    const uint32_t cid = mat.fitq2_code_id;
    const float centre = mat.fitq2_centre;
    if (M >= 2u && M <= 8u && cid == 5u && bias_f32 == nullptr && add_mode == 0u &&
        k_gemv_fitq2_t5p5_mr8_quad_ != nullptr) {
      void* null_p = nullptr;
      const uint32_t tgs = mat.rows >> 4u;
      const uint32_t z = 0u;
      return launch_k(*k_gemv_fitq2_t5p5_mr8_quad_, tgs, 1u, 1u, 256u, 1u, 1u, err,
                      tiles, scales, y_f32, mat.rows, out_stride, col_offset,
                      null_p, null_p, null_p, z, z, z,
                      null_p, null_p, null_p, z, z, z,
                      null_p, null_p, null_p, z, z, z,
                      tgs, tgs, tgs, xq8, xds, uint32_t{1u}, mat.cols, M);
    }
    if (M >= 2u) {
      if (cid == 5u) {
        return launch_k(*k_gemm_fitq2_t5p5_mma_, (mat.rows + 63u) / 64u, (M + 31u) / 32u, 1u,
                        128u, 1u, 1u, err,
                        tiles, scales, xq8, xds, b, y_f32,
                        mat.rows, mat.cols, M, out_stride, col_offset, add_mode);
      }
      return launch_k(*k_gemm_fitq2_mma_, (mat.rows + 63u) / 64u, (M + 63u) / 64u, 1u,
                      128u, 1u, 1u, err,
                      tiles, scales, xq8, xds, b, y_f32,
                      mat.rows, mat.cols, M, out_stride, col_offset, cid, centre, add_mode);
    }
    if (cid == 5u) {
      return launch_k(*k_gemv_fitq2_t5p5_, mat.rows >> 4u, M, 1u, 256u, 1u, 1u, err,
                      tiles, scales, xq8, xds, b, y_f32,
                      mat.rows, mat.cols, M, out_stride, col_offset, add_mode);
    }
    return launch_k(*k_gemv_fitq2_, mat.rows >> 4u, M, 1u, 256u, 1u, 1u, err,
                    tiles, scales, xq8, xds, b, y_f32,
                    mat.rows, mat.cols, M, out_stride, col_offset, cid, centre, add_mode);
  }

  [[nodiscard]] bool launch_bf16_linear(
      void* w_bf16,
      uint32_t rows,
      uint32_t cols,
      const void* x_f32,
      const void* bias_f32,
      void* y_f32,
      uint32_t M,
      uint32_t out_stride,
      uint32_t col_offset,
      uint32_t add_mode,
      std::string& err,
      bool skip_prep_x = false) {
    if (M == 1u) {
      return launch_k(*k_gemv_bf16_, (rows + 7u) / 8u, M, 1u, 128u, 1u, 1u, err,
                      w_bf16, const_cast<void*>(x_f32), const_cast<void*>(bias_f32), y_f32,
                      rows, cols, M, out_stride, col_offset, add_mode);
    }
    void* xb_hi = d_bf16_x_.dev_void_ptr();
    void* xb_lo = d_bf16_x_lo_.dev_void_ptr();
    if (!skip_prep_x) {
      const uint32_t n_el = M * cols;
      if (!launch_k(*k_f32_to_bf16_, (n_el + 255u) / 256u, 1u, 1u, 256u, 1u, 1u, err,
                    const_cast<void*>(x_f32), xb_hi, xb_lo, n_el)) {
        return false;
      }
    }
    return launch_k(*k_gemm_bf16_mma_, (rows + 63u) / 64u, (M + 63u) / 64u, 1u,
                    256u, 1u, 1u, err,
                    w_bf16, xb_hi, xb_lo, const_cast<void*>(bias_f32), y_f32,
                    M, rows, cols, out_stride, col_offset, add_mode);
  }

  // Unified Linear Dispatch: BF16 (GEMV / MMA), Q8_0 SOA (Q8_1 prep + dp4a / sm_80 MMA),
  // or FTQ2 (T5p5 fast-path / generic GEMV & sm_80 MMA), plus optional DNA Helix strand.
  [[nodiscard]] bool launch_linear(
      const DeviceMatrix& mat,
      const void* x_f32,
      const void* bias_f32,
      void* y_f32,
      uint32_t M,
      uint32_t out_stride,
      uint32_t col_offset,
      uint32_t add_mode,
      std::string& err,
      bool skip_prep_x = false) {
    if (mat.kind == MatrixKind::BF16) {
      if (!launch_bf16_linear(mat.data.dev_void_ptr(), mat.rows, mat.cols, x_f32, bias_f32, y_f32,
                              M, out_stride, col_offset, add_mode, err, skip_prep_x)) {
        return false;
      }
    } else if (mat.kind == MatrixKind::Q8_0) {
      void* xq = d_q8_x_i32_.dev_void_ptr();
      void* xd = d_q8_x_d_.dev_void_ptr();
      if (!skip_prep_x) {
        if (!launch_k(*k_quant_x_q8_1_, (mat.cols + 1023u) / 1024u, M, 1u, 256u, 1u, 1u, err,
                      const_cast<void*>(x_f32), xq, xd, M, mat.cols)) {
          return false;
        }
      }
      if (M >= 2u && M <= 8u && k_gemv_q8_0_soa_mr8_ != nullptr) {
        if (!launch_k(*k_gemv_q8_0_soa_mr8_, (mat.rows + 7u) / 8u, 1u, 1u, 128u, 1u, 1u, err,
                      mat.data.dev_void_ptr(), mat.scales.dev_void_ptr(), xq, xd,
                      const_cast<void*>(bias_f32), y_f32,
                      mat.rows, mat.cols, M, out_stride, col_offset, add_mode)) {
          return false;
        }
      } else if (M > 8u) {
        if (!launch_k(*k_gemm_q8_0_soa_mma_, (mat.rows + 63u) / 64u, (M + 63u) / 64u, 1u,
                      128u, 1u, 1u, err,
                      mat.data.dev_void_ptr(), mat.scales.dev_void_ptr(), xq, xd,
                      const_cast<void*>(bias_f32), y_f32,
                      mat.rows, mat.cols, M, out_stride, col_offset, add_mode)) {
          return false;
        }
      } else {
        if (!launch_k(*k_gemv_q8_0_soa_dp4a_, (mat.rows + 7u) / 8u, M, 1u, 128u, 1u, 1u, err,
                      mat.data.dev_void_ptr(), mat.scales.dev_void_ptr(), xq, xd,
                      const_cast<void*>(bias_f32), y_f32,
                      mat.rows, mat.cols, M, out_stride, col_offset, add_mode)) {
          return false;
        }
      }
    } else {
      if (!skip_prep_x) {
        void* suh = mat.fitq2_has_suh ? mat.suh.dev_void_ptr() : nullptr;
        if (!launch_k(*k_fitq2_prep_x_, (mat.cols + 1023u) / 1024u, M, 1u, 256u, 1u, 1u, err,
                      const_cast<void*>(x_f32), suh, d_fitq2_xq8_.dev_void_ptr(),
                      d_fitq2_xds_.dev_void_ptr(), M, mat.cols, mat.cols)) {
          return false;
        }
      }
      if (!launch_fitq2_prepped(mat, bias_f32, y_f32, M, out_stride, col_offset, add_mode, err)) {
        return false;
      }
    }

    if (mat.helix_rank > 0u) {
      if (!launch_bf16_linear(mat.helix_v.dev_void_ptr(), mat.helix_rank, mat.cols,
                              x_f32, nullptr, d_helix_mid_.dev_void_ptr(),
                              M, /*out_stride=*/0u, /*col_offset=*/0u, /*add_mode=*/0u, err)) {
        return false;
      }
      if (!launch_bf16_linear(mat.helix_u.dev_void_ptr(), mat.rows, mat.helix_rank,
                              d_helix_mid_.dev_void_ptr(), nullptr, y_f32,
                              M, out_stride, col_offset, /*add_mode=*/1u, err)) {
        return false;
      }
    }
    return true;
  }

  [[nodiscard]] bool record_hessian(
      std::map<std::string, HessianSpace>& spaces,
      const std::string& key,
      const void* d_x,
      uint32_t M,
      uint32_t K,
      std::string& err,
      double weight = 1.0) {
    auto& sp = spaces[key];
    if (sp.K == 0u) {
      sp.K = K;
      sp.diag.assign(K, 0.0);
      sp.blk128.assign(static_cast<size_t>(K / 128u) * 128u * 128u, 0.0);
    }
    void* xp = const_cast<void*>(d_x);
    void* dp = d_gram_diag_.dev_void_ptr();
    void* dargs[] = {&xp, &dp, &M, &K};
    if (!rt_.launch_raw(*k_gram_diag_, (K + 255u) / 256u, 1u, 1u, 256u, 1u, 1u, dargs, err)) {
      return false;
    }
    void* bp = d_gram_blk128_.dev_void_ptr();
    void* bargs[] = {&xp, &bp, &M, &K};
    if (!rt_.launch_raw(*k_gram_blk128_, K / 128u, 128u, 1u, 128u, 1u, 1u, bargs, err)) {
      return false;
    }
    std::vector<float> tmp_d(K);
    std::vector<float> tmp_b(sp.blk128.size());
    if (!rt_.copy_d2h(tmp_d.data(), dp, K * sizeof(float), err)) return false;
    if (!rt_.copy_d2h(tmp_b.data(), bp, tmp_b.size() * sizeof(float), err)) return false;
    for (uint32_t i = 0; i < K; ++i) sp.diag[i] += weight * static_cast<double>(tmp_d[i]);
    for (size_t i = 0; i < tmp_b.size(); ++i) sp.blk128[i] += weight * static_cast<double>(tmp_b[i]);
    sp.n_samples += M;
    sp.weighted_samples += weight * static_cast<double>(M);
    return true;
  }

  [[nodiscard]] bool run_layer_gpu(
      SlotState& sl,
      int32_t slot_idx,
      int32_t layer_idx,
      int32_t depth,
      int32_t cond_slot_idx,
      uint32_t T,
      uint32_t pos,
      void* d_x_io,
      std::map<std::string, HessianSpace>* hessians,
      double hessian_weight,
      std::string& err,
      bool skip_pre_norm = false,
      int32_t fuse_next_layer_idx = -1,
      bool use_batched_m1_state = false) {
    const auto& lw = layers_[static_cast<size_t>(layer_idx)];
    const uint32_t D = 3072u;
    const float eps = static_cast<float>(cfg_.rms_norm_eps);

    void* mixer_in = d_normed_.dev_void_ptr();
    void* gate_ptr = nullptr;
    if (lw.conditioned) {
      const size_t off_d = static_cast<size_t>(cond_slot_idx) * D * sizeof(float);
      const size_t off_r = static_cast<size_t>(cond_slot_idx) * 256u * sizeof(float);
      void* gamma_p = ptr_off(lw.cond_gamma, off_d);
      void* beta_p = ptr_off(lw.cond_beta, off_d);
      gate_ptr = ptr_off(lw.cond_gate, off_d);
      void* ag_p = ptr_off(lw.cond_adapter_gate, off_r);

      if (!skip_pre_norm) {
        if (!launch_k(*k_rmsnorm_affine_mod_, T, 1u, 1u, 256u, 1u, 1u, err,
                      d_x_io, lw.norm_w.dev_void_ptr(), gamma_p, beta_p,
                      d_x_hat_.dev_void_ptr(), T, D, eps)) {
          return false;
        }
      }
      if (hessians) {
        const std::string key = "model.layers." + std::to_string(layer_idx) + ".cond_in";
        if (!record_hessian(*hessians, key, d_x_hat_.dev_void_ptr(), T, D, err, hessian_weight)) {
          return false;
        }
      }
      if (!launch_linear(lw.cond_down_proj, d_x_hat_.dev_void_ptr(), nullptr,
                         d_adapter_.dev_void_ptr(), T, 0u, 0u, 0u, err)) {
        return false;
      }
      if (hessians == nullptr && T == 1u &&
          lw.cond_up_proj.kind == MatrixKind::BF16 && lw.cond_up_proj.helix_rank == 0u) {
        if (!launch_k(*k_adapter_scale_up_bf16_, (D + 7u) / 8u, 1u, 1u, 128u, 1u, 1u, err,
                      lw.cond_up_proj.data.dev_void_ptr(), d_adapter_.dev_void_ptr(), ag_p,
                      d_x_hat_.dev_void_ptr(), D, uint32_t{256u}, uint32_t{1u})) {
          return false;
        }
      } else {
        const uint32_t rank = 256u;
        if (!launch_k(*k_adapter_scale_, (T * rank + 255u) / 256u, 1u, 1u, 256u, 1u, 1u, err,
                      d_adapter_.dev_void_ptr(), ag_p, T, rank)) {
          return false;
        }
        if (hessians) {
          const std::string key = "model.layers." + std::to_string(layer_idx) + ".cond_mid";
          if (!record_hessian(*hessians, key, d_adapter_.dev_void_ptr(), T, 256u, err, hessian_weight)) {
            return false;
          }
        }
        if (!launch_linear(lw.cond_up_proj, d_adapter_.dev_void_ptr(), nullptr,
                           d_x_hat_.dev_void_ptr(), T, 0u, 0u, /*add_mode=*/1u, err)) {
          return false;
        }
      }
      mixer_in = d_x_hat_.dev_void_ptr();
    } else if (!skip_pre_norm) {
      if (!launch_k(*k_rmsnorm_, T, 1u, 1u, 256u, 1u, 1u, err,
                    d_x_io, lw.norm_w.dev_void_ptr(), d_normed_.dev_void_ptr(), T, D, eps)) {
        return false;
      }
    }

    if (hessians) {
      const std::string key = "model.layers." + std::to_string(layer_idx) + ".in_x";
      if (!record_hessian(*hessians, key, mixer_in, T, D, err, hessian_weight)) return false;
    }

    const DeviceMatrix* prepped_ftq2 = nullptr;
    bool prepped_q8 = false;
    bool prepped_bf16 = false;
    auto launch_shared_in = [&](const DeviceMatrix& mat, void* y_dst,
                                uint32_t out_stride, uint32_t col_offset) -> bool {
      bool reuse = false;
      if (mat.kind == MatrixKind::FTQ2) {
        reuse = (prepped_ftq2 != nullptr && same_fitq2_suh(*prepped_ftq2, mat));
      } else if (mat.kind == MatrixKind::Q8_0) {
        reuse = prepped_q8;
      } else if (mat.kind == MatrixKind::BF16) {
        reuse = prepped_bf16;
      }
      if (!launch_linear(mat, mixer_in, nullptr, y_dst, T, out_stride, col_offset, 0u, err, reuse)) {
        return false;
      }
      if (mat.kind == MatrixKind::FTQ2 && !reuse) prepped_ftq2 = &mat;
      if (mat.kind == MatrixKind::Q8_0) prepped_q8 = true;
      if (mat.kind == MatrixKind::BF16 && T >= 2u) prepped_bf16 = true;
      if (mat.helix_rank > 0u && T >= 2u) prepped_bf16 = false;
      return true;
    };

    auto try_t5p5_quad = [&](std::span<const CudaSharedProj> sp, bool& handled) -> bool {
      handled = false;
      if (T > 8u || k_gemv_fitq2_t5p5_mr8_quad_ == nullptr || sp.size() < 2u || sp.size() > 4u) return true;
      const auto& m0 = *sp[0].mat;
      if (m0.kind != MatrixKind::FTQ2 || m0.fitq2_code_id != 5u || m0.helix_rank > 0u) return true;
      for (size_t i = 1u; i < sp.size(); ++i) {
        const auto& mi = *sp[i].mat;
        if (mi.kind != MatrixKind::FTQ2 || mi.fitq2_code_id != 5u ||
            mi.helix_rank > 0u || !same_fitq2_suh(m0, mi)) {
          return true;
        }
      }
      const bool reuse = (prepped_ftq2 != nullptr && same_fitq2_suh(*prepped_ftq2, m0));
      if (!reuse) {
        void* suh = m0.fitq2_has_suh ? m0.suh.dev_void_ptr() : nullptr;
        if (!launch_k(*k_fitq2_prep_x_, (m0.cols + 1023u) / 1024u, T, 1u, 256u, 1u, 1u, err,
                      mixer_in, suh, d_fitq2_xq8_.dev_void_ptr(), d_fitq2_xds_.dev_void_ptr(),
                      T, m0.cols, m0.cols)) {
          return false;
        }
        prepped_ftq2 = &m0;
      }
      CudaSharedProj p[4]{};
      uint32_t pref[5]{0u, 0u, 0u, 0u, 0u};
      for (size_t i = 0u; i < 4u; ++i) {
        if (i < sp.size()) {
          p[i] = sp[i];
          pref[i + 1u] = pref[i] + (sp[i].mat->rows >> 4u);
        } else {
          p[i] = sp[0];
          pref[i + 1u] = pref[i];
        }
      }
      if (!launch_k(*k_gemv_fitq2_t5p5_mr8_quad_, pref[sp.size()], (T + 7u) / 8u, 1u, 256u, 1u, 1u, err,
                    p[0].mat->data.dev_void_ptr(), p[0].mat->scales.dev_void_ptr(), p[0].y_dst, p[0].mat->rows, p[0].out_stride, p[0].col_offset,
                    p[1].mat->data.dev_void_ptr(), p[1].mat->scales.dev_void_ptr(), p[1].y_dst, p[1].mat->rows, p[1].out_stride, p[1].col_offset,
                    p[2].mat->data.dev_void_ptr(), p[2].mat->scales.dev_void_ptr(), p[2].y_dst, p[2].mat->rows, p[2].out_stride, p[2].col_offset,
                    p[3].mat->data.dev_void_ptr(), p[3].mat->scales.dev_void_ptr(), p[3].y_dst, p[3].mat->rows, p[3].out_stride, p[3].col_offset,
                    pref[1], pref[2], pref[3], d_fitq2_xq8_.dev_void_ptr(), d_fitq2_xds_.dev_void_ptr(),
                    static_cast<uint32_t>(sp.size()), m0.cols, T)) {
        return false;
      }
      handled = true;
      return true;
    };

    if (lw.kind == LayerKind::Gdp) {
      const std::array<CudaSharedProj, 4> gdp_q = {{
          {&lw.v_proj, d_conv_raw_.dev_void_ptr(), 11264u, 0u},
          {&lw.k_proj, d_conv_raw_.dev_void_ptr(), 11264u, 9216u},
          {&lw.q_proj, d_conv_raw_.dev_void_ptr(), 11264u, 10752u},
          {&lw.z_proj, d_z_buf_.dev_void_ptr(), 0u, 0u},
      }};
      bool quad_done = false;
      if (!try_t5p5_quad(gdp_q, quad_done)) return false;
      if (!quad_done) {
        if (!launch_shared_in(lw.v_proj, d_conv_raw_.dev_void_ptr(), 11264u, 0u) ||
            !launch_shared_in(lw.k_proj, d_conv_raw_.dev_void_ptr(), 11264u, 9216u) ||
            !launch_shared_in(lw.q_proj, d_conv_raw_.dev_void_ptr(), 11264u, 10752u) ||
            !launch_shared_in(lw.z_proj, d_z_buf_.dev_void_ptr(), 0u, 0u)) {
          return false;
        }
      }
      if (T <= 256u && k_gemv_bf16_mr8_pair_ != nullptr &&
          lw.a_proj.kind == MatrixKind::BF16 && lw.b_proj.kind == MatrixKind::BF16 &&
          lw.a_proj.helix_rank == 0u && lw.b_proj.helix_rank == 0u &&
          (lw.a_proj.rows + lw.b_proj.rows) <= 512u && (lw.a_proj.cols & 7u) == 0u) {
        const uint32_t tot_r = lw.a_proj.rows + lw.b_proj.rows;
        if (!launch_k(*k_gemv_bf16_mr8_pair_, (tot_r + 3u) / 4u, (T + 7u) / 8u, 1u, 128u, 1u, 1u, err,
                      lw.a_proj.data.dev_void_ptr(), lw.b_proj.data.dev_void_ptr(),
                      d_a_raw_.dev_void_ptr(), d_b_raw_.dev_void_ptr(), mixer_in,
                      lw.a_proj.rows, lw.b_proj.rows, lw.a_proj.cols, T)) {
          return false;
        }
      } else {
        if (!launch_shared_in(lw.a_proj, d_a_raw_.dev_void_ptr(), 0u, 0u) ||
            !launch_shared_in(lw.b_proj, d_b_raw_.dev_void_ptr(), 0u, 0u)) {
          return false;
        }
      }

      const int32_t vgdp = virtual_gdp_slot(layer_idx, depth);
      if (T == 1u && use_batched_m1_state) {
        if (!launch_k(*k_gdp_step_m1_fused_, 8u, 1u, 1u, 256u, 1u, 1u, err,
                      d_conv_raw_.dev_void_ptr(), lw.conv_w.dev_void_ptr(),
                      d_a_raw_.dev_void_ptr(), d_b_raw_.dev_void_ptr(),
                      lw.a_log.dev_void_ptr(), lw.dt_bias.dev_void_ptr(),
                      d_z_buf_.dev_void_ptr(), lw.gdp_norm_w.dev_void_ptr(),
                      d_slot_gdp_s_ptrs_.dev_void_ptr(), d_slot_gdp_conv_ptrs_.dev_void_ptr(),
                      d_batch_slots_.dev_void_ptr(), d_attn_out_.dev_void_ptr(),
                      static_cast<uint32_t>(vgdp), uint32_t{1u}, eps)) {
          return false;
        }
      } else {
        void* s_ptr = ptr_off(sl.gdp_s, static_cast<size_t>(vgdp) * kGdpSFloats * sizeof(float));
        void* c_ptr = ptr_off(sl.gdp_conv, static_cast<size_t>(vgdp) * kGdpConvFloats * sizeof(float));
        const uint32_t ch = 11264u, koff = 9216u, qoff = 10752u;
        if (!launch_k(*k_gdp_conv1d_silu_, (ch + 255u) / 256u, 1u, 1u, 256u, 1u, 1u, err,
                      d_conv_raw_.dev_void_ptr(), lw.conv_w.dev_void_ptr(), c_ptr,
                      d_conv_out_.dev_void_ptr(), T, ch) ||
            !launch_k(*k_gdp_qk_norm_, 32u, T, 1u, 64u, 1u, 1u, err,
                      d_conv_out_.dev_void_ptr(), d_q_norm_.dev_void_ptr(),
                      d_k_norm_.dev_void_ptr(), T, ch, koff, qoff) ||
            !launch_k(*k_gdp_scalars_, (T * 288u + 255u) / 256u, 1u, 1u, 256u, 1u, 1u, err,
                      d_a_raw_.dev_void_ptr(), d_b_raw_.dev_void_ptr(),
                      lw.a_log.dev_void_ptr(), lw.dt_bias.dev_void_ptr(),
                      d_decay_.dev_void_ptr(), d_beta_.dev_void_ptr(), T) ||
            !launch_k(*k_gdp_scan_, 96u, 1u, 1u, 32u, 1u, 1u, err,
                      d_q_norm_.dev_void_ptr(), d_k_norm_.dev_void_ptr(),
                      d_conv_out_.dev_void_ptr(), d_decay_.dev_void_ptr(),
                      d_beta_.dev_void_ptr(), s_ptr, d_readout_.dev_void_ptr(), T, ch) ||
            !launch_k(*k_gdp_gated_rmsnorm_, 8u, T, 1u, 256u, 1u, 1u, err,
                      d_readout_.dev_void_ptr(), d_z_buf_.dev_void_ptr(),
                      lw.gdp_norm_w.dev_void_ptr(), d_attn_out_.dev_void_ptr(), T, eps)) {
          return false;
        }
      }
      if (hessians) {
        const std::string key = "model.layers." + std::to_string(layer_idx) + ".gdp_out";
        if (!record_hessian(*hessians, key, d_attn_out_.dev_void_ptr(), T, D, err, hessian_weight)) {
          return false;
        }
      }
      if (!launch_linear(lw.o_proj, d_attn_out_.dev_void_ptr(), nullptr,
                         d_mixer_out_.dev_void_ptr(), T, 0u, 0u, 0u, err)) {
        return false;
      }
    } else if (lw.kind == LayerKind::FullAttn) {
      const std::array<CudaSharedProj, 3> attn_q = {{
          {&lw.q_proj, d_q_attn_.dev_void_ptr(), 0u, 0u},
          {&lw.k_proj, d_k_attn_.dev_void_ptr(), 0u, 0u},
          {&lw.v_proj, d_v_attn_.dev_void_ptr(), 0u, 0u},
      }};
      bool attn_quad_done = false;
      if (!try_t5p5_quad(attn_q, attn_quad_done)) return false;
      if (!attn_quad_done) {
        if (!launch_shared_in(lw.q_proj, d_q_attn_.dev_void_ptr(), 0u, 0u) ||
            !launch_shared_in(lw.k_proj, d_k_attn_.dev_void_ptr(), 0u, 0u) ||
            !launch_shared_in(lw.v_proj, d_v_attn_.dev_void_ptr(), 0u, 0u)) {
          return false;
        }
      }
      const int32_t vattn = virtual_attn_slot(layer_idx, depth);
      const uint32_t kvd = 1024u;
      if (T >= 1u && T <= 8u && use_batched_m1_state) {
        // Device-side slot & pos lookup -> 100% CUDA-Graph-invariant across ALL slots & ALL pos for M=1..8!
        if (use_blendq_kv()) {
          const uint32_t kv_stride = kv_layer_stride_tokens();
          void* pt_ptr = batch_page_table_ptr();
          const uint32_t pt_stride = page_table_stride();
          if (!launch_k(*k_kv_append_blendq_batched_, 8u, T, 1u, 64u, 1u, 1u, err,
                        d_k_attn_.dev_void_ptr(), d_v_attn_.dev_void_ptr(),
                        d_slot_kv_k_ptrs_.dev_void_ptr(), d_slot_kv_v_ptrs_.dev_void_ptr(),
                        d_batch_slots_.dev_void_ptr(), d_batch_pos_.dev_void_ptr(),
                        static_cast<uint32_t>(vattn), kv_stride, T,
                        pt_ptr, pt_stride) ||
              !launch_k(*k_gqa_attn_batched_blendq_, 24u, T, 1u, 256u, 1u, 1u, err,
                        d_q_attn_.dev_void_ptr(), d_slot_kv_k_ptrs_.dev_void_ptr(),
                        d_slot_kv_v_ptrs_.dev_void_ptr(), d_batch_slots_.dev_void_ptr(),
                        d_batch_pos_.dev_void_ptr(), d_attn_out_.dev_void_ptr(),
                        static_cast<uint32_t>(vattn), kv_stride, T,
                        pt_ptr, pt_stride)) {
            return false;
          }
        } else {
          if (!launch_k(*k_kv_append_fp16_batched_, (kvd + 255u) / 256u, T, 1u, 256u, 1u, 1u, err,
                        d_k_attn_.dev_void_ptr(), d_v_attn_.dev_void_ptr(),
                        d_slot_kv_k_ptrs_.dev_void_ptr(), d_slot_kv_v_ptrs_.dev_void_ptr(),
                        d_batch_slots_.dev_void_ptr(), d_batch_pos_.dev_void_ptr(),
                        static_cast<uint32_t>(vattn), static_cast<uint32_t>(opts_.max_ctx),
                        T, kvd) ||
              !launch_k(*k_gqa_attn_batched_, 24u, T, 1u, 256u, 1u, 1u, err,
                        d_q_attn_.dev_void_ptr(), d_slot_kv_k_ptrs_.dev_void_ptr(),
                        d_slot_kv_v_ptrs_.dev_void_ptr(), d_batch_slots_.dev_void_ptr(),
                        d_batch_pos_.dev_void_ptr(), d_attn_out_.dev_void_ptr(),
                        static_cast<uint32_t>(vattn), static_cast<uint32_t>(opts_.max_ctx),
                        T)) {
            return false;
          }
        }
      } else {
        void* kc = slot_k_layer_ptr(sl, vattn);
        void* vc = slot_v_layer_ptr(sl, vattn);
        void* pt = slot_page_table_ptr(slot_idx);
        if (use_blendq_kv()) {
          if (!launch_k(*k_kv_append_blendq_, 8u, T, 1u, 64u, 1u, 1u, err,
                        d_k_attn_.dev_void_ptr(), d_v_attn_.dev_void_ptr(),
                        kc, vc, T, pos, static_cast<uint32_t>(vattn), pt)) {
            return false;
          }
        } else {
          if (!launch_k(*k_kv_append_fp16_, (T * kvd + 255u) / 256u, 1u, 1u, 256u, 1u, 1u, err,
                        d_k_attn_.dev_void_ptr(), d_v_attn_.dev_void_ptr(), kc, vc, T, pos, kvd)) {
            return false;
          }
        }
        if (!launch_gqa_single_slot(d_q_attn_.dev_void_ptr(), kc, vc, d_attn_out_.dev_void_ptr(),
                                    T, pos, static_cast<uint32_t>(vattn), pt, err)) {
          return false;
        }
      }
      if (hessians) {
        const std::string key = "model.layers." + std::to_string(layer_idx) + ".attn_out";
        if (!record_hessian(*hessians, key, d_attn_out_.dev_void_ptr(), T, D, err, hessian_weight)) {
          return false;
        }
      }
      if (!launch_linear(lw.o_proj, d_attn_out_.dev_void_ptr(), nullptr,
                         d_mixer_out_.dev_void_ptr(), T, 0u, 0u, 0u, err)) {
        return false;
      }
    } else {
      if (!launch_linear(lw.up_proj, mixer_in, nullptr, d_mlp_buf_.dev_void_ptr(), T, 0u, 0u, 0u, err)) {
        return false;
      }
      if (hessians == nullptr && k_relu2_fitq2_prep_x_ != nullptr &&
          lw.down_proj.kind == MatrixKind::FTQ2 && lw.down_proj.helix_rank == 0u) {
        void* suh = lw.down_proj.fitq2_has_suh ? lw.down_proj.suh.dev_void_ptr() : nullptr;
        if (!launch_k(*k_relu2_fitq2_prep_x_, (lw.down_proj.cols + 1023u) / 1024u, T, 1u,
                      256u, 1u, 1u, err,
                      d_mlp_buf_.dev_void_ptr(), suh, d_fitq2_xq8_.dev_void_ptr(),
                      d_fitq2_xds_.dev_void_ptr(), T, lw.down_proj.cols, lw.down_proj.cols) ||
            !launch_linear(lw.down_proj, d_mlp_buf_.dev_void_ptr(), nullptr,
                           d_mixer_out_.dev_void_ptr(), T, 0u, 0u, 0u, err, /*skip_prep_x=*/true)) {
          return false;
        }
      } else {
        const uint32_t n_mlp = T * 12288u;
        if (!launch_k(*k_relu2_, (n_mlp + 255u) / 256u, 1u, 1u, 256u, 1u, 1u, err,
                      d_mlp_buf_.dev_void_ptr(), n_mlp)) {
          return false;
        }
        if (hessians) {
          const std::string key = "model.layers." + std::to_string(layer_idx) + ".mlp_act";
          if (!record_hessian(*hessians, key, d_mlp_buf_.dev_void_ptr(), T, 12288u, err, hessian_weight)) {
            return false;
          }
        }
        if (!launch_linear(lw.down_proj, d_mlp_buf_.dev_void_ptr(), nullptr,
                           d_mixer_out_.dev_void_ptr(), T, 0u, 0u, 0u, err)) {
          return false;
        }
      }
    }

    if (lw.conditioned) {
      if (fuse_next_layer_idx >= 0) {
        const auto& nlw = layers_[static_cast<size_t>(fuse_next_layer_idx)];
        const size_t off_d = static_cast<size_t>(cond_slot_idx) * D * sizeof(float);
        return launch_k(*k_gated_residual_rmsnorm_affine_, T, 1u, 1u, 256u, 1u, 1u, err,
                        d_x_io, d_mixer_out_.dev_void_ptr(), gate_ptr,
                        nlw.norm_w.dev_void_ptr(), ptr_off(nlw.cond_gamma, off_d),
                        ptr_off(nlw.cond_beta, off_d), d_x_hat_.dev_void_ptr(), T, D, eps);
      }
      return launch_k(*k_gated_residual_, (T * D + 255u) / 256u, 1u, 1u, 256u, 1u, 1u, err,
                      d_x_io, d_mixer_out_.dev_void_ptr(), gate_ptr, d_x_io, T, D);
    }
    if (fuse_next_layer_idx >= 0) {
      const auto& nlw = layers_[static_cast<size_t>(fuse_next_layer_idx)];
      return launch_k(*k_add_rmsnorm_, T, 1u, 1u, 256u, 1u, 1u, err,
                      d_x_io, d_mixer_out_.dev_void_ptr(), nlw.norm_w.dev_void_ptr(),
                      d_normed_.dev_void_ptr(), T, D, eps);
    }
    const uint32_t n = T * D;
    return launch_k(*k_add_, (n + 255u) / 256u, 1u, 1u, 256u, 1u, 1u, err,
                    d_x_io, d_mixer_out_.dev_void_ptr(), d_x_io, n);
  }

  [[nodiscard]] bool run_chunk_gpu(
      SlotState& sl,
      int32_t slot_idx,
      int32_t chunk,
      int32_t pos,
      int32_t loops,
      bool capture_s3_s4,
      bool compute_z3_full,
      uint32_t n_opts,
      std::map<std::string, HessianSpace>* hessians,
      bool linear_depth_weighting,
      std::string& err,
      std::vector<float>* out_l37_chunk = nullptr,
      uint32_t l37_local_start = 0u,
      uint32_t l37_local_count = 0u) {
    const uint32_t T = static_cast<uint32_t>(chunk);
    const uint32_t u_pos = static_cast<uint32_t>(pos);
    const uint32_t D = 3072u;
    const float eps = static_cast<float>(cfg_.rms_norm_eps);
    const uint32_t chunk_floats = T * D;
    const bool allow_fuse = (hessians == nullptr);
    const bool m1_fused = (chunk == 1);

    for (int32_t l = 0; l < 14; ++l) {
      if (!run_layer_gpu(sl, slot_idx, l, 0, 0, T, u_pos, d_hidden_.dev_void_ptr(), hessians, 1.0, err,
                         allow_fuse && (l > 0), (allow_fuse && l < 13) ? (l + 1) : -1, m1_fused)) {
        return false;
      }
    }

    if (!launch_k(*k_copy_f32_, (chunk_floats + 1023u) / 1024u, 1u, 1u, 256u, 1u, 1u, err,
                  d_hidden_.dev_void_ptr(), d_h_in_.dev_void_ptr(), chunk_floats) ||
        !launch_k(*k_copy_f32_, (chunk_floats + 1023u) / 1024u, 1u, 1u, 256u, 1u, 1u, err,
                  d_hidden_.dev_void_ptr(), d_state_.dev_void_ptr(), chunk_floats)) {
      return false;
    }

    const size_t last_row_off = static_cast<size_t>(chunk - 1) * D * sizeof(float);
    for (int32_t depth = 0; depth < loops; ++depth) {
      const int32_t cidx = cond_state_index(loops, depth);
      const size_t seam_off = static_cast<size_t>(cidx) * D * sizeof(float);
      const double depth_w = linear_depth_weighting ? static_cast<double>(depth + 1) : 1.0;

      if (!launch_k(*k_seam_entry_, T, 1u, 1u, 256u, 1u, 1u, err,
                    d_state_.dev_void_ptr(), d_h_in_.dev_void_ptr(), seam_entry_norm_.dev_void_ptr(),
                    ptr_off(seam_entry_gamma_, seam_off), ptr_off(seam_entry_beta_, seam_off),
                    ptr_off(seam_input_mix_, seam_off), d_loop_input_.dev_void_ptr(),
                    d_hidden_.dev_void_ptr(), T, D, static_cast<uint32_t>(depth), eps)) {
        return false;
      }

      for (int32_t l = 14; l < 38; ++l) {
        if (!run_layer_gpu(sl, slot_idx, l, depth, cidx, T, u_pos, d_hidden_.dev_void_ptr(),
                           hessians, depth_w, err,
                           allow_fuse && (l > 14), (allow_fuse && l < 37) ? (l + 1) : -1, m1_fused)) {
          return false;
        }
      }

      if (hessians) {
        if (!record_hessian(*hessians, "state_update.in_x", d_loop_input_.dev_void_ptr(),
                            T, D, err, depth_w)) {
          return false;
        }
      }
      if (!launch_linear(state_update_proj_w_, d_loop_input_.dev_void_ptr(),
                         state_update_proj_b_.dev_void_ptr(), d_mixer_out_.dev_void_ptr(),
                         T, 0u, 0u, 0u, err)) {
        return false;
      }

      if (!launch_k(*k_state_update_exit_, (T * D + 255u) / 256u, 1u, 1u, 256u, 1u, 1u, err,
                    d_state_.dev_void_ptr(), d_hidden_.dev_void_ptr(), d_mixer_out_.dev_void_ptr(),
                    state_update_base_alpha_.dev_void_ptr(), ptr_off(seam_exit_gate_, seam_off),
                    T, D, static_cast<uint32_t>(depth))) {
        return false;
      }

      if (capture_s3_s4 && depth == loops - 2) {
        if (!launch_k(*k_copy_f32_, (D + 1023u) / 1024u, 1u, 1u, 256u, 1u, 1u, err,
                      ptr_off(d_state_, last_row_off), d_s3_last_.dev_void_ptr(), D)) {
          return false;
        }
      }
      if (capture_s3_s4 && depth == loops - 1) {
        if (!launch_k(*k_copy_f32_, (D + 1023u) / 1024u, 1u, 1u, 256u, 1u, 1u, err,
                      ptr_off(d_state_, last_row_off), d_s4_last_.dev_void_ptr(), D)) {
          return false;
        }
      }
    }

    // Capture post-K L37 recurrent exit BEFORE compute_z3_full can overwrite d_state_.
    if (out_l37_chunk != nullptr && l37_local_count > 0u) {
      out_l37_chunk->resize(static_cast<size_t>(l37_local_count) * D);
      if (!rt_.copy_d2h(out_l37_chunk->data(),
                        ptr_off(d_state_, static_cast<size_t>(l37_local_start) * D * sizeof(float)),
                        out_l37_chunk->size() * sizeof(float), err)) {
        return false;
      }
    }

    const int32_t out_cidx = loops - 1;
    if (!launch_k(*k_copy_f32_, (chunk_floats + 1023u) / 1024u, 1u, 1u, 256u, 1u, 1u, err,
                  d_state_.dev_void_ptr(), d_hidden_.dev_void_ptr(), chunk_floats)) {
      return false;
    }

    if (compute_z3_full && loops >= 2 && n_opts > 0u) {
      void* out_s_ptr = ptr_off(sl.gdp_s, static_cast<size_t>(kOutGdpFirstSlot) * kGdpSFloats * sizeof(float));
      void* out_c_ptr = ptr_off(sl.gdp_conv, static_cast<size_t>(kOutGdpFirstSlot) * kGdpConvFloats * sizeof(float));
      const uint32_t out_s_n = static_cast<uint32_t>(kOutGdpCount * kGdpSFloats);
      const uint32_t out_c_n = static_cast<uint32_t>(kOutGdpCount * kGdpConvFloats);
      if (!launch_k(*k_copy_f32_, (out_s_n + 1023u) / 1024u, 1u, 1u, 256u, 1u, 1u, err,
                    out_s_ptr, d_z3_gdp_s_.dev_void_ptr(), out_s_n) ||
          !launch_k(*k_copy_f32_, (out_c_n + 1023u) / 1024u, 1u, 1u, 256u, 1u, 1u, err,
                    out_c_ptr, d_z3_gdp_conv_.dev_void_ptr(), out_c_n)) {
        return false;
      }

      if (chunk == 1) {
        if (!launch_k(*k_copy_f32_, (D + 1023u) / 1024u, 1u, 1u, 256u, 1u, 1u, err,
                      d_s3_last_.dev_void_ptr(), d_z3_hidden_.dev_void_ptr(), D)) {
          return false;
        }
        for (int32_t l = 38; l < 52; ++l) {
          if (!run_layer_gpu(sl, slot_idx, l, 0, out_cidx, 1u, u_pos, d_z3_hidden_.dev_void_ptr(),
                             nullptr, 1.0, err, l > 38, (l < 51) ? (l + 1) : -1, true)) {
            return false;
          }
        }
        if (!launch_k(*k_rmsnorm_, 1u, 1u, 1u, 256u, 1u, 1u, err,
                      d_z3_hidden_.dev_void_ptr(), norm_f_.dev_void_ptr(),
                      d_z3_hidden_.dev_void_ptr(), uint32_t{1u}, D, eps) ||
            !launch_option_logits(d_z3_hidden_.dev_void_ptr(), n_opts,
                                  d_z3_opt_logits_.dev_void_ptr(),
                                  d_z3_full_logits_.dev_void_ptr(), err) ||
            !launch_k(*k_copy_f32_, (out_s_n + 1023u) / 1024u, 1u, 1u, 256u, 1u, 1u, err,
                      d_z3_gdp_s_.dev_void_ptr(), out_s_ptr, out_s_n) ||
            !launch_k(*k_copy_f32_, (out_c_n + 1023u) / 1024u, 1u, 1u, 256u, 1u, 1u, err,
                      d_z3_gdp_conv_.dev_void_ptr(), out_c_ptr, out_c_n)) {
          return false;
        }
        for (int32_t l = 38; l < 52; ++l) {
          if (!run_layer_gpu(sl, slot_idx, l, 0, out_cidx, 1u, u_pos, d_hidden_.dev_void_ptr(),
                             hessians, 1.0, err,
                             allow_fuse && (l > 38), (allow_fuse && l < 51) ? (l + 1) : -1, true)) {
            return false;
          }
        }
        return launch_k(*k_rmsnorm_, 1u, 1u, 1u, 256u, 1u, 1u, err,
                        d_hidden_.dev_void_ptr(), norm_f_.dev_void_ptr(),
                        d_hidden_.dev_void_ptr(), uint32_t{1u}, D, eps);
      }

      for (int32_t l = 38; l < 52; ++l) {
        if (!run_layer_gpu(sl, slot_idx, l, 0, out_cidx, T, u_pos, d_hidden_.dev_void_ptr(),
                           hessians, 1.0, err,
                           allow_fuse && (l > 38), (allow_fuse && l < 51) ? (l + 1) : -1, false)) {
          return false;
        }
      }
      if (!launch_k(*k_rmsnorm_, T, 1u, 1u, 256u, 1u, 1u, err,
                    d_hidden_.dev_void_ptr(), norm_f_.dev_void_ptr(),
                    d_hidden_.dev_void_ptr(), T, D, eps)) {
        return false;
      }

      if (!launch_k(*k_copy_f32_, (out_s_n + 1023u) / 1024u, 1u, 1u, 256u, 1u, 1u, err,
                    out_s_ptr, d_z3_gdp_s_post_.dev_void_ptr(), out_s_n) ||
          !launch_k(*k_copy_f32_, (out_c_n + 1023u) / 1024u, 1u, 1u, 256u, 1u, 1u, err,
                    out_c_ptr, d_z3_gdp_conv_post_.dev_void_ptr(), out_c_n) ||
          !copy_z3_kv_slice(slot_idx, u_pos, T, /*save_to_buf=*/true, err) ||
          !launch_k(*k_copy_f32_, (out_s_n + 1023u) / 1024u, 1u, 1u, 256u, 1u, 1u, err,
                    d_z3_gdp_s_.dev_void_ptr(), out_s_ptr, out_s_n) ||
          !launch_k(*k_copy_f32_, (out_c_n + 1023u) / 1024u, 1u, 1u, 256u, 1u, 1u, err,
                    d_z3_gdp_conv_.dev_void_ptr(), out_c_ptr, out_c_n)) {
        return false;
      }
      const uint32_t T_prev = T - 1u;
      for (int32_t l = 38; l < 52; ++l) {
        if (!run_layer_gpu(sl, slot_idx, l, 0, out_cidx, T_prev, u_pos, d_state_.dev_void_ptr(),
                           nullptr, 1.0, err, l > 38, (l < 51) ? (l + 1) : -1, false)) {
          return false;
        }
      }
      const uint32_t last_pos = u_pos + T - 1u;
      if (!launch_k(*k_copy_f32_, (D + 1023u) / 1024u, 1u, 1u, 256u, 1u, 1u, err,
                    d_s3_last_.dev_void_ptr(), d_z3_hidden_.dev_void_ptr(), D)) {
        return false;
      }
      for (int32_t l = 38; l < 52; ++l) {
        if (!run_layer_gpu(sl, slot_idx, l, 0, out_cidx, 1u, last_pos, d_z3_hidden_.dev_void_ptr(),
                           nullptr, 1.0, err, l > 38, (l < 51) ? (l + 1) : -1, false)) {
          return false;
        }
      }
      if (!launch_k(*k_rmsnorm_, 1u, 1u, 1u, 256u, 1u, 1u, err,
                    d_z3_hidden_.dev_void_ptr(), norm_f_.dev_void_ptr(),
                    d_z3_hidden_.dev_void_ptr(), uint32_t{1u}, D, eps) ||
          !launch_option_logits(d_z3_hidden_.dev_void_ptr(), n_opts,
                                d_z3_opt_logits_.dev_void_ptr(),
                                d_z3_full_logits_.dev_void_ptr(), err)) {
        return false;
      }
      return launch_k(*k_copy_f32_, (out_s_n + 1023u) / 1024u, 1u, 1u, 256u, 1u, 1u, err,
                      d_z3_gdp_s_post_.dev_void_ptr(), out_s_ptr, out_s_n) &&
             launch_k(*k_copy_f32_, (out_c_n + 1023u) / 1024u, 1u, 1u, 256u, 1u, 1u, err,
                      d_z3_gdp_conv_post_.dev_void_ptr(), out_c_ptr, out_c_n) &&
             copy_z3_kv_slice(slot_idx, u_pos, T, /*save_to_buf=*/false, err);
    }

    for (int32_t l = 38; l < 52; ++l) {
      if (!run_layer_gpu(sl, slot_idx, l, 0, out_cidx, T, u_pos, d_hidden_.dev_void_ptr(), hessians, 1.0, err,
                         allow_fuse && (l > 38), (allow_fuse && l < 51) ? (l + 1) : -1, m1_fused)) {
        return false;
      }
    }
    return launch_k(*k_rmsnorm_, T, 1u, 1u, 256u, 1u, 1u, err,
                    d_hidden_.dev_void_ptr(), norm_f_.dev_void_ptr(),
                    d_hidden_.dev_void_ptr(), T, D, eps);
  }

  // Packed multi-slot layer execution: ONE Tensor Core MMA GEMM across all B slots!
  [[nodiscard]] bool run_packed_layer_gpu(
      const std::vector<PackedSlice>& slices,
      uint32_t total_tok,
      bool all_len1,
      int32_t layer_idx,
      int32_t depth,
      int32_t cond_slot_idx,
      void* d_x_io,
      bool skip_pre_norm,
      int32_t fuse_next_layer_idx,
      std::string& err) {
    const auto& lw = layers_[static_cast<size_t>(layer_idx)];
    const uint32_t D = 3072u;
    const float eps = static_cast<float>(cfg_.rms_norm_eps);

    void* mixer_in = d_normed_.dev_void_ptr();
    void* gate_ptr = nullptr;
    if (lw.conditioned) {
      const size_t off_d = static_cast<size_t>(cond_slot_idx) * D * sizeof(float);
      const size_t off_r = static_cast<size_t>(cond_slot_idx) * 256u * sizeof(float);
      void* gamma_p = ptr_off(lw.cond_gamma, off_d);
      void* beta_p = ptr_off(lw.cond_beta, off_d);
      gate_ptr = ptr_off(lw.cond_gate, off_d);
      void* ag_p = ptr_off(lw.cond_adapter_gate, off_r);

      if (!skip_pre_norm) {
        if (!launch_k(*k_rmsnorm_affine_mod_, total_tok, 1u, 1u, 256u, 1u, 1u, err,
                      d_x_io, lw.norm_w.dev_void_ptr(), gamma_p, beta_p,
                      d_x_hat_.dev_void_ptr(), total_tok, D, eps)) {
          return false;
        }
      }
      if (!launch_linear(lw.cond_down_proj, d_x_hat_.dev_void_ptr(), nullptr,
                         d_adapter_.dev_void_ptr(), total_tok, 0u, 0u, 0u, err)) {
        return false;
      }
      if (total_tok == 1u &&
          lw.cond_up_proj.kind == MatrixKind::BF16 && lw.cond_up_proj.helix_rank == 0u) {
        if (!launch_k(*k_adapter_scale_up_bf16_, (D + 7u) / 8u, 1u, 1u, 128u, 1u, 1u, err,
                      lw.cond_up_proj.data.dev_void_ptr(), d_adapter_.dev_void_ptr(), ag_p,
                      d_x_hat_.dev_void_ptr(), D, uint32_t{256u}, uint32_t{1u})) {
          return false;
        }
      } else {
        const uint32_t rank = 256u;
        if (!launch_k(*k_adapter_scale_, (total_tok * rank + 255u) / 256u, 1u, 1u, 256u, 1u, 1u, err,
                      d_adapter_.dev_void_ptr(), ag_p, total_tok, rank) ||
            !launch_linear(lw.cond_up_proj, d_adapter_.dev_void_ptr(), nullptr,
                           d_x_hat_.dev_void_ptr(), total_tok, 0u, 0u, /*add_mode=*/1u, err)) {
          return false;
        }
      }
      mixer_in = d_x_hat_.dev_void_ptr();
    } else if (!skip_pre_norm) {
      if (!launch_k(*k_rmsnorm_, total_tok, 1u, 1u, 256u, 1u, 1u, err,
                    d_x_io, lw.norm_w.dev_void_ptr(), d_normed_.dev_void_ptr(), total_tok, D, eps)) {
        return false;
      }
    }

    const DeviceMatrix* prepped_ftq2 = nullptr;
    bool prepped_q8 = false;
    bool prepped_bf16 = false;
    auto launch_shared_in = [&](const DeviceMatrix& mat, void* y_dst,
                                uint32_t out_stride, uint32_t col_offset) -> bool {
      bool reuse = false;
      if (mat.kind == MatrixKind::FTQ2) {
        reuse = (prepped_ftq2 != nullptr && same_fitq2_suh(*prepped_ftq2, mat));
      } else if (mat.kind == MatrixKind::Q8_0) {
        reuse = prepped_q8;
      } else if (mat.kind == MatrixKind::BF16) {
        reuse = prepped_bf16;
      }
      if (!launch_linear(mat, mixer_in, nullptr, y_dst, total_tok, out_stride, col_offset, 0u, err, reuse)) {
        return false;
      }
      if (mat.kind == MatrixKind::FTQ2 && !reuse) prepped_ftq2 = &mat;
      if (mat.kind == MatrixKind::Q8_0) prepped_q8 = true;
      if (mat.kind == MatrixKind::BF16 && total_tok >= 2u) prepped_bf16 = true;
      if (mat.helix_rank > 0u && total_tok >= 2u) prepped_bf16 = false;
      return true;
    };

    if (lw.kind == LayerKind::Gdp) {
      if (!launch_shared_in(lw.v_proj, d_conv_raw_.dev_void_ptr(), 11264u, 0u) ||
          !launch_shared_in(lw.k_proj, d_conv_raw_.dev_void_ptr(), 11264u, 9216u) ||
          !launch_shared_in(lw.q_proj, d_conv_raw_.dev_void_ptr(), 11264u, 10752u) ||
          !launch_shared_in(lw.z_proj, d_z_buf_.dev_void_ptr(), 0u, 0u) ||
          !launch_shared_in(lw.a_proj, d_a_raw_.dev_void_ptr(), 0u, 0u) ||
          !launch_shared_in(lw.b_proj, d_b_raw_.dev_void_ptr(), 0u, 0u)) {
        return false;
      }
      const int32_t vgdp = virtual_gdp_slot(layer_idx, depth);
      if (all_len1) {
        const uint32_t B = static_cast<uint32_t>(slices.size());
        if (!launch_k(*k_gdp_step_m1_fused_, 8u, B, 1u, 256u, 1u, 1u, err,
                      d_conv_raw_.dev_void_ptr(), lw.conv_w.dev_void_ptr(),
                      d_a_raw_.dev_void_ptr(), d_b_raw_.dev_void_ptr(),
                      lw.a_log.dev_void_ptr(), lw.dt_bias.dev_void_ptr(),
                      d_z_buf_.dev_void_ptr(), lw.gdp_norm_w.dev_void_ptr(),
                      d_slot_gdp_s_ptrs_.dev_void_ptr(), d_slot_gdp_conv_ptrs_.dev_void_ptr(),
                      d_batch_slots_.dev_void_ptr(), d_attn_out_.dev_void_ptr(),
                      static_cast<uint32_t>(vgdp), B, eps)) {
          return false;
        }
      } else {
        const uint32_t ch = 11264u, koff = 9216u, qoff = 10752u;
        for (const auto& ps : slices) {
          const auto& sl = slots_[static_cast<size_t>(ps.slot)];
          void* c_ptr = ptr_off(sl.gdp_conv, static_cast<size_t>(vgdp) * kGdpConvFloats * sizeof(float));
          void* raw_p = ptr_off(d_conv_raw_, static_cast<size_t>(ps.tok_off) * ch * sizeof(float));
          void* out_p = ptr_off(d_conv_out_, static_cast<size_t>(ps.tok_off) * ch * sizeof(float));
          if (!launch_k(*k_gdp_conv1d_silu_, (ch + 255u) / 256u, 1u, 1u, 256u, 1u, 1u, err,
                        raw_p, lw.conv_w.dev_void_ptr(), c_ptr, out_p, ps.tok_len, ch)) {
            return false;
          }
        }
        if (!launch_k(*k_gdp_qk_norm_, 32u, total_tok, 1u, 64u, 1u, 1u, err,
                      d_conv_out_.dev_void_ptr(), d_q_norm_.dev_void_ptr(),
                      d_k_norm_.dev_void_ptr(), total_tok, ch, koff, qoff) ||
            !launch_k(*k_gdp_scalars_, (total_tok * 288u + 255u) / 256u, 1u, 1u, 256u, 1u, 1u, err,
                      d_a_raw_.dev_void_ptr(), d_b_raw_.dev_void_ptr(),
                      lw.a_log.dev_void_ptr(), lw.dt_bias.dev_void_ptr(),
                      d_decay_.dev_void_ptr(), d_beta_.dev_void_ptr(), total_tok)) {
          return false;
        }
        for (const auto& ps : slices) {
          const auto& sl = slots_[static_cast<size_t>(ps.slot)];
          void* s_ptr = ptr_off(sl.gdp_s, static_cast<size_t>(vgdp) * kGdpSFloats * sizeof(float));
          void* qn_p = ptr_off(d_q_norm_, static_cast<size_t>(ps.tok_off) * 512u * sizeof(float));
          void* kn_p = ptr_off(d_k_norm_, static_cast<size_t>(ps.tok_off) * 1536u * sizeof(float));
          void* vc_p = ptr_off(d_conv_out_, static_cast<size_t>(ps.tok_off) * ch * sizeof(float));
          void* dc_p = ptr_off(d_decay_, static_cast<size_t>(ps.tok_off) * 96u * sizeof(float));
          void* bt_p = ptr_off(d_beta_, static_cast<size_t>(ps.tok_off) * 288u * sizeof(float));
          void* ro_p = ptr_off(d_readout_, static_cast<size_t>(ps.tok_off) * D * sizeof(float));
          if (!launch_k(*k_gdp_scan_, 96u, 1u, 1u, 32u, 1u, 1u, err,
                        qn_p, kn_p, vc_p, dc_p, bt_p, s_ptr, ro_p, ps.tok_len, ch)) {
            return false;
          }
        }
        if (!launch_k(*k_gdp_gated_rmsnorm_, 8u, total_tok, 1u, 256u, 1u, 1u, err,
                      d_readout_.dev_void_ptr(), d_z_buf_.dev_void_ptr(),
                      lw.gdp_norm_w.dev_void_ptr(), d_attn_out_.dev_void_ptr(), total_tok, eps)) {
          return false;
        }
      }
      if (!launch_linear(lw.o_proj, d_attn_out_.dev_void_ptr(), nullptr,
                         d_mixer_out_.dev_void_ptr(), total_tok, 0u, 0u, 0u, err)) {
        return false;
      }
    } else if (lw.kind == LayerKind::FullAttn) {
      if (!launch_shared_in(lw.q_proj, d_q_attn_.dev_void_ptr(), 0u, 0u) ||
          !launch_shared_in(lw.k_proj, d_k_attn_.dev_void_ptr(), 0u, 0u) ||
          !launch_shared_in(lw.v_proj, d_v_attn_.dev_void_ptr(), 0u, 0u)) {
        return false;
      }
      const int32_t vattn = virtual_attn_slot(layer_idx, depth);
      const uint32_t kvd = 1024u;
      if (all_len1) {
        const uint32_t B = static_cast<uint32_t>(slices.size());
        if (use_blendq_kv()) {
          const uint32_t kv_stride = kv_layer_stride_tokens();
          void* pt_ptr = batch_page_table_ptr();
          const uint32_t pt_stride = page_table_stride();
          if (!launch_k(*k_kv_append_blendq_batched_, 8u, B, 1u, 64u, 1u, 1u, err,
                        d_k_attn_.dev_void_ptr(), d_v_attn_.dev_void_ptr(),
                        d_slot_kv_k_ptrs_.dev_void_ptr(), d_slot_kv_v_ptrs_.dev_void_ptr(),
                        d_batch_slots_.dev_void_ptr(), d_batch_pos_.dev_void_ptr(),
                        static_cast<uint32_t>(vattn), kv_stride, B,
                        pt_ptr, pt_stride) ||
              !launch_k(*k_gqa_attn_batched_blendq_, 24u, B, 1u, 256u, 1u, 1u, err,
                        d_q_attn_.dev_void_ptr(), d_slot_kv_k_ptrs_.dev_void_ptr(),
                        d_slot_kv_v_ptrs_.dev_void_ptr(), d_batch_slots_.dev_void_ptr(),
                        d_batch_pos_.dev_void_ptr(), d_attn_out_.dev_void_ptr(),
                        static_cast<uint32_t>(vattn), kv_stride, B,
                        pt_ptr, pt_stride)) {
            return false;
          }
        } else {
          if (!launch_k(*k_kv_append_fp16_batched_, (kvd + 255u) / 256u, B, 1u, 256u, 1u, 1u, err,
                        d_k_attn_.dev_void_ptr(), d_v_attn_.dev_void_ptr(),
                        d_slot_kv_k_ptrs_.dev_void_ptr(), d_slot_kv_v_ptrs_.dev_void_ptr(),
                        d_batch_slots_.dev_void_ptr(), d_batch_pos_.dev_void_ptr(),
                        static_cast<uint32_t>(vattn), static_cast<uint32_t>(opts_.max_ctx), B, kvd) ||
              !launch_k(*k_gqa_attn_batched_, 24u, B, 1u, 256u, 1u, 1u, err,
                        d_q_attn_.dev_void_ptr(), d_slot_kv_k_ptrs_.dev_void_ptr(),
                        d_slot_kv_v_ptrs_.dev_void_ptr(), d_batch_slots_.dev_void_ptr(),
                        d_batch_pos_.dev_void_ptr(), d_attn_out_.dev_void_ptr(),
                        static_cast<uint32_t>(vattn), static_cast<uint32_t>(opts_.max_ctx), B)) {
            return false;
          }
        }
      } else {
        for (const auto& ps : slices) {
          const auto& sl = slots_[static_cast<size_t>(ps.slot)];
          void* kc = slot_k_layer_ptr(sl, vattn);
          void* vc = slot_v_layer_ptr(sl, vattn);
          void* pt = slot_page_table_ptr(ps.slot);
          void* qp = ptr_off(d_q_attn_, static_cast<size_t>(ps.tok_off) * D * sizeof(float));
          void* kp = ptr_off(d_k_attn_, static_cast<size_t>(ps.tok_off) * kvd * sizeof(float));
          void* vp = ptr_off(d_v_attn_, static_cast<size_t>(ps.tok_off) * kvd * sizeof(float));
          void* ao = ptr_off(d_attn_out_, static_cast<size_t>(ps.tok_off) * D * sizeof(float));
          if (use_blendq_kv()) {
            if (!launch_k(*k_kv_append_blendq_, 8u, ps.tok_len, 1u, 64u, 1u, 1u, err,
                          kp, vp, kc, vc, ps.tok_len, ps.start_pos, static_cast<uint32_t>(vattn),
                          pt)) {
              return false;
            }
          } else {
            if (!launch_k(*k_kv_append_fp16_, (ps.tok_len * kvd + 255u) / 256u, 1u, 1u,
                          256u, 1u, 1u, err, kp, vp, kc, vc, ps.tok_len, ps.start_pos, kvd)) {
              return false;
            }
          }
          if (!launch_gqa_single_slot(qp, kc, vc, ao,
                                      ps.tok_len, ps.start_pos, static_cast<uint32_t>(vattn),
                                      pt, err)) {
            return false;
          }
        }
      }
      if (!launch_linear(lw.o_proj, d_attn_out_.dev_void_ptr(), nullptr,
                         d_mixer_out_.dev_void_ptr(), total_tok, 0u, 0u, 0u, err)) {
        return false;
      }
    } else {
      if (!launch_linear(lw.up_proj, mixer_in, nullptr, d_mlp_buf_.dev_void_ptr(),
                         total_tok, 0u, 0u, 0u, err)) {
        return false;
      }
      const uint32_t n_mlp = total_tok * 12288u;
      if (!launch_k(*k_relu2_, (n_mlp + 255u) / 256u, 1u, 1u, 256u, 1u, 1u, err,
                    d_mlp_buf_.dev_void_ptr(), n_mlp) ||
          !launch_linear(lw.down_proj, d_mlp_buf_.dev_void_ptr(), nullptr,
                         d_mixer_out_.dev_void_ptr(), total_tok, 0u, 0u, 0u, err)) {
        return false;
      }
    }

    if (lw.conditioned) {
      if (fuse_next_layer_idx >= 0) {
        const auto& nlw = layers_[static_cast<size_t>(fuse_next_layer_idx)];
        const size_t off_d = static_cast<size_t>(cond_slot_idx) * D * sizeof(float);
        return launch_k(*k_gated_residual_rmsnorm_affine_, total_tok, 1u, 1u, 256u, 1u, 1u, err,
                        d_x_io, d_mixer_out_.dev_void_ptr(), gate_ptr,
                        nlw.norm_w.dev_void_ptr(), ptr_off(nlw.cond_gamma, off_d),
                        ptr_off(nlw.cond_beta, off_d), d_x_hat_.dev_void_ptr(), total_tok, D, eps);
      }
      return launch_k(*k_gated_residual_, (total_tok * D + 255u) / 256u, 1u, 1u, 256u, 1u, 1u, err,
                      d_x_io, d_mixer_out_.dev_void_ptr(), gate_ptr, d_x_io, total_tok, D);
    }
    if (fuse_next_layer_idx >= 0) {
      const auto& nlw = layers_[static_cast<size_t>(fuse_next_layer_idx)];
      return launch_k(*k_add_rmsnorm_, total_tok, 1u, 1u, 256u, 1u, 1u, err,
                      d_x_io, d_mixer_out_.dev_void_ptr(), nlw.norm_w.dev_void_ptr(),
                      d_normed_.dev_void_ptr(), total_tok, D, eps);
    }
    const uint32_t n = total_tok * D;
    return launch_k(*k_add_, (n + 255u) / 256u, 1u, 1u, 256u, 1u, 1u, err,
                    d_x_io, d_mixer_out_.dev_void_ptr(), d_x_io, n);
  }

  template <typename OptGetterFn>
  [[nodiscard]] bool run_packed_chunk_gpu(
      const std::vector<PackedSlice>& slices,
      uint32_t total_tok,
      bool all_len1,
      int32_t loops,
      OptGetterFn&& get_opts,
      std::vector<std::vector<float>>& z3_opts_out,
      std::string& err,
      std::vector<float>* out_l37_chunk = nullptr) {
    const uint32_t D = 3072u;
    const float eps = static_cast<float>(cfg_.rms_norm_eps);
    const uint32_t chunk_floats = total_tok * D;

    uint32_t n_finals = 0u;
    bool any_s3_s4 = false;
    std::vector<size_t> z3_slice_indices;
    for (size_t i = 0; i < slices.size(); ++i) {
      if (slices[i].is_final) ++n_finals;
      if (slices[i].capture_s3_s4) any_s3_s4 = true;
      if (slices[i].compute_z3_full) z3_slice_indices.push_back(i);
    }

    for (int32_t l = 0; l < 14; ++l) {
      if (!run_packed_layer_gpu(slices, total_tok, all_len1, l, 0, 0, d_hidden_.dev_void_ptr(),
                                l > 0, (l < 13) ? (l + 1) : -1, err)) {
        return false;
      }
    }

    if (!launch_k(*k_copy_f32_, (chunk_floats + 1023u) / 1024u, 1u, 1u, 256u, 1u, 1u, err,
                  d_hidden_.dev_void_ptr(), d_h_in_.dev_void_ptr(), chunk_floats) ||
        !launch_k(*k_copy_f32_, (chunk_floats + 1023u) / 1024u, 1u, 1u, 256u, 1u, 1u, err,
                  d_hidden_.dev_void_ptr(), d_state_.dev_void_ptr(), chunk_floats)) {
      return false;
    }

    for (int32_t depth = 0; depth < loops; ++depth) {
      const int32_t cidx = cond_state_index(loops, depth);
      const size_t seam_off = static_cast<size_t>(cidx) * D * sizeof(float);

      if (!launch_k(*k_seam_entry_, total_tok, 1u, 1u, 256u, 1u, 1u, err,
                    d_state_.dev_void_ptr(), d_h_in_.dev_void_ptr(), seam_entry_norm_.dev_void_ptr(),
                    ptr_off(seam_entry_gamma_, seam_off), ptr_off(seam_entry_beta_, seam_off),
                    ptr_off(seam_input_mix_, seam_off), d_loop_input_.dev_void_ptr(),
                    d_hidden_.dev_void_ptr(), total_tok, D, static_cast<uint32_t>(depth), eps)) {
        return false;
      }

      for (int32_t l = 14; l < 38; ++l) {
        if (!run_packed_layer_gpu(slices, total_tok, all_len1, l, depth, cidx,
                                  d_hidden_.dev_void_ptr(), l > 14, (l < 37) ? (l + 1) : -1, err)) {
          return false;
        }
      }

      if (!launch_linear(state_update_proj_w_, d_loop_input_.dev_void_ptr(),
                         state_update_proj_b_.dev_void_ptr(), d_mixer_out_.dev_void_ptr(),
                         total_tok, 0u, 0u, 0u, err) ||
          !launch_k(*k_state_update_exit_, (total_tok * D + 255u) / 256u, 1u, 1u, 256u, 1u, 1u, err,
                    d_state_.dev_void_ptr(), d_hidden_.dev_void_ptr(), d_mixer_out_.dev_void_ptr(),
                    state_update_base_alpha_.dev_void_ptr(), ptr_off(seam_exit_gate_, seam_off),
                    total_tok, D, static_cast<uint32_t>(depth))) {
        return false;
      }

      if (any_s3_s4 && n_finals > 0u && depth == loops - 2) {
        if (!launch_k(*k_gather_rows_f32_, n_finals, 1u, 1u, 256u, 1u, 1u, err,
                      d_state_.dev_void_ptr(), d_batch_row_idx_.dev_void_ptr(),
                      d_batch_s3_.dev_void_ptr(), n_finals, D)) {
          return false;
        }
      }
      if (any_s3_s4 && n_finals > 0u && depth == loops - 1) {
        if (!launch_k(*k_gather_rows_f32_, n_finals, 1u, 1u, 256u, 1u, 1u, err,
                      d_state_.dev_void_ptr(), d_batch_row_idx_.dev_void_ptr(),
                      d_batch_s4_.dev_void_ptr(), n_finals, D)) {
          return false;
        }
      }
    }

    // Capture post-K L37 recurrent exit BEFORE compute_z3_full can overwrite d_state_.
    if (out_l37_chunk != nullptr) {
      out_l37_chunk->resize(static_cast<size_t>(chunk_floats));
      if (!rt_.copy_d2h(out_l37_chunk->data(), d_state_.dev_void_ptr(),
                        out_l37_chunk->size() * sizeof(float), err)) {
        return false;
      }
    }

    const int32_t out_cidx = loops - 1;
    if (!launch_k(*k_copy_f32_, (chunk_floats + 1023u) / 1024u, 1u, 1u, 256u, 1u, 1u, err,
                  d_state_.dev_void_ptr(), d_hidden_.dev_void_ptr(), chunk_floats)) {
      return false;
    }

    struct SavedOutGdp {
      std::vector<float> s;
      std::vector<float> c;
    };
    std::vector<SavedOutGdp> pre_z3_gdp;
    const uint32_t out_s_n = static_cast<uint32_t>(kOutGdpCount * kGdpSFloats);
    const uint32_t out_c_n = static_cast<uint32_t>(kOutGdpCount * kGdpConvFloats);
    if (!z3_slice_indices.empty()) {
      pre_z3_gdp.resize(z3_slice_indices.size());
      for (size_t zi = 0; zi < z3_slice_indices.size(); ++zi) {
        const auto& ps = slices[z3_slice_indices[zi]];
        auto& sl = slots_[static_cast<size_t>(ps.slot)];
        void* out_s_ptr = ptr_off(sl.gdp_s, static_cast<size_t>(kOutGdpFirstSlot) * kGdpSFloats * sizeof(float));
        void* out_c_ptr = ptr_off(sl.gdp_conv, static_cast<size_t>(kOutGdpFirstSlot) * kGdpConvFloats * sizeof(float));
        pre_z3_gdp[zi].s.resize(out_s_n);
        pre_z3_gdp[zi].c.resize(out_c_n);
        if (!rt_.copy_d2h(pre_z3_gdp[zi].s.data(), out_s_ptr, out_s_n * sizeof(float), err) ||
            !rt_.copy_d2h(pre_z3_gdp[zi].c.data(), out_c_ptr, out_c_n * sizeof(float), err)) {
          return false;
        }
      }
    }

    for (int32_t l = 38; l < 52; ++l) {
      if (!run_packed_layer_gpu(slices, total_tok, all_len1, l, 0, out_cidx,
                                d_hidden_.dev_void_ptr(), l > 38, (l < 51) ? (l + 1) : -1, err)) {
        return false;
      }
    }
    if (!launch_k(*k_rmsnorm_, total_tok, 1u, 1u, 256u, 1u, 1u, err,
                  d_hidden_.dev_void_ptr(), norm_f_.dev_void_ptr(),
                  d_hidden_.dev_void_ptr(), total_tok, D, eps)) {
      return false;
    }

    for (size_t zi = 0; zi < z3_slice_indices.size(); ++zi) {
      const auto& ps = slices[z3_slice_indices[zi]];
      auto& sl = slots_[static_cast<size_t>(ps.slot)];
      const auto opts = get_opts(ps.item_idx);
      const uint32_t n_opts = static_cast<uint32_t>(opts.size());
      void* out_s_ptr = ptr_off(sl.gdp_s, static_cast<size_t>(kOutGdpFirstSlot) * kGdpSFloats * sizeof(float));
      void* out_c_ptr = ptr_off(sl.gdp_conv, static_cast<size_t>(kOutGdpFirstSlot) * kGdpConvFloats * sizeof(float));

      if (!launch_k(*k_copy_f32_, (out_s_n + 1023u) / 1024u, 1u, 1u, 256u, 1u, 1u, err,
                    out_s_ptr, d_z3_gdp_s_post_.dev_void_ptr(), out_s_n) ||
          !launch_k(*k_copy_f32_, (out_c_n + 1023u) / 1024u, 1u, 1u, 256u, 1u, 1u, err,
                    out_c_ptr, d_z3_gdp_conv_post_.dev_void_ptr(), out_c_n) ||
          !copy_z3_kv_slice(ps.slot, ps.start_pos, ps.tok_len, /*save_to_buf=*/true, err) ||
          !rt_.copy_h2d_async(out_s_ptr, pre_z3_gdp[zi].s.data(), out_s_n * sizeof(float), err) ||
          !rt_.copy_h2d_async(out_c_ptr, pre_z3_gdp[zi].c.data(), out_c_n * sizeof(float), err) ||
          !rt_.copy_h2d_async(d_opt_ids_.dev_void_ptr(), opts.data(), n_opts * sizeof(int32_t), err)) {
        return false;
      }

      if (ps.tok_len > 1u) {
        void* prefix_ptr = ptr_off(d_state_, static_cast<size_t>(ps.tok_off) * D * sizeof(float));
        for (int32_t l = 38; l < 52; ++l) {
          if (!run_layer_gpu(sl, ps.slot, l, 0, out_cidx, ps.tok_len - 1u, ps.start_pos, prefix_ptr,
                             nullptr, 1.0, err, l > 38, (l < 51) ? (l + 1) : -1, false)) {
            return false;
          }
        }
      }
      const uint32_t last_pos = ps.start_pos + ps.tok_len - 1u;
      void* s3_ptr = ptr_off(d_batch_s3_, static_cast<size_t>(ps.final_rank) * D * sizeof(float));
      if (!launch_k(*k_copy_f32_, (D + 1023u) / 1024u, 1u, 1u, 256u, 1u, 1u, err,
                    s3_ptr, d_z3_hidden_.dev_void_ptr(), D)) {
        return false;
      }
      for (int32_t l = 38; l < 52; ++l) {
        if (!run_layer_gpu(sl, ps.slot, l, 0, out_cidx, 1u, last_pos, d_z3_hidden_.dev_void_ptr(),
                           nullptr, 1.0, err, l > 38, (l < 51) ? (l + 1) : -1, false)) {
          return false;
        }
      }
      if (!launch_k(*k_rmsnorm_, 1u, 1u, 1u, 256u, 1u, 1u, err,
                    d_z3_hidden_.dev_void_ptr(), norm_f_.dev_void_ptr(),
                    d_z3_hidden_.dev_void_ptr(), uint32_t{1u}, D, eps) ||
          !launch_option_logits(d_z3_hidden_.dev_void_ptr(), n_opts,
                                d_z3_opt_logits_.dev_void_ptr(),
                                d_z3_full_logits_.dev_void_ptr(), err) ||
          !launch_k(*k_copy_f32_, (out_s_n + 1023u) / 1024u, 1u, 1u, 256u, 1u, 1u, err,
                    d_z3_gdp_s_post_.dev_void_ptr(), out_s_ptr, out_s_n) ||
          !launch_k(*k_copy_f32_, (out_c_n + 1023u) / 1024u, 1u, 1u, 256u, 1u, 1u, err,
                    d_z3_gdp_conv_post_.dev_void_ptr(), out_c_ptr, out_c_n) ||
          !copy_z3_kv_slice(ps.slot, ps.start_pos, ps.tok_len, /*save_to_buf=*/false, err)) {
        return false;
      }
      auto& dst = z3_opts_out[ps.item_idx];
      dst.resize(n_opts);
      if (can_fast_gather_options()) {
        if (!rt_.copy_d2h(dst.data(), d_z3_opt_logits_.dev_void_ptr(), n_opts * sizeof(float), err)) {
          return false;
        }
      } else {
        std::vector<float> full(static_cast<size_t>(cfg_.vocab_size));
        if (!rt_.copy_d2h(full.data(), d_z3_full_logits_.dev_void_ptr(), full.size() * sizeof(float), err)) {
          return false;
        }
        for (uint32_t i = 0; i < n_opts; ++i) {
          const int32_t tok = opts[i];
          dst[i] = (tok >= 0 && tok < cfg_.vocab_size) ? full[static_cast<size_t>(tok)] : -1e30f;
        }
      }
    }
    return true;
  }

  EngineOptions opts_{};
  Config cfg_{};
  SourceMode source_mode_ = SourceMode::Safetensors;
  bool loaded_ = false;

  MmapSafetensorsDir primary_sf_;
  MmapSafetensorsDir fallback_sf_;
  std::unique_ptr<muse_exl3::MixAGgufFile> gguf_file_;

  enum class EmbedKind : uint8_t { None = 0, MmapBF16 = 1, MmapF32 = 2, GgufView = 3 };
  EmbedKind embed_kind_ = EmbedKind::None;
  const uint16_t* embed_bf16_ptr_ = nullptr;
  const float* embed_f32_ptr_ = nullptr;
  MmapRegion embed_f32_mmap_;
  std::vector<float> embed_host_f32_;
  muse_exl3::MixAGgufTensor embed_gguf_tv_{};
  Dory2BiweaveMultimodal biweave_mm_{};

  catalyst_cuda::CudaRuntime rt_;
  catalyst_cuda::CudaModule mod_;
  bool no_cuda_graph_ = false;
  bool recording_graph_ = false;
  catalyst_cuda::PrebakedCudaSequence* active_seq_ = nullptr;
  std::unordered_map<uint64_t, catalyst_cuda::PrebakedCudaSequence> graph_cache_;
  catalyst_cuda::CudaDeviceBuffer d_spec_gdp_s_{};
  catalyst_cuda::CudaDeviceBuffer d_spec_gdp_conv_{};
  bool spec_active_ = false;
  int32_t spec_slot_ = -1;
  int32_t spec_base_pos_ = 0;
  int32_t spec_draft_loops_ = 1;

  // Kernel handles
  const catalyst_cuda::CudaKernelInfo* k_copy_f32_ = nullptr;
  const catalyst_cuda::CudaKernelInfo* k_zero_f32_ = nullptr;
  const catalyst_cuda::CudaKernelInfo* k_gather_rows_f32_ = nullptr;
  const catalyst_cuda::CudaKernelInfo* k_f32_to_bf16_ = nullptr;
  const catalyst_cuda::CudaKernelInfo* k_gemv_bf16_ = nullptr;
  const catalyst_cuda::CudaKernelInfo* k_gemm_bf16_mma_ = nullptr;
  const catalyst_cuda::CudaKernelInfo* k_gemv_q8_0_ = nullptr;
  const catalyst_cuda::CudaKernelInfo* k_quant_x_q8_1_ = nullptr;
  const catalyst_cuda::CudaKernelInfo* k_gemv_q8_0_dp4a_ = nullptr;
  const catalyst_cuda::CudaKernelInfo* k_gemm_q8_0_mma_ = nullptr;
  const catalyst_cuda::CudaKernelInfo* k_gemv_q8_0_soa_dp4a_ = nullptr;
  const catalyst_cuda::CudaKernelInfo* k_gemm_q8_0_soa_mma_ = nullptr;
  const catalyst_cuda::CudaKernelInfo* k_fitq2_prep_x_ = nullptr;
  const catalyst_cuda::CudaKernelInfo* k_gemv_fitq2_ = nullptr;
  const catalyst_cuda::CudaKernelInfo* k_gemm_fitq2_mma_ = nullptr;
  const catalyst_cuda::CudaKernelInfo* k_gemv_fitq2_t5p5_ = nullptr;
  const catalyst_cuda::CudaKernelInfo* k_gemm_fitq2_t5p5_mma_ = nullptr;
  const catalyst_cuda::CudaKernelInfo* k_lm_head_exact_slice_bf16_ = nullptr;
  const catalyst_cuda::CudaKernelInfo* k_lm_head_gather_bf16_packed_ = nullptr;
  const catalyst_cuda::CudaKernelInfo* k_lm_head_gather_q8_0_soa_packed_ = nullptr;
  const catalyst_cuda::CudaKernelInfo* k_rmsnorm_ = nullptr;
  const catalyst_cuda::CudaKernelInfo* k_affine_mod_ = nullptr;
  const catalyst_cuda::CudaKernelInfo* k_rmsnorm_affine_mod_ = nullptr;
  const catalyst_cuda::CudaKernelInfo* k_add_rmsnorm_ = nullptr;
  const catalyst_cuda::CudaKernelInfo* k_gated_residual_rmsnorm_affine_ = nullptr;
  const catalyst_cuda::CudaKernelInfo* k_adapter_scale_ = nullptr;
  const catalyst_cuda::CudaKernelInfo* k_adapter_scale_up_bf16_ = nullptr;
  const catalyst_cuda::CudaKernelInfo* k_gated_residual_ = nullptr;
  const catalyst_cuda::CudaKernelInfo* k_add_ = nullptr;
  const catalyst_cuda::CudaKernelInfo* k_relu2_ = nullptr;
  const catalyst_cuda::CudaKernelInfo* k_gdp_conv1d_silu_ = nullptr;
  const catalyst_cuda::CudaKernelInfo* k_gdp_qk_norm_ = nullptr;
  const catalyst_cuda::CudaKernelInfo* k_gdp_scalars_ = nullptr;
  const catalyst_cuda::CudaKernelInfo* k_gdp_scan_ = nullptr;
  const catalyst_cuda::CudaKernelInfo* k_gdp_gated_rmsnorm_ = nullptr;
  const catalyst_cuda::CudaKernelInfo* k_gdp_step_m1_fused_ = nullptr;
  [[nodiscard]] bool use_blendq_kv() const noexcept {
    return dory2_is_tq_kv(opts_.kv_quant);
  }
  [[nodiscard]] bool use_elastic_kv() const noexcept {
    return opts_.elastic_kv && kv_pool_.active();
  }
  [[nodiscard]] size_t kv_k_row_bytes() const noexcept {
    return dory2_kv_k_row_bytes(opts_.kv_quant);
  }
  [[nodiscard]] size_t kv_v_row_bytes() const noexcept {
    return dory2_kv_v_row_bytes(opts_.kv_quant);
  }
  [[nodiscard]] uint32_t kv_layer_stride_tokens() const noexcept {
    return use_elastic_kv() ? static_cast<uint32_t>(kv_pool_.total_tokens())
                            : static_cast<uint32_t>(opts_.max_ctx);
  }
  [[nodiscard]] uint32_t page_table_stride() const noexcept {
    return use_elastic_kv() ? static_cast<uint32_t>(kv_pool_.max_pages_per_slot()) : 0u;
  }
  [[nodiscard]] void* slot_k_layer_ptr(const SlotState& sl, int32_t vattn) const noexcept {
    const auto& buf = use_elastic_kv() ? k_pool_ : sl.k_cache;
    return ptr_off(buf, static_cast<size_t>(vattn) * layer_k_bytes_);
  }
  [[nodiscard]] void* slot_v_layer_ptr(const SlotState& sl, int32_t vattn) const noexcept {
    const auto& buf = use_elastic_kv() ? v_pool_ : sl.v_cache;
    return ptr_off(buf, static_cast<size_t>(vattn) * layer_v_bytes_);
  }
  [[nodiscard]] void* slot_page_table_ptr(int32_t slot) const noexcept {
    if (!use_elastic_kv()) return nullptr;
    return ptr_off(
        d_page_table_,
        static_cast<size_t>(slot) * static_cast<size_t>(kv_pool_.max_pages_per_slot()) * sizeof(int32_t));
  }
  [[nodiscard]] void* batch_page_table_ptr() const noexcept {
    return use_elastic_kv() ? d_page_table_.dev_void_ptr() : nullptr;
  }
  [[nodiscard]] bool sync_slot_page_table(int32_t slot, std::string& err) {
    if (!use_elastic_kv()) return true;
    const size_t row_bytes = static_cast<size_t>(kv_pool_.max_pages_per_slot()) * sizeof(int32_t);
    void* dst = ptr_off(d_page_table_, static_cast<size_t>(slot) * row_bytes);
    return rt_.copy_h2d_async(dst, kv_pool_.slot_row(slot), row_bytes, err);
  }
  [[nodiscard]] bool ensure_slot_pages(int32_t slot, int32_t required_seq_len, std::string& err) {
    if (!use_elastic_kv()) return true;
    bool dirty = false;
    if (!kv_pool_.ensure_pages(slot, required_seq_len, dirty, err)) {
      (void)kv_pool_.truncate_slot(slot, slots_[static_cast<size_t>(slot)].pos);
      return false;
    }
    return dirty ? sync_slot_page_table(slot, err) : true;
  }
  [[nodiscard]] bool ensure_batch_pages(
      const std::vector<std::pair<int32_t, int32_t>>& slot_reqs, std::string& err) {
    if (!use_elastic_kv()) return true;
    std::vector<int32_t> dirty_slots;
    dirty_slots.reserve(slot_reqs.size());
    for (const auto& [slot, req_len] : slot_reqs) {
      bool dirty = false;
      if (!kv_pool_.ensure_pages(slot, req_len, dirty, err)) {
        (void)kv_pool_.truncate_slot(slot, slots_[static_cast<size_t>(slot)].pos);
        for (int32_t ds : dirty_slots) {
          (void)kv_pool_.truncate_slot(ds, slots_[static_cast<size_t>(ds)].pos);
        }
        return false;
      }
      if (dirty) dirty_slots.push_back(slot);
    }
    for (int32_t ds : dirty_slots) {
      if (!sync_slot_page_table(ds, err)) return false;
    }
    return true;
  }
  [[nodiscard]] bool copy_z3_kv_slice(
      int32_t slot_idx, uint32_t start_pos, uint32_t tok_len, bool save_to_buf, std::string& err) {
    if (tok_len == 0u) return true;
    const auto& sl = slots_[static_cast<size_t>(slot_idx)];
    const uint32_t k_row_f32 = static_cast<uint32_t>(kv_k_row_bytes() / 4u);
    const uint32_t v_row_f32 = static_cast<uint32_t>(kv_v_row_bytes() / 4u);
    if (!use_elastic_kv()) {
      void* k_ptr = ptr_off(sl.k_cache, static_cast<size_t>(14) * layer_k_bytes_ +
                                            static_cast<size_t>(start_pos) * kv_k_row_bytes());
      void* v_ptr = ptr_off(sl.v_cache, static_cast<size_t>(14) * layer_v_bytes_ +
                                            static_cast<size_t>(start_pos) * kv_v_row_bytes());
      const uint32_t k_n = tok_len * k_row_f32;
      const uint32_t v_n = tok_len * v_row_f32;
      return launch_k(*k_copy_f32_, (k_n + 1023u) / 1024u, 1u, 1u, 256u, 1u, 1u, err,
                      save_to_buf ? k_ptr : d_z3_kv_k_post_.dev_void_ptr(),
                      save_to_buf ? d_z3_kv_k_post_.dev_void_ptr() : k_ptr, k_n) &&
             launch_k(*k_copy_f32_, (v_n + 1023u) / 1024u, 1u, 1u, 256u, 1u, 1u, err,
                      save_to_buf ? v_ptr : d_z3_kv_v_post_.dev_void_ptr(),
                      save_to_buf ? d_z3_kv_v_post_.dev_void_ptr() : v_ptr, v_n);
    }
    const int32_t* pt_row = kv_pool_.slot_row(slot_idx);
    const size_t k_layer_off = static_cast<size_t>(14) * layer_k_bytes_;
    const size_t v_layer_off = static_cast<size_t>(14) * layer_v_bytes_;
    for (uint32_t t = 0u; t < tok_len;) {
      const uint32_t lpos = start_pos + t;
      const uint32_t page_idx = lpos >> static_cast<uint32_t>(kDory2KvPageShift);
      const uint32_t in_page = lpos & static_cast<uint32_t>(kDory2KvPageMask);
      const uint32_t run =
          std::min<uint32_t>(tok_len - t, static_cast<uint32_t>(kDory2KvPageTokens) - in_page);
      const uint32_t phys_tok =
          (static_cast<uint32_t>(pt_row[page_idx]) << static_cast<uint32_t>(kDory2KvPageShift)) |
          in_page;
      void* k_ptr = ptr_off(k_pool_, k_layer_off + static_cast<size_t>(phys_tok) * kv_k_row_bytes());
      void* v_ptr = ptr_off(v_pool_, v_layer_off + static_cast<size_t>(phys_tok) * kv_v_row_bytes());
      void* k_buf = ptr_off(d_z3_kv_k_post_, static_cast<size_t>(t) * kv_k_row_bytes());
      void* v_buf = ptr_off(d_z3_kv_v_post_, static_cast<size_t>(t) * kv_v_row_bytes());
      const uint32_t k_n = run * k_row_f32;
      const uint32_t v_n = run * v_row_f32;
      if (!launch_k(*k_copy_f32_, (k_n + 1023u) / 1024u, 1u, 1u, 256u, 1u, 1u, err,
                    save_to_buf ? k_ptr : k_buf, save_to_buf ? k_buf : k_ptr, k_n) ||
          !launch_k(*k_copy_f32_, (v_n + 1023u) / 1024u, 1u, 1u, 256u, 1u, 1u, err,
                    save_to_buf ? v_ptr : v_buf, save_to_buf ? v_buf : v_ptr, v_n)) {
        return false;
      }
      t += run;
    }
    return true;
  }

  const catalyst_cuda::CudaKernelInfo* k_kv_append_fp16_ = nullptr;
  const catalyst_cuda::CudaKernelInfo* k_kv_append_fp16_batched_ = nullptr;
  const catalyst_cuda::CudaKernelInfo* k_kv_append_blendq_ = nullptr;
  const catalyst_cuda::CudaKernelInfo* k_kv_append_blendq_batched_ = nullptr;
  [[nodiscard]] bool launch_gqa_single_slot(
      void* qp, void* kc, void* vc, void* ao, uint32_t T, uint32_t pos, uint32_t vattn,
      void* pt, std::string& err) {
    if (use_blendq_kv()) {
      if (T >= 16u) {
        return launch_k(*k_gqa_prefill_fa2_blendq_, 8u, (T + 15u) / 16u, 1u, 96u, 1u, 1u, err,
                        qp, kc, vc, ao, T, pos, vattn, pt);
      }
      return launch_k(*k_gqa_decode_fast_blendq_, 24u, T, 1u, 256u, 1u, 1u, err,
                      qp, kc, vc, ao, T, pos, vattn, pt);
    }
    if (T >= 16u) {
      return launch_k(*k_gqa_prefill_fa2_, 8u, (T + 15u) / 16u, 1u, 96u, 1u, 1u, err,
                      qp, kc, vc, ao, T, pos);
    }
    return launch_k(*k_gqa_decode_fast_, 24u, T, 1u, 256u, 1u, 1u, err,
                    qp, kc, vc, ao, T, pos);
  }

  const catalyst_cuda::CudaKernelInfo* k_gqa_attn_ = nullptr;
  const catalyst_cuda::CudaKernelInfo* k_gqa_decode_fast_ = nullptr;
  const catalyst_cuda::CudaKernelInfo* k_gqa_prefill_fa2_ = nullptr;
  const catalyst_cuda::CudaKernelInfo* k_gqa_attn_batched_ = nullptr;
  const catalyst_cuda::CudaKernelInfo* k_gqa_attn_blendq_ = nullptr;
  const catalyst_cuda::CudaKernelInfo* k_gqa_decode_fast_blendq_ = nullptr;
  const catalyst_cuda::CudaKernelInfo* k_gqa_prefill_fa2_blendq_ = nullptr;
  const catalyst_cuda::CudaKernelInfo* k_gqa_attn_batched_blendq_ = nullptr;
  const catalyst_cuda::CudaKernelInfo* k_seam_entry_ = nullptr;
  const catalyst_cuda::CudaKernelInfo* k_state_update_exit_ = nullptr;
  const catalyst_cuda::CudaKernelInfo* k_argmax_ = nullptr;
  const catalyst_cuda::CudaKernelInfo* k_gram_diag_ = nullptr;
  const catalyst_cuda::CudaKernelInfo* k_gram_blk128_ = nullptr;
  const catalyst_cuda::CudaKernelInfo* k_gemv_fitq2_t5p5_mr8_quad_ = nullptr;
  const catalyst_cuda::CudaKernelInfo* k_gemv_q8_0_soa_mr8_ = nullptr;
  const catalyst_cuda::CudaKernelInfo* k_gemv_bf16_mr8_pair_ = nullptr;
  const catalyst_cuda::CudaKernelInfo* k_relu2_fitq2_prep_x_ = nullptr;

  struct CudaSharedProj {
    const DeviceMatrix* mat = nullptr;
    void* y_dst = nullptr;
    uint32_t out_stride = 0u;
    uint32_t col_offset = 0u;
  };

  std::vector<int32_t> local_gdp_idx_;
  std::vector<int32_t> local_attn_idx_;
  std::vector<std::vector<float>> cond_vecs_;  // 10 conditioning vectors [256]

  // Device weights
  std::vector<LayerDeviceWeights> layers_;
  DeviceMatrix lm_head_;
  DeviceMatrix state_update_proj_w_;
  catalyst_cuda::CudaDeviceBuffer state_update_proj_b_;
  catalyst_cuda::CudaDeviceBuffer state_update_base_alpha_;
  catalyst_cuda::CudaDeviceBuffer seam_entry_norm_;
  catalyst_cuda::CudaDeviceBuffer seam_entry_gamma_;
  catalyst_cuda::CudaDeviceBuffer seam_entry_beta_;
  catalyst_cuda::CudaDeviceBuffer seam_input_mix_;
  catalyst_cuda::CudaDeviceBuffer seam_exit_gate_;
  catalyst_cuda::CudaDeviceBuffer norm_f_;

  // Per-slot state & causal snapshots
  std::vector<SlotState> slots_;
  std::unordered_map<std::string, SlotSnapshot> snapshots_;
  Dory2KvPagePool kv_pool_{};
  catalyst_cuda::CudaDeviceBuffer k_pool_;
  catalyst_cuda::CudaDeviceBuffer v_pool_;
  catalyst_cuda::CudaDeviceBuffer d_page_table_;

  // Shared execution scratch buffers
  catalyst_cuda::CudaDeviceBuffer d_hidden_;
  catalyst_cuda::CudaDeviceBuffer d_h_in_;
  catalyst_cuda::CudaDeviceBuffer d_state_;
  catalyst_cuda::CudaDeviceBuffer d_loop_input_;
  catalyst_cuda::CudaDeviceBuffer d_normed_;
  catalyst_cuda::CudaDeviceBuffer d_x_hat_;
  catalyst_cuda::CudaDeviceBuffer d_adapter_;
  catalyst_cuda::CudaDeviceBuffer d_helix_mid_;
  catalyst_cuda::CudaDeviceBuffer d_mixer_out_;
  catalyst_cuda::CudaDeviceBuffer d_mlp_buf_;
  catalyst_cuda::CudaDeviceBuffer d_conv_raw_;
  catalyst_cuda::CudaDeviceBuffer d_conv_out_;
  catalyst_cuda::CudaDeviceBuffer d_q_norm_;
  catalyst_cuda::CudaDeviceBuffer d_k_norm_;
  catalyst_cuda::CudaDeviceBuffer d_a_raw_;
  catalyst_cuda::CudaDeviceBuffer d_b_raw_;
  catalyst_cuda::CudaDeviceBuffer d_decay_;
  catalyst_cuda::CudaDeviceBuffer d_beta_;
  catalyst_cuda::CudaDeviceBuffer d_z_buf_;
  catalyst_cuda::CudaDeviceBuffer d_readout_;
  catalyst_cuda::CudaDeviceBuffer d_q_attn_;
  catalyst_cuda::CudaDeviceBuffer d_k_attn_;
  catalyst_cuda::CudaDeviceBuffer d_v_attn_;
  catalyst_cuda::CudaDeviceBuffer d_attn_out_;
  catalyst_cuda::CudaDeviceBuffer d_bf16_x_;
  catalyst_cuda::CudaDeviceBuffer d_bf16_x_lo_;
  catalyst_cuda::CudaDeviceBuffer d_q8_x_i32_;
  catalyst_cuda::CudaDeviceBuffer d_q8_x_d_;
  catalyst_cuda::CudaDeviceBuffer d_fitq2_xq8_;
  catalyst_cuda::CudaDeviceBuffer d_fitq2_xds_;
  catalyst_cuda::CudaDeviceBuffer d_logits_;
  catalyst_cuda::CudaDeviceBuffer d_argmax_;
  catalyst_cuda::CudaDeviceBuffer d_gram_diag_;
  catalyst_cuda::CudaDeviceBuffer d_gram_blk128_;
  catalyst_cuda::CudaDeviceBuffer d_s3_last_;
  catalyst_cuda::CudaDeviceBuffer d_s4_last_;
  catalyst_cuda::CudaDeviceBuffer d_z3_hidden_;
  catalyst_cuda::CudaDeviceBuffer d_z3_gdp_s_;
  catalyst_cuda::CudaDeviceBuffer d_z3_gdp_conv_;
  catalyst_cuda::CudaDeviceBuffer d_z3_gdp_s_post_;
  catalyst_cuda::CudaDeviceBuffer d_z3_gdp_conv_post_;
  catalyst_cuda::CudaDeviceBuffer d_z3_kv_k_post_;
  catalyst_cuda::CudaDeviceBuffer d_z3_kv_v_post_;
  catalyst_cuda::CudaDeviceBuffer d_opt_ids_;
  catalyst_cuda::CudaDeviceBuffer d_opt_row_ids_;
  catalyst_cuda::CudaDeviceBuffer d_z4_opt_logits_;
  catalyst_cuda::CudaDeviceBuffer d_z3_opt_logits_;
  catalyst_cuda::CudaDeviceBuffer d_z3_full_logits_;
  catalyst_cuda::CudaDeviceBuffer d_slot_gdp_s_ptrs_;
  catalyst_cuda::CudaDeviceBuffer d_slot_gdp_conv_ptrs_;
  catalyst_cuda::CudaDeviceBuffer d_slot_kv_k_ptrs_;
  catalyst_cuda::CudaDeviceBuffer d_slot_kv_v_ptrs_;
  catalyst_cuda::CudaDeviceBuffer d_batch_slots_;
  catalyst_cuda::CudaDeviceBuffer d_batch_pos_;
  catalyst_cuda::CudaDeviceBuffer d_batch_row_idx_;
  catalyst_cuda::CudaDeviceBuffer d_batch_s3_;
  catalyst_cuda::CudaDeviceBuffer d_batch_s4_;
  catalyst_cuda::CudaDeviceBuffer d_batch_h_final_;
  catalyst_cuda::CudaDeviceBuffer d_batch_logits_;

  size_t vram_allocated_bytes_ = 0;
  size_t weights_vram_bytes_ = 0;
  size_t kv_vram_bytes_ = 0;
  size_t gdp_vram_bytes_ = 0;
  size_t scratch_vram_bytes_ = 0;
  size_t layer_k_bytes_ = 0;
  size_t layer_v_bytes_ = 0;
  size_t free_vram_at_init_ = 0;
  size_t free_vram_after_load_ = 0;
};

}  // namespace kps::keel::dory2
