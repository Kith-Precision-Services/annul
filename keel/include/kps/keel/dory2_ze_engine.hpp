// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// KPS Keel — Clean-Room Catalyst-ZE (Intel Xe2 Battlemage bmg-g31, Level Zero)
// Dory 2.0 (Dory2ForCausalLM) Inference Engine.
//
// Supports:
//   * Stock BF16 safetensors (model-00001/00002-of-00002.safetensors)
//   * Raw F32 per-tensor weights directory (--weights-f32-dir + --stock-fallback)
//   * Native "FTQ2" (T1p5/T2/T2p5/T3/T3p5/T5p5 + SUH Hadamard-128) + Q8_0 SOA +
//     Q6_K + BF16 GGUF + DNA Helix-r32 (<name>.helix_v / <name>.helix_u)
//   * Elastic Latent Recurrence K in {1, 2, 3, 4} with host-precomputed loop conditioning
//   * Strict PCI-BDF card selection (--ze-pci-bdf) & strict --max-vram-mib cap
//     (default <= 5120 MiB to co-reside cleanly beside Muse on a 32 GiB Arc Pro B70)
//   * Private device VRAM for weights, KV, GDP & scratch; pinned host USM for DMA staging
//   * Host-mmap embed_tokens + multi-slot FP16 KV cache (15 virtual layers) & FP32 GDP state (56 virtual layers)
//   * All 3 Serving-Engine API Primitives:
//       1. dory_telemetry (z4_options, loop_delta_norm, cos_s3_s4, zero-mutation z3_full_options)
//       2. Two-point causal state snapshot / rewind (GDP-only 49.2 MiB, zero KV copy)
//       3. Post-</think> verdict_option_logits support
//   * Exact host FP32 parity verification (K=1 & K=4), KLD/PPL witness evaluation, and
//     per-matrix block-128 + diagonal Hessian collection across K=1..4 loops.
//
// Zero OpenCL/SYCL/oneAPI runtime dependencies (dlopen libze_loader.so.1 only). Header-only C++20.

#pragma once

#include "kps/keel/catalyst_ze_runtime.hpp"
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
#include <atomic>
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
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

namespace kps::keel::dory2 {

// ---------------------------------------------------------------------------
// 1. Device Weight Structures (Level Zero Buffers; shared host types in dory2_stock_sequence.hpp)
// ---------------------------------------------------------------------------

struct ZeDeviceMatrix {
  MatrixKind kind = MatrixKind::BF16;
  uint32_t rows = 0;
  uint32_t cols = 0;
  catalyst_ze::ZeDeviceBuffer data{};    // BF16 weights, Q8_0 SOA W_qs, or FTQ2 tiles
  catalyst_ze::ZeDeviceBuffer scales{};  // Q8_0 SOA W_d (FP16) or FTQ2 s_eff (FP32)
  catalyst_ze::ZeDeviceBuffer suh{};     // FTQ2 suh_bits[cols/8] (optional)
  uint8_t fitq2_code_id = 0;
  float fitq2_centre = 0.0f;
  bool fitq2_has_suh = false;
  uint64_t fitq2_suh_hash = 0;
  std::vector<uint8_t> fitq2_suh_host;
  uint32_t helix_rank = 0;                // Optional DNA Helix rank-r BF16 residual strand (0 = off)
  catalyst_ze::ZeDeviceBuffer helix_v{};  // [rank, cols] BF16 ("<name>.helix_v")
  catalyst_ze::ZeDeviceBuffer helix_u{};  // [rows, rank] BF16 ("<name>.helix_u")

  [[nodiscard]] bool valid() const noexcept { return data.valid() && rows > 0 && cols > 0; }
};

// ---------------------------------------------------------------------------
// 2. Clean-Room Catalyst-ZE Dory 2.0 Engine (Intel Xe2 bmg-g31)
// ---------------------------------------------------------------------------

class Dory2ZeEngine {
 public:
  static constexpr bool kSupportsCausalRewind = true;
  static constexpr bool kSupportsLoopTelemetry = true;

  Dory2ZeEngine() = default;
  ~Dory2ZeEngine() { shutdown(); }
  Dory2ZeEngine(const Dory2ZeEngine&) = delete;
  Dory2ZeEngine& operator=(const Dory2ZeEngine&) = delete;

  // Primary lifecycle entrypoints (1-for-1 with Dory2AqlEngine + Dory2ZeConfig aliases).
  [[nodiscard]] bool init(const Dory2ZeConfig& cfg, std::string& err) {
    return load(cfg, err);
  }

  [[nodiscard]] bool load_safetensors_dir(const std::string& dir, std::string& err) {
    EngineOptions opts = opts_;
    opts.model_dir = dir;
    opts.gguf_path.clear();
    opts.weights_f32_dir.clear();
    return load(opts, err);
  }

  [[nodiscard]] bool load_gguf(const std::string& path, std::string& err) {
    EngineOptions opts = opts_;
    opts.gguf_path = path;
    opts.model_dir.clear();
    opts.weights_f32_dir.clear();
    return load(opts, err);
  }

  [[nodiscard]] bool load_f32_dir(
      const std::string& dir, const std::string& stock_fallback, std::string& err) {
    EngineOptions opts = opts_;
    opts.weights_f32_dir = dir;
    opts.stock_fallback = stock_fallback;
    opts.model_dir.clear();
    opts.gguf_path.clear();
    return load(opts, err);
  }

  [[nodiscard]] bool load(const EngineOptions& opts, std::string& err) {
    shutdown();
    opts_ = opts;
    if (opts_.default_loops < 1 || opts_.default_loops > 4) {
      err = "dory2-ze: --loops must be in 1..4";
      return false;
    }
    if (opts_.num_slots < 1 || opts_.max_ctx < 16 || opts_.max_chunk < 1) {
      err = "dory2-ze: invalid slots / ctx / chunk parameters";
      return false;
    }
    if (opts_.elastic_kv && !dory2_is_tq_kv(opts_.kv_quant)) {
      err = "dory2-ze: elastic_kv requires BlendQ or TQ8 KV (--kv-quant blendq|tq8)";
      return false;
    }
    const std::string zebin = !opts_.zebin_path.empty()
                                  ? opts_.zebin_path
                                  : (!opts_.hsaco_path.empty() ? opts_.hsaco_path : opts_.cubin_path);
    if (zebin.empty()) {
      err = "dory2-ze: --zebin <dory2_bmg_g31.zebin> is required";
      return false;
    }

    // 1. Open requested weight source(s).
    cfg_ = Config{};
    cfg_.layer_types = default_dory2_layer_types();

    if (!opts_.gguf_path.empty()) {
      gguf_file_ = std::make_unique<muse_exl3::MixAGgufFile>();
      if (!gguf_file_->open(opts_.gguf_path, err)) {
        err = "dory2-ze: failed to open GGUF: " + err;
        gguf_file_.reset();
        return false;
      }
      source_mode_ = SourceMode::Gguf;
    } else if (!opts_.weights_f32_dir.empty()) {
      if (!std::filesystem::is_directory(opts_.weights_f32_dir)) {
        err = "dory2-ze: weights-f32-dir not found: " + opts_.weights_f32_dir;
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
      err = "dory2-ze: must specify --model, --gguf, or --weights-f32-dir";
      return false;
    }

    // 2. Initialize Catalyst-ZE runtime with strict --ze-pci-bdf selection.
    catalyst_ze::ZeRuntimeOptions zopts{};
    zopts.pci_bdf = opts_.pci_bdf;
    zopts.device_index = static_cast<uint32_t>(std::max(0, opts_.device_ordinal));
    zopts.require_intel_gpu = true;
    rt_ = std::make_unique<catalyst_ze::ZeRuntime>();
    if (!rt_->init(zopts, err)) {
      shutdown();
      return false;
    }
    if (!opts_.pci_bdf.empty() &&
        !catalyst_ze::detail::pci_bdf_matches(rt_->device_info().pci_bdf, opts_.pci_bdf)) {
      err = "dory2-ze: PCI-BDF mismatch (wanted '" + opts_.pci_bdf + "', got '" +
            rt_->device_info().pci_bdf + "')";
      shutdown();
      return false;
    }
    if (!rt_->load_module_file(zebin, mod_, err)) {
      shutdown();
      return false;
    }
    if (!resolve_kernels(err)) {
      shutdown();
      return false;
    }
    if (!rt_->create_command_list(burst_cl_, err, catalyst_ze::ZE_COMMAND_LIST_FLAG_IN_ORDER)) {
      shutdown();
      return false;
    }
    burst_open_ = false;

    // 3. Build layer & virtual-state index maps.
    build_layer_maps();

    // 4. Keep embed_tokens on host (zero GPU VRAM).
    if (!bind_host_embeddings(err)) {
      shutdown();
      return false;
    }

    // 5. Precompute loop-conditioning vectors and global seam modulations on host (K=1..4).
    if (!precompute_conditioning_and_seam(err)) {
      shutdown();
      return false;
    }

    // 6. Upload model weights (BF16 / Q8_0 SOA / FTQ2 + Helix-r32) into private device VRAM.
    if (!upload_model_weights(err)) {
      shutdown();
      return false;
    }

    // 7. Allocate per-slot KV caches, GDP states, execution scratch, and pinned host staging.
    if (!allocate_runtime_state(err)) {
      shutdown();
      return false;
    }

    loaded_ = true;
    return true;
  }

  void shutdown() noexcept {
    loaded_ = false;
    burst_open_ = false;
    if (rt_ && rt_->initialized()) {
      std::string dummy_err;
      (void)rt_->wait_pending_fence(dummy_err);
      for (auto& kv : snapshots_) free_snapshot(kv.second);
      snapshots_.clear();

      free_matrix(lm_head_);
      free_matrix(state_update_proj_w_);
      free_dev_buf(state_update_proj_b_);
      free_dev_buf(state_update_base_alpha_);
      free_dev_buf(seam_entry_norm_);
      free_dev_buf(norm_f_);
      free_dev_buf(seam_entry_gamma_);
      free_dev_buf(seam_entry_beta_);
      free_dev_buf(seam_input_mix_);
      free_dev_buf(seam_exit_gate_);

      for (auto& lw : layers_) {
        free_dev_buf(lw.norm_w);
        free_matrix(lw.q_proj);
        free_matrix(lw.k_proj);
        free_matrix(lw.v_proj);
        free_matrix(lw.o_proj);
        free_matrix(lw.z_proj);
        free_matrix(lw.a_proj);
        free_matrix(lw.b_proj);
        free_matrix(lw.up_proj);
        free_matrix(lw.down_proj);
        free_dev_buf(lw.conv_w);
        free_dev_buf(lw.a_log);
        free_dev_buf(lw.dt_bias);
        free_dev_buf(lw.gdp_norm_w);
        free_matrix(lw.cond_down_proj);
        free_matrix(lw.cond_up_proj);
        free_dev_buf(lw.cond_gamma);
        free_dev_buf(lw.cond_beta);
        free_dev_buf(lw.cond_gate);
        free_dev_buf(lw.cond_adapter_gate);
      }
      layers_.clear();

      for (auto& sl : slots_) {
        free_dev_buf(sl.k_cache);
        free_dev_buf(sl.v_cache);
        free_dev_buf(sl.gdp_s);
        free_dev_buf(sl.gdp_conv);
      }
      slots_.clear();
      free_dev_buf(k_pool_);
      free_dev_buf(v_pool_);
      free_dev_buf(d_page_table_);
      kv_pool_.reset();

      free_dev_buf(d_hidden_);
      free_dev_buf(d_h_in_);
      free_dev_buf(d_state_);
      free_dev_buf(d_loop_input_);
      free_dev_buf(d_normed_);
      free_dev_buf(d_x_hat_);
      free_dev_buf(d_adapter_);
      free_dev_buf(d_helix_mid_);
      free_dev_buf(d_mixer_out_);
      free_dev_buf(d_mlp_buf_);
      free_dev_buf(d_conv_raw_);
      free_dev_buf(d_conv_out_);
      free_dev_buf(d_q_norm_);
      free_dev_buf(d_k_norm_);
      free_dev_buf(d_a_raw_);
      free_dev_buf(d_b_raw_);
      free_dev_buf(d_decay_);
      free_dev_buf(d_beta_);
      free_dev_buf(d_z_buf_);
      free_dev_buf(d_readout_);
      free_dev_buf(d_q_attn_);
      free_dev_buf(d_k_attn_);
      free_dev_buf(d_v_attn_);
      free_dev_buf(d_attn_out_);
      free_dev_buf(d_bf16_x_);
      free_dev_buf(d_bf16_x_lo_);
      free_dev_buf(d_q8_x_qs_);
      free_dev_buf(d_q8_x_d_);
      free_dev_buf(d_fitq2_xq8_);
      free_dev_buf(d_fitq2_xds_);
      free_dev_buf(d_t5p5_w_i8_);
      free_dev_buf(d_logits_dev_);
      free_dev_buf(d_argmax_dev_);
      free_dev_buf(d_gram_diag_dev_);
      free_dev_buf(d_gram_blk128_dev_);
      free_dev_buf(d_s3_dev_);
      free_dev_buf(d_z3_hidden_);
      free_dev_buf(d_z3_gdp_s_);
      free_dev_buf(d_z3_gdp_conv_);
      free_dev_buf(d_z3_gdp_s_post_);
      free_dev_buf(d_z3_gdp_conv_post_);
      free_dev_buf(d_z3_kv_k_post_);
      free_dev_buf(d_z3_kv_v_post_);
      free_dev_buf(d_opt_ids_dev_);
      free_dev_buf(d_opt_row_ids_dev_);
      free_dev_buf(d_z4_opt_logits_dev_);
      free_dev_buf(d_z3_opt_logits_dev_);
      free_dev_buf(d_z3_full_logits_dev_);
      free_dev_buf(d_slot_gdp_s_ptrs_dev_);
      free_dev_buf(d_slot_gdp_conv_ptrs_dev_);
      free_dev_buf(d_slot_kv_k_ptrs_dev_);
      free_dev_buf(d_slot_kv_v_ptrs_dev_);
      free_dev_buf(d_batch_slots_dev_);
      free_dev_buf(d_batch_pos_dev_);
      free_dev_buf(d_batch_row_idx_dev_);
      free_dev_buf(d_batch_s3_dev_);
      free_dev_buf(d_batch_s4_dev_);
      free_dev_buf(d_batch_h_final_dev_);
      free_dev_buf(d_batch_logits_dev_);

      rt_->free_buffer(d_emb_stage_);
      rt_->free_buffer(d_logits_stage_);
      rt_->free_buffer(d_argmax_stage_);
      rt_->free_buffer(d_gram_diag_stage_);
      rt_->free_buffer(d_gram_blk128_stage_);
      rt_->free_buffer(d_s3_last_stage_);
      rt_->free_buffer(d_s4_last_stage_);
      rt_->free_buffer(d_h_final_stage_);
      rt_->free_buffer(d_opt_ids_stage_);
      rt_->free_buffer(d_opt_row_ids_stage_);
      rt_->free_buffer(d_z4_opt_logits_stage_);
      rt_->free_buffer(d_z3_opt_logits_stage_);
      rt_->free_buffer(d_z3_full_logits_stage_);
      rt_->free_buffer(d_batch_slots_stage_);
      rt_->free_buffer(d_batch_pos_stage_);
      rt_->free_buffer(d_batch_row_idx_stage_);
      rt_->free_buffer(d_batch_s3_stage_);
      rt_->free_buffer(d_batch_s4_stage_);
      rt_->free_buffer(d_batch_h_final_stage_);
      rt_->free_buffer(d_batch_logits_stage_);
      rt_->free_buffer(d_snap_gdp_s_stage_);
      rt_->free_buffer(d_snap_gdp_conv_stage_);

      rt_->destroy_command_list(burst_cl_);
      rt_->destroy_module(mod_);
      rt_->shutdown();
    }
    rt_.reset();
    vram_allocated_bytes_ = 0;
    weights_vram_bytes_ = 0;
    kv_vram_bytes_ = 0;
    gdp_vram_bytes_ = 0;
    scratch_vram_bytes_ = 0;
    layer_k_bytes_ = 0;
    layer_v_bytes_ = 0;
    kv_pool_.reset();
    embed_f32_mmap_.close();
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
  [[nodiscard]] size_t driver_vram_delta_bytes() const noexcept { return vram_allocated_bytes_; }
  [[nodiscard]] size_t vram_used_bytes() const noexcept { return vram_allocated_bytes_; }
  [[nodiscard]] size_t vram_budget_bytes() const noexcept {
    return opts_.max_vram_mib * 1024ull * 1024ull;
  }
  [[nodiscard]] size_t max_vram_mib() const noexcept { return opts_.max_vram_mib; }
  [[nodiscard]] size_t weights_vram_bytes() const noexcept { return weights_vram_bytes_; }
  [[nodiscard]] size_t kv_vram_bytes() const noexcept { return kv_vram_bytes_; }
  [[nodiscard]] Dory2KvPoolStats kv_pool_stats() const noexcept { return kv_pool_.stats(); }
  [[nodiscard]] size_t gdp_vram_bytes() const noexcept { return gdp_vram_bytes_; }
  [[nodiscard]] size_t scratch_vram_bytes() const noexcept { return scratch_vram_bytes_; }

  [[nodiscard]] std::string pci_bdf() const {
    return (rt_ && rt_->initialized()) ? rt_->device_info().pci_bdf : std::string{};
  }

  [[nodiscard]] std::string device_name() const {
    if (!rt_ || !rt_->initialized()) return "uninitialized";
    const auto& d = rt_->device_info();
    return d.name + " (Catalyst-ZE bdf=" + d.pci_bdf + ", " +
           std::to_string(d.total_xve()) + " XVE)";
  }

  [[nodiscard]] int32_t slot_pos(int32_t slot) const noexcept {
    return (slot >= 0 && slot < static_cast<int32_t>(slots_.size())) ? slots_[slot].pos : 0;
  }

  [[nodiscard]] bool compute_embed_tokens_rms(
      size_t sample_rows, float& out_rms, std::string& err) const {
    if (!loaded_) {
      err = "dory2-ze: engine not loaded";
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
    if (!loaded_ || slot < 0 || slot >= static_cast<int32_t>(slots_.size())) {
      err = "dory2-ze: invalid slot index";
      return false;
    }
    auto& sl = slots_[slot];
    sl.pos = 0;
    if (!erase_slot_snapshots(slot, err)) return false;
    const uint32_t n_s = static_cast<uint32_t>(kNumVirtualGdp * kGdpSFloats);
    const uint32_t n_c = static_cast<uint32_t>(kNumVirtualGdp * kGdpConvFloats);
    if (!enqueue_kernel(k_zero_f32_, (n_s + 1023u) / 1024u, 1u, 1u, 256u, 1u, 1u, err,
                        ZePtr{sl.gdp_s.va()}, n_s) ||
        !enqueue_kernel(k_zero_f32_, (n_c + 1023u) / 1024u, 1u, 1u, 256u, 1u, 1u, err,
                        ZePtr{sl.gdp_conv.va()}, n_c)) {
      return false;
    }
    if (!flush_burst(true, err)) return false;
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
      err = "dory2-ze: invalid slot index";
      return false;
    }
    if (snapshot_id.empty()) {
      err = "dory2-ze: snapshot_id must be non-empty";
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
      if (!enqueue_memcpy(snap.gdp_s_dev.ptr, sl.gdp_s.ptr, bytes_s, err) ||
          !enqueue_memcpy(snap.gdp_conv_dev.ptr, sl.gdp_conv.ptr, bytes_c, err)) {
        return false;
      }
      out_pos = snap.pos;
      return true;
    }

    // Fast path 2: allocate GPU-resident VRAM buffers if within strict VRAM budget.
    const size_t aligned_s = std::max<size_t>((bytes_s + 4095u) & ~size_t{4095u}, 4096u);
    const size_t aligned_c = std::max<size_t>((bytes_c + 4095u) & ~size_t{4095u}, 4096u);
    const size_t cap_bytes = vram_budget_bytes();
    if (cap_bytes == 0u || vram_allocated_bytes_ + aligned_s + aligned_c <= cap_bytes) {
      catalyst_ze::ZeDeviceBuffer s_dev{}, c_dev{};
      std::string alloc_err;
      if (alloc_dev_buf(bytes_s, s_dev, alloc_err, &scratch_vram_bytes_) &&
          alloc_dev_buf(bytes_c, c_dev, alloc_err, &scratch_vram_bytes_)) {
        if (const auto it = snapshots_.find(snapshot_id); it != snapshots_.end()) {
          free_snapshot(it->second);
        }
        SlotSnapshot snap{};
        snap.slot = slot;
        snap.pos = sl.pos;
        snap.on_device = true;
        snap.gdp_s_dev = s_dev;
        snap.gdp_conv_dev = c_dev;
        if (!enqueue_memcpy(snap.gdp_s_dev.ptr, sl.gdp_s.ptr, bytes_s, err) ||
            !enqueue_memcpy(snap.gdp_conv_dev.ptr, sl.gdp_conv.ptr, bytes_c, err)) {
          free_snapshot(snap);
          return false;
        }
        out_pos = snap.pos;
        snapshots_[snapshot_id] = std::move(snap);
        return true;
      }
      if (s_dev.valid()) {
        const size_t sz = s_dev.size;
        vram_allocated_bytes_ = (vram_allocated_bytes_ >= sz) ? (vram_allocated_bytes_ - sz) : 0u;
        scratch_vram_bytes_ = (scratch_vram_bytes_ >= sz) ? (scratch_vram_bytes_ - sz) : 0u;
        free_dev_buf(s_dev);
      }
      if (c_dev.valid()) {
        const size_t sz = c_dev.size;
        vram_allocated_bytes_ = (vram_allocated_bytes_ >= sz) ? (vram_allocated_bytes_ - sz) : 0u;
        scratch_vram_bytes_ = (scratch_vram_bytes_ >= sz) ? (scratch_vram_bytes_ - sz) : 0u;
        free_dev_buf(c_dev);
      }
    }

    // Host fallback when VRAM budget would be exceeded.
    if (!ensure_snapshot_stage(err)) return false;
    if (!enqueue_memcpy(d_snap_gdp_s_stage_.ptr, sl.gdp_s.ptr, bytes_s, err) ||
        !enqueue_memcpy(d_snap_gdp_conv_stage_.ptr, sl.gdp_conv.ptr, bytes_c, err)) {
      return false;
    }
    if (!flush_burst(true, err)) return false;

    if (const auto it = snapshots_.find(snapshot_id); it != snapshots_.end()) {
      free_snapshot(it->second);
    }
    SlotSnapshot snap{};
    snap.slot = slot;
    snap.pos = sl.pos;
    snap.gdp_s.resize(n_s);
    snap.gdp_conv.resize(n_c);
    std::memcpy(snap.gdp_s.data(), d_snap_gdp_s_stage_.ptr, bytes_s);
    std::memcpy(snap.gdp_conv.data(), d_snap_gdp_conv_stage_.ptr, bytes_c);
    out_pos = snap.pos;
    snapshots_[snapshot_id] = std::move(snap);
    return true;
  }

  bool erase_snapshot(std::string_view snapshot_id) noexcept {
    const auto it = snapshots_.find(std::string(snapshot_id));
    if (it == snapshots_.end()) return false;
    if (it->second.on_device && rt_) {
      std::string dummy;
      (void)flush_burst(true, dummy);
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
      err = "dory2-ze: invalid slot index";
      return false;
    }
    const auto it = snapshots_.find(snapshot_id);
    if (it == snapshots_.end()) {
      err = "dory2-ze: unknown snapshot_id: " + snapshot_id;
      return false;
    }
    const auto& snap = it->second;
    auto& sl = slots_[slot];
    if (snap.slot != slot) {
      err = "dory2-ze: snapshot '" + snapshot_id + "' belongs to slot " +
            std::to_string(snap.slot) + ", cannot rewind slot " + std::to_string(slot);
      return false;
    }
    if (sl.pos < snap.pos) {
      err = "dory2-ze: slot " + std::to_string(slot) + " pos (" + std::to_string(sl.pos) +
            ") is behind snapshot '" + snapshot_id + "' pos (" + std::to_string(snap.pos) +
            "); KV prefix no longer matches";
      return false;
    }

    if (snap.on_device) {
      const size_t bytes_s = static_cast<size_t>(kNumVirtualGdp) * kGdpSFloats * sizeof(float);
      const size_t bytes_c = static_cast<size_t>(kNumVirtualGdp) * kGdpConvFloats * sizeof(float);
      if (!enqueue_memcpy(sl.gdp_s.ptr, snap.gdp_s_dev.ptr, bytes_s, err) ||
          !enqueue_memcpy(sl.gdp_conv.ptr, snap.gdp_conv_dev.ptr, bytes_c, err)) {
        return false;
      }
      sl.pos = snap.pos;
      if (use_elastic_kv() && kv_pool_.truncate_slot(slot, snap.pos)) {
        if (!sync_slot_page_table(slot, err)) return false;
      }
      out_pos = snap.pos;
      return true;
    }

    if (!ensure_snapshot_stage(err)) return false;
    if (!flush_burst(true, err)) return false;

    const size_t n_s = snap.gdp_s.size();
    const size_t n_c = snap.gdp_conv.size();
    std::memcpy(d_snap_gdp_s_stage_.ptr, snap.gdp_s.data(), n_s * sizeof(float));
    std::memcpy(d_snap_gdp_conv_stage_.ptr, snap.gdp_conv.data(), n_c * sizeof(float));

    if (!enqueue_memcpy(sl.gdp_s.ptr, d_snap_gdp_s_stage_.ptr, n_s * sizeof(float), err) ||
        !enqueue_memcpy(sl.gdp_conv.ptr, d_snap_gdp_conv_stage_.ptr, n_c * sizeof(float), err)) {
      return false;
    }
    if (!flush_burst(true, err)) return false;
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
      err = "dory2-ze: invalid src/dst slot index for clone_slot_prefix";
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
    if (!enqueue_memcpy(dst.gdp_s.ptr, src.gdp_s.ptr, bytes_s, err) ||
        !enqueue_memcpy(dst.gdp_conv.ptr, src.gdp_conv.ptr, bytes_c, err)) {
      return false;
    }
    if (src.pos > 0) {
      if (use_elastic_kv()) {
        const int32_t n_pages = (src.pos + kDory2KvPageTokens - 1) / kDory2KvPageTokens;
        const int32_t* src_row = kv_pool_.slot_row(src_slot);
        const int32_t* dst_row = kv_pool_.slot_row(dst_slot);
        const size_t page_k_bytes = static_cast<size_t>(kDory2KvPageTokens) * kv_k_row_bytes();
        const size_t page_v_bytes = static_cast<size_t>(kDory2KvPageTokens) * kv_v_row_bytes();
        auto* pool_k = static_cast<uint8_t*>(k_pool_.ptr);
        auto* pool_v = static_cast<uint8_t*>(v_pool_.ptr);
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
            if (!enqueue_memcpy(pool_k + dst_k_off, pool_k + src_k_off, copy_k_bytes, err) ||
                !enqueue_memcpy(pool_v + dst_v_off, pool_v + src_v_off, copy_v_bytes, err)) {
              return false;
            }
          }
        }
      } else {
        const size_t live_k_bytes = static_cast<size_t>(src.pos) * kv_k_row_bytes();
        const size_t live_v_bytes = static_cast<size_t>(src.pos) * kv_v_row_bytes();
        auto* dst_k = static_cast<uint8_t*>(dst.k_cache.ptr);
        const auto* src_k = static_cast<const uint8_t*>(src.k_cache.ptr);
        auto* dst_v = static_cast<uint8_t*>(dst.v_cache.ptr);
        const auto* src_v = static_cast<const uint8_t*>(src.v_cache.ptr);
        for (int32_t vattn = 0; vattn < kNumVirtualAttn; ++vattn) {
          const size_t off_k = static_cast<size_t>(vattn) * layer_k_bytes_;
          const size_t off_v = static_cast<size_t>(vattn) * layer_v_bytes_;
          if (!enqueue_memcpy(dst_k + off_k, src_k + off_k, live_k_bytes, err) ||
              !enqueue_memcpy(dst_v + off_v, src_v + off_v, live_v_bytes, err)) {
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
      err = "dory2-ze: engine not loaded";
      return false;
    }
    if (slot < 0 || slot >= static_cast<int32_t>(slots_.size())) {
      err = "dory2-ze: invalid slot index";
      return false;
    }
    if (loops < 1 || loops > 4) {
      err = "dory2-ze: loops must be 1..4";
      return false;
    }
    if (option_token_ids.size() > kMaxOptionIds) {
      err = "dory2-ze: option_token_ids exceeds max " + std::to_string(kMaxOptionIds);
      return false;
    }
    if (!validate_dory2_media_spans(tokens.size(), media_spans, err)) return false;
    if (tokens.empty()) return true;

    auto& sl = slots_[slot];
    if (sl.pos + static_cast<int32_t>(tokens.size()) > opts_.max_ctx) {
      err = "dory2-ze: sequence exceeds max_ctx (" + std::to_string(opts_.max_ctx) + ")";
      return false;
    }
    if (!ensure_slot_pages(slot, sl.pos + static_cast<int32_t>(tokens.size()), err)) {
      return false;
    }

    const uint32_t n_opts = static_cast<uint32_t>(option_token_ids.size());
    if (n_opts > 0u) {
      std::memcpy(d_opt_ids_stage_.ptr, option_token_ids.data(), n_opts * sizeof(int32_t));
      if (!enqueue_memcpy(d_opt_ids_dev_.ptr, d_opt_ids_stage_.ptr, n_opts * sizeof(int32_t), err)) {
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
    const int32_t total = static_cast<int32_t>(tokens.size());
    const size_t vocab = static_cast<size_t>(cfg_.vocab_size);
    size_t span_idx = 0u;
    Dory2BiweaveMultimodal::ScopedScatterClear mm_clear_guard{&biweave_mm_};

    for (int32_t off = 0; off < total; off += opts_.max_chunk) {
      const int32_t chunk = std::min(opts_.max_chunk, total - off);
      const bool is_last_chunk = (off + chunk == total);

      // 1. Gather hard-token embeddings OR scatter soft-token embeddings into pinned USM staging.
      auto* emb_dst = reinterpret_cast<float*>(d_emb_stage_.ptr);
      for (int32_t t = 0; t < chunk; ++t) {
        const size_t seq_pos = static_cast<size_t>(off + t);
        while (span_idx < media_spans.size() &&
               seq_pos >= static_cast<size_t>(media_spans[span_idx].soft_start) +
                              media_spans[span_idx].soft_len) {
          ++span_idx;
        }
        float* row_dst = emb_dst + static_cast<size_t>(t) * 3072u;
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
            err = "dory2-ze: token id out of range: " + std::to_string(tok);
            return false;
          }
          gather_embedding_row(tok, row_dst);
        }
      }
      if (biweave_mm_.has_pending_scatter()) {
        if (!biweave_mm_.apply_chunk_scatter(emb_dst, off, chunk, total, cfg_.hidden_size, err)) {
          return false;
        }
      }

      const size_t emb_bytes = static_cast<size_t>(chunk) * 3072u * sizeof(float);
      if (!enqueue_memcpy(d_hidden_.ptr, d_emb_stage_.ptr, emb_bytes, err)) {
        return false;
      }
      if (chunk == 1) {
        reinterpret_cast<int32_t*>(d_batch_slots_stage_.ptr)[0] = slot;
        reinterpret_cast<uint32_t*>(d_batch_pos_stage_.ptr)[0] = static_cast<uint32_t>(sl.pos);
        if (!enqueue_memcpy(d_batch_slots_dev_.ptr, d_batch_slots_stage_.ptr, sizeof(int32_t), err) ||
            !enqueue_memcpy(d_batch_pos_dev_.ptr, d_batch_pos_stage_.ptr, sizeof(uint32_t), err)) {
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
      if (!run_chunk_gpu(sl, slot, chunk, sl.pos, loops, capture_s3_s4, do_z3_probe, n_opts,
                         hessians, linear_depth_weighting, err, l37_local_start,
                         l37_local_count)) {
        return false;
      }
      sl.pos += chunk;

      if (is_last_chunk && want_last_hidden) {
        const uint64_t h_va = d_hidden_.va() + static_cast<size_t>(chunk - 1) * 3072u * sizeof(float);
        if (!enqueue_memcpy(d_h_final_stage_.ptr,
                            reinterpret_cast<const void*>(static_cast<uintptr_t>(h_va)),
                            3072u * sizeof(float), err)) {
          return false;
        }
      }

      // 3. LM Head projections.
      if (out_all_logits != nullptr) {
        if (hessians == nullptr && chunk > 1) {
          if (!ensure_batch_logits_buf(err)) return false;
          for (int32_t off_t = 0; off_t < chunk;
               off_t += static_cast<int32_t>(kBatchLogitsChunk)) {
            const uint32_t mb = static_cast<uint32_t>(
                std::min<int32_t>(static_cast<int32_t>(kBatchLogitsChunk), chunk - off_t));
            const uint64_t h_va =
                d_hidden_.va() + static_cast<size_t>(off_t) * 3072u * sizeof(float);
            if (!launch_linear(lm_head_, h_va, 0ull, d_batch_logits_dev_.va(),
                               mb, 0u, 0u, 0u, err) ||
                !enqueue_memcpy(d_batch_logits_stage_.ptr, d_batch_logits_dev_.ptr,
                                static_cast<size_t>(mb) * vocab * sizeof(float), err) ||
                !flush_burst(true, err)) {
              return false;
            }
            const auto* src = reinterpret_cast<const float*>(d_batch_logits_stage_.ptr);
            for (uint32_t i = 0u; i < mb; ++i) {
              out_all_logits->emplace_back(src + static_cast<size_t>(i) * vocab,
                                           src + static_cast<size_t>(i + 1u) * vocab);
            }
          }
        } else {
          for (int32_t t = 0; t < chunk; ++t) {
            const uint64_t h_va = d_hidden_.va() + static_cast<size_t>(t) * 3072u * sizeof(float);
            if (hessians) {
              if (!record_hessian(*hessians, "lm_head.in_x", h_va, 1u, 3072u, err)) return false;
            }
            if (!launch_linear(lm_head_, h_va, 0ull, d_logits_dev_.va(), 1u, 0u, 0u, 0u, err) ||
                !enqueue_memcpy(d_logits_stage_.ptr, d_logits_dev_.ptr, vocab * sizeof(float), err) ||
                !flush_burst(true, err)) {
              return false;
            }
            std::vector<float> lv(vocab);
            std::memcpy(lv.data(), d_logits_stage_.ptr, vocab * sizeof(float));
            out_all_logits->push_back(std::move(lv));
          }
        }
        if (is_last_chunk && out_last_logits != nullptr && !out_all_logits->empty()) {
          *out_last_logits = out_all_logits->back();
        }
      } else if (is_last_chunk && out_last_logits != nullptr) {
        const uint64_t h_va = d_hidden_.va() + static_cast<size_t>(chunk - 1) * 3072u * sizeof(float);
        if (hessians) {
          if (!record_hessian(*hessians, "lm_head.in_x", h_va, 1u, 3072u, err)) return false;
        }
        if (!launch_linear(lm_head_, h_va, 0ull, d_logits_dev_.va(), 1u, 0u, 0u, 0u, err) ||
            !enqueue_memcpy(d_logits_stage_.ptr, d_logits_dev_.ptr, vocab * sizeof(float), err) ||
            !flush_burst(true, err)) {
          return false;
        }
        out_last_logits->resize(vocab);
        std::memcpy(out_last_logits->data(), d_logits_stage_.ptr, vocab * sizeof(float));
      } else if (is_last_chunk && want_tel && n_opts > 0u) {
        const uint64_t h_va = d_hidden_.va() + static_cast<size_t>(chunk - 1) * 3072u * sizeof(float);
        if (!launch_option_logits(h_va, n_opts, d_z4_opt_logits_dev_.va(), d_z4_opt_logits_stage_.ptr,
                                  d_logits_dev_.va(), d_logits_stage_.ptr, err) ||
            !flush_burst(true, err)) {
          return false;
        }
      } else {
        if (hessians) {
          if (!record_hessian(*hessians, "lm_head.in_x", d_hidden_.va(),
                              static_cast<uint32_t>(chunk), 3072u, err)) {
            return false;
          }
        }
        if (!flush_burst(true, err)) return false;
      }

      if (l37_local_count > 0u) {
        const auto* h37 = reinterpret_cast<const float*>(d_emb_stage_.ptr);
        for (uint32_t r = 0u; r < l37_local_count; ++r) {
          const float* row = h37 + static_cast<size_t>(r) * 3072u;
          for (size_t d = 0u; d < 3072u; ++d) {
            l37_sum[d] += static_cast<double>(row[d]);
          }
        }
        l37_count += l37_local_count;
      }
    }

    if (want_tel) {
      DoryTelemetryResult tel{};
      tel.valid = true;
      tel.loops = loops;
      tel.option_token_ids.assign(option_token_ids.begin(), option_token_ids.end());

      if (loops >= 2) {
        compute_s3_s4_metrics(
            reinterpret_cast<const float*>(d_s3_last_stage_.ptr),
            reinterpret_cast<const float*>(d_s4_last_stage_.ptr),
            tel.loop_delta_norm, tel.cos_s3_s4);
      } else {
        tel.loop_delta_norm = 0.0;
        tel.cos_s3_s4 = 1.0;
      }

      if (want_last_hidden) {
        tel.h_final.resize(3072u);
        std::memcpy(tel.h_final.data(), d_h_final_stage_.ptr, 3072u * sizeof(float));
        tel.last_hidden = tel.h_final;
      }

      const bool fast_opt_gather = can_fast_gather_options();
      if (n_opts > 0u) {
        tel.z4_options.resize(n_opts);
        if (out_last_logits != nullptr) {
          for (uint32_t i = 0; i < n_opts; ++i) {
            const int32_t tok = option_token_ids[i];
            tel.z4_options[i] = (tok >= 0 && tok < cfg_.vocab_size)
                                    ? (*out_last_logits)[static_cast<size_t>(tok)]
                                    : -1e30f;
          }
        } else if (fast_opt_gather) {
          const auto* z4 = reinterpret_cast<const float*>(d_z4_opt_logits_stage_.ptr);
          for (uint32_t i = 0; i < n_opts; ++i) tel.z4_options[i] = z4[i];
        } else {
          const auto* full = reinterpret_cast<const float*>(d_logits_stage_.ptr);
          for (uint32_t i = 0; i < n_opts; ++i) {
            const int32_t tok = option_token_ids[i];
            tel.z4_options[i] = (tok >= 0 && tok < cfg_.vocab_size) ? full[tok] : -1e30f;
          }
        }

        if (want_z3) {
          tel.has_z3_full = true;
          tel.z3_full_options.resize(n_opts);
          if (fast_opt_gather) {
            const auto* z3 = reinterpret_cast<const float*>(d_z3_opt_logits_stage_.ptr);
            for (uint32_t i = 0; i < n_opts; ++i) tel.z3_full_options[i] = z3[i];
          } else {
            const auto* full = reinterpret_cast<const float*>(d_z3_full_logits_stage_.ptr);
            for (uint32_t i = 0; i < n_opts; ++i) {
              const int32_t tok = option_token_ids[i];
              tel.z3_full_options[i] = (tok >= 0 && tok < cfg_.vocab_size) ? full[tok] : -1e30f;
            }
          }
        }
      }
      if (want_l37_mean && l37_count > 0u) {
        tel.l37_mean_hidden.resize(3072u);
        const double inv_n = 1.0 / static_cast<double>(l37_count);
        for (size_t d = 0u; d < 3072u; ++d) {
          tel.l37_mean_hidden[d] = static_cast<float>(l37_sum[d] * inv_n);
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

  // -------------------------------------------------------------------------
  // Batched Multi-Slot 1-Token Forward (Amortizes 2.76 GiB weights across B slots!)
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
      err = "dory2-ze: engine not loaded";
      return false;
    }
    if (loops < 1 || loops > 4) {
      err = "dory2-ze: loops must be 1..4";
      return false;
    }
    const size_t B = items.size();
    if (B > static_cast<size_t>(opts_.max_chunk)) {
      err = "dory2-ze: forward_batch_1tok batch size exceeds max_chunk";
      return false;
    }
    std::vector<uint8_t> seen(slots_.size(), 0u);
    for (size_t b = 0; b < B; ++b) {
      const auto& it = items[b];
      if (it.slot < 0 || it.slot >= static_cast<int32_t>(slots_.size())) {
        err = "dory2-ze: invalid slot index in forward_batch_1tok";
        return false;
      }
      if (seen[static_cast<size_t>(it.slot)]) {
        err = "dory2-ze: duplicate slot in forward_batch_1tok";
        return false;
      }
      seen[static_cast<size_t>(it.slot)] = 1u;
      if (it.token < 0 || it.token >= cfg_.vocab_size) {
        err = "dory2-ze: token id out of range in forward_batch_1tok";
        return false;
      }
      if (slots_[static_cast<size_t>(it.slot)].pos + 1 > opts_.max_ctx) {
        err = "dory2-ze: slot exceeds max_ctx in forward_batch_1tok";
        return false;
      }
      if (it.option_token_ids.size() > kMaxOptionIds) {
        err = "dory2-ze: option_token_ids exceeds max in forward_batch_1tok";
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
    std::vector<PackedSlice> slices;
    slices.reserve(B);
    auto* emb_dst = reinterpret_cast<float*>(d_emb_stage_.ptr);
    auto* slot_dst = reinterpret_cast<int32_t*>(d_batch_slots_stage_.ptr);
    auto* pos_dst = reinterpret_cast<uint32_t*>(d_batch_pos_stage_.ptr);
    auto* row_dst = reinterpret_cast<int32_t*>(d_batch_row_idx_stage_.ptr);
    for (size_t b = 0; b < B; ++b) {
      const auto& it = items[b];
      const uint32_t pos = static_cast<uint32_t>(slots_[static_cast<size_t>(it.slot)].pos);
      gather_embedding_row(it.token, emb_dst + b * 3072u);
      slot_dst[b] = it.slot;
      pos_dst[b] = pos;
      row_dst[b] = static_cast<int32_t>(b);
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
      slices.push_back(ps);
    }

    if (!enqueue_memcpy(d_hidden_.ptr, d_emb_stage_.ptr, B * 3072u * sizeof(float), err) ||
        !enqueue_memcpy(d_batch_slots_dev_.ptr, d_batch_slots_stage_.ptr, B * sizeof(int32_t), err) ||
        !enqueue_memcpy(d_batch_pos_dev_.ptr, d_batch_pos_stage_.ptr, B * sizeof(uint32_t), err) ||
        !enqueue_memcpy(d_batch_row_idx_dev_.ptr, d_batch_row_idx_stage_.ptr, B * sizeof(int32_t), err)) {
      return false;
    }

    std::vector<std::vector<float>> z3_opts_out(B);
    if (!run_packed_chunk_gpu(
            slices, static_cast<uint32_t>(B), /*all_len1=*/true, loops,
            [&](size_t idx) { return items[idx].option_token_ids; },
            z3_opts_out, err)) {
      return false;
    }
    for (size_t b = 0; b < B; ++b) {
      ++slots_[static_cast<size_t>(items[b].slot)].pos;
    }

    bool any_h_final = false;
    for (size_t b = 0; b < B; ++b) {
      if (slices[b].return_hidden) any_h_final = true;
    }
    if (any_h_final) {
      if (!enqueue_memcpy(d_batch_h_final_stage_.ptr, d_hidden_.ptr, B * 3072u * sizeof(float), err)) {
        return false;
      }
    }

    const size_t vocab = static_cast<size_t>(cfg_.vocab_size);
    if (out_logits != nullptr) {
      out_logits->resize(B);
      if (B == 1u) {
        if (!launch_linear(lm_head_, d_hidden_.va(), 0ull, d_logits_dev_.va(), 1u, 0u, 0u, 0u, err) ||
            !enqueue_memcpy(d_logits_stage_.ptr, d_logits_dev_.ptr, vocab * sizeof(float), err) ||
            !flush_burst(true, err)) {
          return false;
        }
        (*out_logits)[0].resize(vocab);
        std::memcpy((*out_logits)[0].data(), d_logits_stage_.ptr, vocab * sizeof(float));
      } else {
        if (!ensure_batch_logits_buf(err)) return false;
        for (size_t off = 0; off < B; off += kBatchLogitsChunk) {
          const uint32_t mb = static_cast<uint32_t>(std::min(kBatchLogitsChunk, B - off));
          const uint64_t h_va = d_hidden_.va() + off * 3072u * sizeof(float);
          if (!launch_linear(lm_head_, h_va, 0ull, d_batch_logits_dev_.va(), mb, 0u, 0u, 0u, err) ||
              !enqueue_memcpy(d_batch_logits_stage_.ptr, d_batch_logits_dev_.ptr,
                              static_cast<size_t>(mb) * vocab * sizeof(float), err) ||
              !flush_burst(true, err)) {
            return false;
          }
          const auto* src = reinterpret_cast<const float*>(d_batch_logits_stage_.ptr);
          for (uint32_t i = 0; i < mb; ++i) {
            (*out_logits)[off + i].assign(src + static_cast<size_t>(i) * vocab,
                                          src + static_cast<size_t>(i + 1u) * vocab);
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
      const auto* s3_all = reinterpret_cast<const float*>(d_batch_s3_stage_.ptr);
      const auto* s4_all = reinterpret_cast<const float*>(d_batch_s4_stage_.ptr);
      const auto* hf_all = reinterpret_cast<const float*>(d_batch_h_final_stage_.ptr);
      for (size_t b = 0; b < B; ++b) {
        auto& tel = (*out_telemetry)[b];
        tel.valid = true;
        tel.loops = loops;
        tel.option_token_ids.assign(items[b].option_token_ids.begin(), items[b].option_token_ids.end());
        if (loops >= 2) {
          compute_s3_s4_metrics(s3_all + b * 3072u, s4_all + b * 3072u,
                                tel.loop_delta_norm, tel.cos_s3_s4);
        }
        if (slices[b].compute_z3_full) {
          tel.has_z3_full = true;
          tel.z3_full_options = std::move(z3_opts_out[b]);
        }
        if (slices[b].return_hidden) {
          tel.h_final.assign(hf_all + b * 3072u, hf_all + (b + 1u) * 3072u);
          tel.last_hidden = tel.h_final;
        }
      }
    } else if (out_logits == nullptr) {
      if (!flush_burst(true, err)) return false;
    }
    return true;
  }

  // -------------------------------------------------------------------------
  // Batched Multi-Slot Zero-Generated-Token Prompt Scoring (C=32 Rocket + L37/h_51!)
  // -------------------------------------------------------------------------
  [[nodiscard]] bool flush_pending(std::string& err) {
    if (!loaded_) return true;
    return flush_burst(true, err);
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
      err = "dory2-ze: engine not loaded";
      return false;
    }
    if (loops < 1 || loops > 4) {
      err = "dory2-ze: loops must be 1..4";
      return false;
    }
    if (biweave_mm_.has_pending_scatter() && items.size() != 1u) {
      err = "dory2-ze: multimodal scatter requires single-item score_batch_prompts";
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
        err = "dory2-ze: empty token span in score_batch_prompts";
        return false;
      }
      if (it.slot < 0 || it.slot >= static_cast<int32_t>(slots_.size())) {
        err = "dory2-ze: invalid slot index in score_batch_prompts";
        return false;
      }
      if (seen[static_cast<size_t>(it.slot)]) {
        err = "dory2-ze: duplicate slot in score_batch_prompts";
        return false;
      }
      seen[static_cast<size_t>(it.slot)] = 1u;
      if (slots_[static_cast<size_t>(it.slot)].pos + static_cast<int32_t>(it.tokens.size()) > opts_.max_ctx) {
        err = "dory2-ze: slot exceeds max_ctx in score_batch_prompts";
        return false;
      }
      if (it.option_token_ids.size() > kMaxOptionIds) {
        err = "dory2-ze: option_token_ids exceeds max in score_batch_prompts";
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

      std::vector<size_t> pack_items;
      std::vector<size_t> take;
      if (total_rem <= max_chunk) {
        pack_items = active;
        take.reserve(active.size());
        for (size_t b : active) {
          take.push_back(items[b].tokens.size() - consumed[b]);
        }
      } else {
        // Pack complete slots up to max_chunk first so tails are not shredded into tiny chunks.
        size_t used = 0u;
        std::vector<uint8_t> picked(active.size(), 0u);
        for (size_t i = 0; i < active.size(); ++i) {
          const size_t b = active[i];
          const size_t rem = items[b].tokens.size() - consumed[b];
          if (used + rem <= max_chunk) {
            pack_items.push_back(b);
            take.push_back(rem);
            used += rem;
            picked[i] = 1u;
          }
        }
        if (pack_items.empty()) {
          const size_t b = active[0];
          const size_t rem = items[b].tokens.size() - consumed[b];
          pack_items.push_back(b);
          take.push_back(std::min(rem, max_chunk));
        } else if (used < max_chunk) {
          const size_t rem_budget = max_chunk - used;
          if (rem_budget >= 64u) {
            for (size_t i = 0; i < active.size(); ++i) {
              if (picked[i]) continue;
              const size_t b = active[i];
              const size_t rem = items[b].tokens.size() - consumed[b];
              if (rem > rem_budget && (rem - rem_budget) >= 64u) {
                pack_items.push_back(b);
                take.push_back(rem_budget);
                break;
              }
            }
          }
        }
      }
      const size_t n_pack = pack_items.size();

      std::vector<PackedSlice> slices;
      slices.reserve(n_pack);
      auto* emb_dst = reinterpret_cast<float*>(d_emb_stage_.ptr);
      auto* slot_dst = reinterpret_cast<int32_t*>(d_batch_slots_stage_.ptr);
      auto* pos_dst = reinterpret_cast<uint32_t*>(d_batch_pos_stage_.ptr);
      auto* row_dst = reinterpret_cast<int32_t*>(d_batch_row_idx_stage_.ptr);
      uint32_t tok_cursor = 0u;
      bool all_len1 = true;
      uint32_t n_finals = 0u;
      bool any_h_final = false;
      bool any_l37_in_chunk = false;
      std::vector<size_t> slice_seq_off(n_pack, 0u);

      for (size_t i = 0; i < n_pack; ++i) {
        const size_t b = pack_items[i];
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
          float* row_dst = emb_dst + static_cast<size_t>(tok_cursor + t) * 3072u;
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
              err = "dory2-ze: token id out of range in score_batch_prompts";
              return false;
            }
            gather_embedding_row(tok, row_dst);
          }
        }
        if (biweave_mm_.has_pending_scatter()) {
          if (!biweave_mm_.apply_chunk_scatter(
                  emb_dst + static_cast<size_t>(tok_cursor) * 3072u,
                  static_cast<int32_t>(consumed[b]),
                  static_cast<int32_t>(len),
                  static_cast<int32_t>(it.tokens.size()),
                  cfg_.hidden_size,
                  err)) {
            return false;
          }
        }
        slot_dst[i] = it.slot;
        pos_dst[i] = start_pos;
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
          row_dst[n_finals] = static_cast<int32_t>(tok_cursor + len - 1u);
          ++n_finals;
          if (ps.return_hidden) any_h_final = true;
        }
        slices.push_back(ps);
        tok_cursor += len;
      }

      if (!enqueue_memcpy(d_hidden_.ptr, d_emb_stage_.ptr,
                          static_cast<size_t>(tok_cursor) * 3072u * sizeof(float), err) ||
          !enqueue_memcpy(d_batch_slots_dev_.ptr, d_batch_slots_stage_.ptr,
                          n_pack * sizeof(int32_t), err) ||
          !enqueue_memcpy(d_batch_pos_dev_.ptr, d_batch_pos_stage_.ptr,
                          n_pack * sizeof(uint32_t), err)) {
        return false;
      }
      if (n_finals > 0u) {
        if (!enqueue_memcpy(d_batch_row_idx_dev_.ptr, d_batch_row_idx_stage_.ptr,
                            static_cast<size_t>(n_finals) * sizeof(int32_t), err)) {
          return false;
        }
      }

      std::vector<std::vector<float>> z3_opts_out(B);
      if (!run_packed_chunk_gpu(
              slices, tok_cursor, all_len1, loops,
              [&](size_t idx) { return items[idx].option_token_ids; },
              z3_opts_out, err, any_l37_in_chunk)) {
        return false;
      }
      for (const auto& ps : slices) {
        slots_[static_cast<size_t>(ps.slot)].pos += static_cast<int32_t>(ps.tok_len);
        consumed[ps.item_idx] += ps.tok_len;
      }

      if (n_finals > 0u) {
        if (any_h_final) {
          if (!enqueue_kernel(k_gather_rows_f32_, n_finals, 1u, 1u, 256u, 1u, 1u, err,
                              ZePtr{d_hidden_.va()}, ZePtr{d_batch_row_idx_dev_.va()},
                              ZePtr{d_batch_h_final_dev_.va()}, n_finals, 3072u) ||
              !enqueue_memcpy(d_batch_h_final_stage_.ptr, d_batch_h_final_dev_.ptr,
                              static_cast<size_t>(n_finals) * 3072u * sizeof(float), err)) {
            return false;
          }
        }
        if (!compute_packed_option_logits(
                slices, tok_cursor,
                [&](size_t idx) { return items[idx].option_token_ids; },
                out_telemetry, err)) {
          return false;
        }
      } else {
        if (!flush_burst(true, err)) return false;
      }

      if (any_l37_in_chunk) {
        const auto* h37_all = reinterpret_cast<const float*>(d_emb_stage_.ptr);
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
            const float* row = h37_all + row_idx * 3072u;
            for (size_t d = 0u; d < 3072u; ++d) {
              l37_sums[b][d] += static_cast<double>(row[d]);
            }
            ++l37_counts[b];
          }
        }
      }

      if (n_finals > 0u) {
        const auto* s3_all = reinterpret_cast<const float*>(d_batch_s3_stage_.ptr);
        const auto* s4_all = reinterpret_cast<const float*>(d_batch_s4_stage_.ptr);
        const auto* hf_all = reinterpret_cast<const float*>(d_batch_h_final_stage_.ptr);
        for (const auto& ps : slices) {
          if (!ps.is_final) continue;
          auto& tel = out_telemetry[ps.item_idx];
          tel.valid = true;
          if (loops >= 2) {
            compute_s3_s4_metrics(s3_all + static_cast<size_t>(ps.final_rank) * 3072u,
                                  s4_all + static_cast<size_t>(ps.final_rank) * 3072u,
                                  tel.loop_delta_norm, tel.cos_s3_s4);
          }
          if (ps.compute_z3_full) {
            tel.has_z3_full = true;
            tel.z3_full_options = std::move(z3_opts_out[ps.item_idx]);
          }
          if (ps.return_hidden) {
            const float* src_h = hf_all + static_cast<size_t>(ps.final_rank) * 3072u;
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
      }
    }
    return true;
  }

  // Standard forward_tokens matching Dory2AqlEngine / Dory2CudaEngine signature.
  [[nodiscard]] bool forward_tokens(
      int32_t slot,
      std::span<const int32_t> tokens,
      int32_t loops,
      std::vector<float>* out_last_logits,
      std::vector<std::vector<float>>* out_all_logits,
      std::string& err,
      std::map<std::string, HessianSpace>* hessians = nullptr,
      bool linear_depth_weighting = false) {
    return forward_tokens_with_telemetry(
        slot, tokens, loops, {}, false, out_last_logits, nullptr, err,
        out_all_logits, hessians, linear_depth_weighting);
  }

  // Convenience aliases matching prompt specification.
  [[nodiscard]] bool prefill_tokens(
      int32_t slot,
      std::span<const int32_t> tokens,
      int32_t loops,
      std::vector<float>* out_last_logits,
      std::string& err) {
    return forward_tokens(slot, tokens, loops, out_last_logits, nullptr, err);
  }

  [[nodiscard]] bool forward_logits_slot(
      int32_t slot,
      std::span<const int32_t> tokens,
      int32_t loops,
      std::vector<float>& out_last_logits,
      std::string& err) {
    return forward_tokens(slot, tokens, loops, &out_last_logits, nullptr, err);
  }

  [[nodiscard]] bool score_options(
      int32_t slot,
      std::span<const int32_t> tokens,
      int32_t loops,
      std::span<const int32_t> option_token_ids,
      bool compute_z3_full,
      DoryTelemetryResult& out_telemetry,
      std::string& err) {
    return forward_tokens_with_telemetry(
        slot, tokens, loops, option_token_ids, compute_z3_full, nullptr, &out_telemetry, err);
  }

  // Fast single-token greedy decode step (ONE in-order command list, 4-byte PCIe readback!).
  [[nodiscard]] bool decode_token_argmax(
      int32_t slot, int32_t token, int32_t loops, int32_t& out_next_token, std::string& err) {
    if (!loaded_ || slot < 0 || slot >= static_cast<int32_t>(slots_.size())) {
      err = "dory2-ze: invalid engine/slot";
      return false;
    }
    auto& sl = slots_[slot];
    if (sl.pos >= opts_.max_ctx) {
      err = "dory2-ze: context full";
      return false;
    }
    if (!ensure_slot_pages(slot, sl.pos + 1, err)) {
      return false;
    }
    gather_embedding_row(token, reinterpret_cast<float*>(d_emb_stage_.ptr));
    reinterpret_cast<int32_t*>(d_batch_slots_stage_.ptr)[0] = slot;
    reinterpret_cast<uint32_t*>(d_batch_pos_stage_.ptr)[0] = static_cast<uint32_t>(sl.pos);

    if (!enqueue_memcpy(d_hidden_.ptr, d_emb_stage_.ptr, 3072u * sizeof(float), err) ||
        !enqueue_memcpy(d_batch_slots_dev_.ptr, d_batch_slots_stage_.ptr, sizeof(int32_t), err) ||
        !enqueue_memcpy(d_batch_pos_dev_.ptr, d_batch_pos_stage_.ptr, sizeof(uint32_t), err)) {
      return false;
    }
    if (!run_chunk_gpu(sl, slot, 1, sl.pos, loops, false, false, 0u, nullptr, false, err)) return false;
    ++sl.pos;
    if (!launch_linear(lm_head_, d_hidden_.va(), 0ull, d_logits_dev_.va(), 1u, 0u, 0u, 0u, err)) {
      return false;
    }
    const uint32_t vocab = static_cast<uint32_t>(cfg_.vocab_size);
    if (!enqueue_kernel(k_argmax_, 1u, 1u, 1u, 256u, 1u, 1u, err,
                        ZePtr{d_logits_dev_.va()}, ZePtr{d_argmax_dev_.va()}, vocab) ||
        !enqueue_memcpy(d_argmax_stage_.ptr, d_argmax_dev_.ptr, sizeof(int32_t), err) ||
        !flush_burst(true, err)) {
      return false;
    }
    out_next_token = *reinterpret_cast<const int32_t*>(d_argmax_stage_.ptr);
    return true;
  }

  [[nodiscard]] bool decode_token(
      int32_t slot, int32_t token, int32_t loops, int32_t& out_next_token, std::string& err) {
    return decode_token_argmax(slot, token, loops, out_next_token, err);
  }

  // Wave-2 Roofline: Reusable GPU-resident speculative checkpoint (0 alloc/free after first round).
  void spec_clear_checkpoint(int32_t slot) noexcept {
    if (slot < 0) return;
    erase_snapshot("__w2_spec_s" + std::to_string(slot));
  }

  [[nodiscard]] bool spec_save_checkpoint(int32_t slot, int32_t /*draft_loops*/, std::string& err) {
    int32_t out_p = 0;
    return snapshot_slot(slot, "__w2_spec_s" + std::to_string(slot), out_p, err);
  }

  [[nodiscard]] bool spec_rewind_to_checkpoint(
      int32_t slot, std::string& err, bool /*full_loop_restore*/ = false) {
    int32_t out_p = 0;
    return rewind_slot(slot, "__w2_spec_s" + std::to_string(slot), out_p, err);
  }

  // Wave-2 Roofline: Fast batched greedy verify (single MR8 lm_head pass + device argmax,
  // 32-byte PCIe stage copy instead of 2.62 MiB PCIe logits readback!).
  [[nodiscard]] bool forward_tokens_argmax_batch(
      int32_t slot,
      std::span<const int32_t> tokens,
      int32_t loops,
      std::vector<int32_t>& out_argmax_ids,
      std::string& err) {
    out_argmax_ids.clear();
    if (tokens.empty()) return true;
    if (!loaded_ || slot < 0 || slot >= static_cast<int32_t>(slots_.size())) {
      err = "dory2-ze: invalid engine/slot";
      return false;
    }
    if (loops < 1 || loops > 4) {
      err = "dory2-ze: loops must be 1..4";
      return false;
    }
    auto& sl = slots_[slot];
    const int32_t total = static_cast<int32_t>(tokens.size());
    if (sl.pos + total > opts_.max_ctx) {
      err = "dory2-ze: sequence exceeds max_ctx";
      return false;
    }
    for (int32_t tok : tokens) {
      if (tok < 0 || tok >= cfg_.vocab_size) {
        err = "dory2-ze: token id out of range";
        return false;
      }
    }
    if (!ensure_batch_logits_buf(err)) return false;
    if (!ensure_slot_pages(slot, sl.pos + total, err)) return false;
    out_argmax_ids.resize(static_cast<size_t>(total));
    const uint32_t vocab = static_cast<uint32_t>(cfg_.vocab_size);
    const int32_t max_step = std::min<int32_t>(opts_.max_chunk, static_cast<int32_t>(kBatchLogitsChunk));
    for (int32_t off = 0; off < total; off += max_step) {
      const int32_t chunk = std::min<int32_t>(max_step, total - off);
      float* stage = reinterpret_cast<float*>(d_emb_stage_.ptr);
      for (int32_t i = 0; i < chunk; ++i) {
        gather_embedding_row(tokens[static_cast<size_t>(off + i)], stage + static_cast<size_t>(i) * 3072u);
      }
      if (!enqueue_memcpy(d_hidden_.ptr, d_emb_stage_.ptr,
                          static_cast<size_t>(chunk) * 3072u * sizeof(float), err) ||
          !run_chunk_gpu(sl, slot, chunk, sl.pos, loops, false, false, 0u, nullptr, false, err)) {
        return false;
      }
      sl.pos += chunk;
      const uint32_t mb = static_cast<uint32_t>(chunk);
      if (!launch_linear(lm_head_, d_hidden_.va(), 0ull, d_batch_logits_dev_.va(), mb, 0u, 0u, 0u, err) ||
          !enqueue_kernel(k_argmax_, mb, 1u, 1u, 256u, 1u, 1u, err,
                          ZePtr{d_batch_logits_dev_.va()}, ZePtr{d_argmax_dev_.va()}, vocab) ||
          !enqueue_memcpy(d_argmax_stage_.ptr, d_argmax_dev_.ptr,
                          static_cast<size_t>(chunk) * sizeof(int32_t), err) ||
          !flush_burst(true, err)) {
        return false;
      }
      const auto* ids = reinterpret_cast<const int32_t*>(d_argmax_stage_.ptr);
      for (int32_t i = 0; i < chunk; ++i) {
        out_argmax_ids[static_cast<size_t>(off + i)] = ids[i];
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
        e = "dory2-ze: token id out of range";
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
  // 5. Logit Dump (D2LG / D2L2) & Full-Vocab KLD / ΔPPL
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
      err = "dory2-ze: cannot write logits dump: " + path;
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
    return static_cast<bool>(ofs);
  }

  [[nodiscard]] bool dump_logits_sequences(
      const std::string& path,
      const std::vector<std::vector<int32_t>>& sequences,
      int32_t loops,
      std::string& err) {
    if (sequences.empty()) {
      err = "dory2-ze: dump_logits_sequences requires at least one sequence";
      return false;
    }
    std::ofstream ofs(path, std::ios::binary);
    if (!ofs) {
      err = "dory2-ze: cannot write logits dump: " + path;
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
    return static_cast<bool>(ofs);
  }

  [[nodiscard]] bool eval_kld_against_ref(
      const std::string& ref_path,
      int32_t loops_override,
      KldEvalReport& out,
      std::string& err) {
    out = {};
    std::ifstream ifs(ref_path, std::ios::binary);
    if (!ifs) {
      err = "dory2-ze: cannot open ref logits file: " + ref_path;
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
      err = "dory2-ze: invalid ref logits header";
      return false;
    }
    std::vector<std::vector<int32_t>> sequences;
    if (std::memcmp(magic, "D2LG", 4) == 0) {
      sequences.resize(1);
      sequences[0].resize(count_field);
      ifs.read(reinterpret_cast<char*>(sequences[0].data()),
               static_cast<std::streamsize>(sequences[0].size() * sizeof(int32_t)));
    } else if (std::memcmp(magic, "D2L2", 4) == 0) {
      sequences.resize(count_field);
      for (uint32_t s = 0; s < count_field; ++s) {
        uint32_t len = 0;
        ifs.read(reinterpret_cast<char*>(&len), sizeof(len));
        sequences[s].resize(len);
        ifs.read(reinterpret_cast<char*>(sequences[s].data()),
                 static_cast<std::streamsize>(sequences[s].size() * sizeof(int32_t)));
      }
    } else {
      err = "dory2-ze: invalid ref logits magic";
      return false;
    }
    if (!ifs) {
      err = "dory2-ze: truncated ref logits tokens";
      return false;
    }

    const int32_t loops = (loops_override > 0) ? loops_override : ref_loops;
    std::vector<float> ref_row(vocab);
    double sum_kld = 0.0, max_kld = 0.0;
    uint64_t total_tokens = 0, top1_hits = 0, nll_count = 0;
    double ref_nll_sum = 0.0, test_nll_sum = 0.0;

    for (const auto& seq : sequences) {
      if (!reset_slot(0, err)) return false;
      std::vector<std::vector<float>> test_logits;
      if (!forward_tokens(0, seq, loops, nullptr, &test_logits, err)) return false;
      for (size_t t = 0; t < seq.size(); ++t) {
        ifs.read(reinterpret_cast<char*>(ref_row.data()),
                 static_cast<std::streamsize>(vocab * sizeof(float)));
        if (!ifs) { err = "dory2-ze: truncated ref logits"; return false; }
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
          const double lp = static_cast<double>(ref_row[i]) - r_lse;
          const double lq = static_cast<double>(test_row[i]) - q_lse;
          const double p = std::exp(lp);
          if (p > 1e-30) kld += p * (lp - lq);
        }
        sum_kld += kld;
        max_kld = std::max(max_kld, kld);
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
      err = "dory2-ze: collect_hessians requires at least one token sequence";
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

    std::ofstream man(out_dir + "/manifest.json");
    if (!man) { err = "dory2-ze: cannot write manifest.json"; return false; }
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
      for (size_t i = 0; i < sp.diag.size(); ++i) diag_f32[i] = static_cast<float>(sp.diag[i] * inv_n);
      std::vector<float> blk_f32(sp.blk128.size());
      for (size_t i = 0; i < sp.blk128.size(); ++i) blk_f32[i] = static_cast<float>(sp.blk128[i] * inv_n);
      {
        std::ofstream df(out_dir + "/" + key + ".diag.f32", std::ios::binary);
        df.write(reinterpret_cast<const char*>(diag_f32.data()),
                 static_cast<std::streamsize>(diag_f32.size() * sizeof(float)));
        if (!df) { err = "dory2-ze: failed writing diag for " + key; return false; }
      }
      {
        std::ofstream bf(out_dir + "/" + key + ".blk128.f32", std::ios::binary);
        bf.write(reinterpret_cast<const char*>(blk_f32.data()),
                 static_cast<std::streamsize>(blk_f32.size() * sizeof(float)));
        if (!bf) { err = "dory2-ze: failed writing blk128 for " + key; return false; }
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
  struct ZePtr {
    uint64_t va = 0;
  };

  enum class SourceMode : uint8_t { Safetensors = 0, F32Dir = 1, Gguf = 2 };
  enum class LayerKind : uint8_t { Gdp = 0, FullAttn = 1, Mlp = 2 };

  struct LayerDeviceWeights {
    LayerKind kind = LayerKind::Mlp;
    bool conditioned = false;
    catalyst_ze::ZeDeviceBuffer norm_w{};

    ZeDeviceMatrix q_proj;
    ZeDeviceMatrix k_proj;
    ZeDeviceMatrix v_proj;
    ZeDeviceMatrix o_proj;
    ZeDeviceMatrix z_proj;
    ZeDeviceMatrix a_proj;
    ZeDeviceMatrix b_proj;
    ZeDeviceMatrix up_proj;
    ZeDeviceMatrix down_proj;

    catalyst_ze::ZeDeviceBuffer conv_w{};
    catalyst_ze::ZeDeviceBuffer a_log{};
    catalyst_ze::ZeDeviceBuffer dt_bias{};
    catalyst_ze::ZeDeviceBuffer gdp_norm_w{};

    ZeDeviceMatrix cond_down_proj;
    ZeDeviceMatrix cond_up_proj;
    catalyst_ze::ZeDeviceBuffer cond_gamma{};
    catalyst_ze::ZeDeviceBuffer cond_beta{};
    catalyst_ze::ZeDeviceBuffer cond_gate{};
    catalyst_ze::ZeDeviceBuffer cond_adapter_gate{};
  };

  struct SlotState {
    int32_t pos = 0;
    catalyst_ze::ZeDeviceBuffer k_cache{};   // [15, max_ctx, kv_k_row_bytes()] (FP16 2048B or TQ8 1040B)
    catalyst_ze::ZeDeviceBuffer v_cache{};   // [15, max_ctx, kv_v_row_bytes()] (FP16 2048B or TQ4 528B)
    catalyst_ze::ZeDeviceBuffer gdp_s{};     // [56, 96*64*32] FP32
    catalyst_ze::ZeDeviceBuffer gdp_conv{};  // [56, 3*11264] FP32
  };

  struct SlotSnapshot {
    int32_t slot = 0;
    int32_t pos = 0;
    bool on_device = false;
    catalyst_ze::ZeDeviceBuffer gdp_s_dev{};
    catalyst_ze::ZeDeviceBuffer gdp_conv_dev{};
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
    if (d_batch_logits_dev_.valid() && d_batch_logits_stage_.valid()) return true;
    const size_t bytes = kBatchLogitsChunk * static_cast<size_t>(cfg_.vocab_size) * sizeof(float);
    return alloc_dev_buf(bytes, d_batch_logits_dev_, err, &scratch_vram_bytes_) &&
           alloc_host_buf(bytes, d_batch_logits_stage_, err);
  }

  [[nodiscard]] static int32_t cond_state_index(int32_t loops, int32_t depth) noexcept {
    return (loops * (loops - 1)) / 2 + depth;  // 0..9
  }

  void free_snapshot(SlotSnapshot& snap) noexcept {
    if (snap.on_device && rt_) {
      if (snap.gdp_s_dev.valid()) {
        const size_t sz = snap.gdp_s_dev.size;
        vram_allocated_bytes_ = (vram_allocated_bytes_ >= sz) ? (vram_allocated_bytes_ - sz) : 0u;
        scratch_vram_bytes_ = (scratch_vram_bytes_ >= sz) ? (scratch_vram_bytes_ - sz) : 0u;
        free_dev_buf(snap.gdp_s_dev);
      }
      if (snap.gdp_conv_dev.valid()) {
        const size_t sz = snap.gdp_conv_dev.size;
        vram_allocated_bytes_ = (vram_allocated_bytes_ >= sz) ? (vram_allocated_bytes_ - sz) : 0u;
        scratch_vram_bytes_ = (scratch_vram_bytes_ >= sz) ? (scratch_vram_bytes_ - sz) : 0u;
        free_dev_buf(snap.gdp_conv_dev);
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
      if (!flush_burst(true, err)) return false;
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

  void free_dev_buf(catalyst_ze::ZeDeviceBuffer& b) noexcept {
    if (rt_ && b.valid()) {
      rt_->track_device_free(b.size);
      rt_->free_buffer(b);
    } else {
      b = {};
    }
  }

  void free_matrix(ZeDeviceMatrix& m) noexcept {
    free_dev_buf(m.data);
    free_dev_buf(m.scales);
    free_dev_buf(m.suh);
    free_dev_buf(m.helix_v);
    free_dev_buf(m.helix_u);
    m = {};
  }

  // Strict VRAM budget enforcement on EVERY private device allocation!
  [[nodiscard]] bool alloc_dev_buf(
      size_t bytes, catalyst_ze::ZeDeviceBuffer& out, std::string& err, size_t* counter = nullptr) {
    const size_t aligned = std::max<size_t>((bytes + 4095u) & ~size_t{4095u}, 4096u);
    const size_t cap_bytes = opts_.max_vram_mib * 1024ull * 1024ull;
    if (cap_bytes > 0u && vram_allocated_bytes_ + aligned > cap_bytes) {
      err = "dory2-ze: VRAM cap exceeded (" +
            std::to_string((vram_allocated_bytes_ + aligned) / (1024ull * 1024ull)) +
            " MiB > --max-vram-mib " + std::to_string(opts_.max_vram_mib) + ")";
      return false;
    }
    if (!rt_->alloc_device_private(aligned, out, err, 256u)) return false;
    rt_->track_device_alloc(out.size);
    vram_allocated_bytes_ += out.size;
    if (counter) *counter += out.size;
    return true;
  }

  [[nodiscard]] bool alloc_host_buf(
      size_t bytes, catalyst_ze::ZeDeviceBuffer& out, std::string& err) {
    const size_t aligned = std::max<size_t>((bytes + 4095u) & ~size_t{4095u}, 4096u);
    return rt_->alloc_host_staging(aligned, out, err, 256u);
  }

  [[nodiscard]] bool upload_raw(
      const void* src, size_t bytes, catalyst_ze::ZeDeviceBuffer& dst, std::string& err,
      size_t* counter = nullptr) {
    if (!alloc_dev_buf(bytes, dst, err, counter)) return false;
    return rt_->copy_h2d(dst.ptr, src, bytes, err);
  }

  [[nodiscard]] bool upload_f32_vec(
      const std::vector<float>& v, catalyst_ze::ZeDeviceBuffer& dst, std::string& err,
      size_t* counter = nullptr) {
    return upload_raw(v.data(), v.size() * sizeof(float), dst, err, counter);
  }

  [[nodiscard]] bool ensure_snapshot_stage(std::string& err) {
    if (d_snap_gdp_s_stage_.valid() && d_snap_gdp_conv_stage_.valid()) return true;
    const size_t gdp_s_bytes = static_cast<size_t>(kNumVirtualGdp) * kGdpSFloats * sizeof(float);
    const size_t gdp_c_bytes = static_cast<size_t>(kNumVirtualGdp) * kGdpConvFloats * sizeof(float);
    return alloc_host_buf(gdp_s_bytes, d_snap_gdp_s_stage_, err) &&
           alloc_host_buf(gdp_c_bytes, d_snap_gdp_conv_stage_, err);
  }

  [[nodiscard]] bool ensure_hessian_buffers(std::string& err) {
    if (d_gram_diag_dev_.valid() && d_gram_blk128_dev_.valid()) return true;
    const size_t diag_bytes = 12288u * sizeof(float);
    const size_t blk_bytes = (12288u / 128u) * 128u * 128u * sizeof(float);
    return alloc_dev_buf(diag_bytes, d_gram_diag_dev_, err, &scratch_vram_bytes_) &&
           alloc_dev_buf(blk_bytes, d_gram_blk128_dev_, err, &scratch_vram_bytes_) &&
           alloc_host_buf(diag_bytes, d_gram_diag_stage_, err) &&
           alloc_host_buf(blk_bytes, d_gram_blk128_stage_, err);
  }

  [[nodiscard]] bool ensure_burst_open(std::string& err) {
    if (burst_open_) return true;
    if (!rt_->wait_pending_fence(err)) return false;
    if (!rt_->reset_command_list(burst_cl_, err)) return false;
    burst_open_ = true;
    return true;
  }

  [[nodiscard]] bool enqueue_memcpy(void* dst, const void* src, size_t bytes, std::string& err) {
    if (bytes == 0u) return true;
    if (!ensure_burst_open(err)) return false;
    return rt_->append_memcpy(burst_cl_, dst, src, bytes, err);
  }

  template <typename... Args>
  [[nodiscard]] bool enqueue_kernel(
      const catalyst_ze::ZeKernelInfo* kern,
      uint32_t gx, uint32_t gy, uint32_t gz,
      uint32_t bx, uint32_t by, uint32_t bz,
      std::string& err,
      Args... args) {
    if (!ensure_burst_open(err)) return false;
    return rt_->append_kernel(
        burst_cl_, kern, gx, gy, gz, bx, by, bz,
        [&](catalyst_ze::ZeArgPacker& packer) -> bool {
          bool ok = true;
          auto push_one = [&](const auto& v) {
            if (!ok) return;
            using T = std::decay_t<decltype(v)>;
            if constexpr (std::is_same_v<T, ZePtr>) {
              ok = packer.push_ptr(v.va, err);
            } else {
              ok = packer.push(v, err);
            }
          };
          (push_one(args), ...);
          return ok;
        },
        err);
  }

  [[nodiscard]] bool flush_burst(bool wait_completion, std::string& err) {
    if (!burst_open_) {
      return wait_completion ? rt_->wait_pending_fence(err) : true;
    }
    burst_open_ = false;
    return rt_->execute_list(burst_cl_, wait_completion, err);
  }

  [[nodiscard]] bool resolve_kernels(std::string& err) {
    auto req = [&](const char* name, const catalyst_ze::ZeKernelInfo*& dst) -> bool {
      dst = mod_.find_kernel(name);
      if (!dst) {
        err = std::string("dory2-ze: missing kernel in zebin: ") + name;
        return false;
      }
      return true;
    };
    // Optional Wave C T5P5 unpack-once INT8 DPAS rocket path (gracefully falls back on older zebins).
    k_unpack_t5p5_i8_ = mod_.find_kernel("k_dory2_unpack_t5p5_i8");
    k_gemm_i8_dpas_ = mod_.find_kernel("k_dory2_gemm_i8_dpas");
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
      k_kv_append_blendq_ = mod_.find_kernel("k_dory2_kv_append_blendq");
      k_kv_append_blendq_batched_ = mod_.find_kernel("k_dory2_kv_append_blendq_batched");
      k_gqa_attn_blendq_ = mod_.find_kernel("k_dory2_gqa_attn_blendq");
      k_gqa_decode_fast_blendq_ = mod_.find_kernel("k_dory2_gqa_decode_fast_blendq");
      k_gqa_prefill_fa2_blendq_ = mod_.find_kernel("k_dory2_gqa_prefill_fa2_blendq");
      k_gqa_attn_batched_blendq_ = mod_.find_kernel("k_dory2_gqa_attn_batched_blendq");
    }
    return req("k_dory2_copy_f32", k_copy_f32_) &&
           req("k_dory2_zero_f32", k_zero_f32_) &&
           req("k_dory2_gather_rows_f32", k_gather_rows_f32_) &&
           req("k_dory2_f32_to_bf16", k_f32_to_bf16_) &&
           req("k_dory2_gemv_bf16", k_gemv_bf16_) &&
           req("k_dory2_gemm_bf16_dpas", k_gemm_bf16_dpas_) &&
           req("k_dory2_quant_x_q8_1", k_quant_x_q8_1_) &&
           req("k_dory2_gemv_q8_0_soa", k_gemv_q8_0_soa_) &&
           req("k_dory2_gemm_q8_0_dpas", k_gemm_q8_0_dpas_) &&
           req("k_dory2_fitq2_prep_x", k_fitq2_prep_x_) &&
           ([&]() {
             k_gemv_fitq2_t5p5_mr8_quad_ = mod_.find_kernel("k_dory2_gemv_fitq2_t5p5_mr8_quad");
             k_gemv_q8_0_soa_mr8_ = mod_.find_kernel("k_dory2_gemv_q8_0_soa_mr8");
             k_gemv_bf16_mr8_pair_ = mod_.find_kernel("k_dory2_gemv_bf16_mr8_pair");
             k_relu2_fitq2_prep_x_ = mod_.find_kernel("k_dory2_relu2_fitq2_prep_x");
             return true;
           })() &&
           req("k_dory2_gemv_fitq2_t5p5", k_gemv_fitq2_t5p5_) &&
           req("k_dory2_gemv_fitq2_gen", k_gemv_fitq2_gen_) &&
           req("k_dory2_gemm_fitq2_t5p5_dpas", k_gemm_fitq2_t5p5_dpas_) &&
           req("k_dory2_gemm_fitq2_gen_dpas", k_gemm_fitq2_gen_dpas_) &&
           req("k_dory2_lm_head_exact_slice_bf16", k_lm_head_exact_slice_bf16_) &&
           req("k_dory2_lm_head_gather_bf16", k_lm_head_gather_bf16_) &&
           req("k_dory2_lm_head_gather_bf16_packed", k_lm_head_gather_bf16_packed_) &&
           req("k_dory2_lm_head_exact_slice_q8_0", k_lm_head_exact_slice_q8_0_) &&
           req("k_dory2_lm_head_gather_q8_0", k_lm_head_gather_q8_0_) &&
           req("k_dory2_lm_head_gather_q8_0_packed", k_lm_head_gather_q8_0_packed_) &&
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

  [[nodiscard]] const muse_exl3::MixAGgufTensor* find_gguf_tensor(const std::string& hf_name) const noexcept {
    if (!gguf_file_) return nullptr;
    if (const auto* tv = gguf_file_->find_tensor(hf_name)) return tv;
    if (hf_name == "model.embed_tokens.weight") return gguf_file_->find_tensor("token_embd.weight");
    if (hf_name == "lm_head.weight") return gguf_file_->find_tensor("output.weight");
    if (hf_name == "model.norm_f.weight") return gguf_file_->find_tensor("output_norm.weight");
    return nullptr;
  }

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
          err = "dory2-ze: invalid f32 file size: " + p;
          return false;
        }
        out.resize(sz / 4u);
        std::ifstream ifs(p, std::ios::binary);
        if (!ifs.read(reinterpret_cast<char*>(out.data()), static_cast<std::streamsize>(sz))) {
          err = "dory2-ze: failed reading: " + p;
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
      err = "dory2-ze: missing tensor in weights-f32-dir: " + name;
      return false;
    }
    const muse_exl3::MixAGgufTensor* tv = find_gguf_tensor(name);
    if (!tv || tv->data == nullptr || tv->n_bytes == 0u) {
      err = "dory2-ze: missing tensor in GGUF: " + name;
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
        err = "dory2-ze: invalid Q6_K tensor size for: " + name;
        return false;
      }
      dory2_fitq2_gems::dequant_q6_k_row(tv->data, count, out.data());
    } else {
      err = "dory2-ze: unsupported host F32 decode format (" + std::to_string(tv->gguf_type) +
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

  [[nodiscard]] bool bind_host_embeddings(std::string& err) {
    embed_kind_ = EmbedKind::None;
    const std::string name = "model.embed_tokens.weight";
    if (source_mode_ == SourceMode::Safetensors) {
      const auto* e = primary_sf_.find(name);
      if (!e || e->dtype != "BF16") {
        err = "dory2-ze: missing BF16 model.embed_tokens.weight";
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
          err = "dory2-ze: embed_tokens.weight.f32 unexpected byte size";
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
      err = "dory2-ze: missing embed_tokens.weight";
      return false;
    }
    const muse_exl3::MixAGgufTensor* tv = find_gguf_tensor(name);
    if (!tv || tv->data == nullptr || tv->n_bytes == 0u) {
      err = "dory2-ze: missing embed_tokens in GGUF";
      return false;
    }
    const size_t vocab = static_cast<size_t>(cfg_.vocab_size);
    size_t expect_bytes = 0u;
    switch (tv->gguf_type) {
      case muse_exl3::kGgufTypeBF16:
      case muse_exl3::kGgufTypeF16: expect_bytes = vocab * 3072u * 2u; break;
      case muse_exl3::kGgufTypeF32: expect_bytes = vocab * 3072u * 4u; break;
      case muse_exl3::kGgufTypeQ8_0: expect_bytes = vocab * (3072u / 32u) * 34u; break;
      case muse_exl3::kGgufTypeQ6_K: expect_bytes = vocab * (3072u / 256u) * 210u; break;
      default:
        err = "dory2-ze: unsupported GGUF embed_tokens format type=" + std::to_string(tv->gguf_type);
        return false;
    }
    if (tv->n_bytes != expect_bytes) {
      err = "dory2-ze: GGUF embed_tokens byte size mismatch";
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
      std::memcpy(dst_3072, embed_f32_ptr_ + row * 3072u, 3072u * sizeof(float));
    } else if (embed_kind_ == EmbedKind::GgufView) {
      if (embed_gguf_tv_.gguf_type == muse_exl3::kGgufTypeBF16) {
        const uint16_t* src = reinterpret_cast<const uint16_t*>(embed_gguf_tv_.data) + row * 3072u;
        for (size_t i = 0; i < 3072u; ++i) dst_3072[i] = bf16_bits_to_f32(src[i]);
      } else if (embed_gguf_tv_.gguf_type == muse_exl3::kGgufTypeF32) {
        std::memcpy(dst_3072, reinterpret_cast<const float*>(embed_gguf_tv_.data) + row * 3072u,
                    3072u * sizeof(float));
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
      ZeDeviceMatrix& dst, std::string& err) {
    const muse_exl3::MixAGgufTensor* tv_v = find_gguf_tensor(name + ".helix_v");
    const muse_exl3::MixAGgufTensor* tv_u = find_gguf_tensor(name + ".helix_u");
    if (tv_v == nullptr || tv_u == nullptr) return true;
    if (tv_v->data == nullptr || tv_u->data == nullptr ||
        tv_v->gguf_type != muse_exl3::kGgufTypeBF16 ||
        tv_u->gguf_type != muse_exl3::kGgufTypeBF16 ||
        tv_v->n_dims != 2u || tv_u->n_dims != 2u ||
        tv_v->ne[0] != expected_cols || tv_u->ne[1] != expected_rows ||
        tv_v->ne[1] != tv_u->ne[0]) {
      err = "dory2-ze: malformed Helix strand metadata/dims for: " + name;
      return false;
    }
    const uint64_t r64 = tv_v->ne[1];
    if (r64 == 0u || r64 > 64u || (r64 & 7u) != 0u) {
      err = "dory2-ze: unsupported Helix rank (" + std::to_string(r64) + ") for: " + name;
      return false;
    }
    const uint32_t rank = static_cast<uint32_t>(r64);
    const size_t expect_v_bytes = static_cast<size_t>(rank) * expected_cols * 2u;
    const size_t expect_u_bytes = static_cast<size_t>(expected_rows) * rank * 2u;
    if (tv_v->n_bytes != expect_v_bytes || tv_u->n_bytes != expect_u_bytes) {
      err = "dory2-ze: Helix strand byte size mismatch for: " + name;
      return false;
    }
    if (!upload_raw(tv_v->data, expect_v_bytes, dst.helix_v, err, &weights_vram_bytes_) ||
        !upload_raw(tv_u->data, expect_u_bytes, dst.helix_u, err, &weights_vram_bytes_)) {
      return false;
    }
    dst.helix_rank = rank;
    return true;
  }

  [[nodiscard]] bool upload_matrix(
      const std::string& name, uint32_t expected_rows, uint32_t expected_cols,
      ZeDeviceMatrix& dst, std::string& err) {
    dst = {};
    dst.rows = expected_rows;
    dst.cols = expected_cols;

    if (source_mode_ == SourceMode::Safetensors) {
      const auto* e = primary_sf_.find(name);
      if (!e || e->dtype != "BF16") {
        err = "dory2-ze: missing BF16 matrix: " + name;
        return false;
      }
      const size_t bytes = static_cast<size_t>(expected_rows) * expected_cols * 2u;
      if (e->byte_len != bytes) {
        err = "dory2-ze: byte size mismatch for " + name;
        return false;
      }
      dst.kind = MatrixKind::BF16;
      return upload_raw(primary_sf_.raw_ptr(*e), bytes, dst.data, err, &weights_vram_bytes_);
    }

    if (source_mode_ == SourceMode::F32Dir) {
      const std::string p = opts_.weights_f32_dir + "/" + name + ".f32";
      const size_t elems = static_cast<size_t>(expected_rows) * expected_cols;
      const size_t bf16_bytes = elems * 2u;
      if (std::filesystem::exists(p)) {
        if (std::filesystem::file_size(p) != elems * sizeof(float)) {
          err = "dory2-ze: unexpected f32 size for: " + name;
          return false;
        }
        std::vector<float> tmp_f32(elems);
        std::ifstream ifs(p, std::ios::binary);
        if (!ifs.read(reinterpret_cast<char*>(tmp_f32.data()),
                      static_cast<std::streamsize>(elems * sizeof(float)))) {
          err = "dory2-ze: failed reading f32 matrix: " + p;
          return false;
        }
        std::vector<uint16_t> tmp_bf16(elems);
        for (size_t i = 0; i < elems; ++i) tmp_bf16[i] = f32_to_bf16_rne_host(tmp_f32[i]);
        dst.kind = MatrixKind::BF16;
        return upload_raw(tmp_bf16.data(), bf16_bytes, dst.data, err, &weights_vram_bytes_);
      }
      if (fallback_sf_.open() && fallback_sf_.has(name)) {
        const auto* e = fallback_sf_.find(name);
        if (e->dtype != "BF16" || e->byte_len != bf16_bytes) {
          err = "dory2-ze: fallback BF16 mismatch for: " + name;
          return false;
        }
        dst.kind = MatrixKind::BF16;
        return upload_raw(fallback_sf_.raw_ptr(*e), bf16_bytes, dst.data, err, &weights_vram_bytes_);
      }
      err = "dory2-ze: missing matrix in f32 dir: " + name;
      return false;
    }

    // GGUF mode: supports native FTQ2 (T1p5..T5p5), Q8_0 (unpacked to aligned SOA), BF16, Q6_K, F16, F32.
    const muse_exl3::MixAGgufTensor* tv = find_gguf_tensor(name);
    if (!tv || tv->data == nullptr || tv->n_bytes == 0u) {
      err = "dory2-ze: missing matrix in GGUF: " + name;
      return false;
    }

    if (tv->n_bytes >= 32u && tv->data[0] == 'F' && tv->data[1] == 'T' &&
        tv->data[2] == 'Q' && tv->data[3] == '2') {
      muse_fitq2::Fitq2TensorHeader hdr{};
      muse_fitq2::Fitq2BlobLayout lay{};
      if (!muse_fitq2::parse_fitq2_header(tv->data, tv->n_bytes, hdr, lay)) {
        err = "dory2-ze: malformed FTQ2 header in GGUF for: " + name;
        return false;
      }
      if (hdr.rows != expected_rows || hdr.cols != expected_cols) {
        err = "dory2-ze: FTQ2 shape mismatch for " + name;
        return false;
      }
      dst.kind = MatrixKind::FTQ2;
      dst.fitq2_code_id = hdr.code_id;
      dst.fitq2_centre = hdr.centre_f32;
      dst.fitq2_has_suh = (hdr.flags & muse_fitq2::kFitq2FlagHasSuhHad128) != 0u;
      if (!upload_raw(tv->data + lay.tiles_off, lay.tiles_bytes, dst.data, err, &weights_vram_bytes_) ||
          !upload_raw(tv->data + lay.scales_off, lay.scales_bytes, dst.scales, err, &weights_vram_bytes_)) {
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
        if (!upload_raw(suh_ptr, lay.suh_bytes, dst.suh, err, &weights_vram_bytes_)) {
          return false;
        }
      }
      return maybe_upload_gguf_helix_strand(name, expected_rows, expected_cols, dst, err);
    }

    if (tv->gguf_type == muse_exl3::kGgufTypeQ8_0) {
      if ((expected_cols & 31u) != 0u) {
        err = "dory2-ze: Q8_0 cols must be multiple of 32 for: " + name;
        return false;
      }
      const size_t nblk = static_cast<size_t>(expected_cols) / 32u;
      const size_t expect_bytes = static_cast<size_t>(expected_rows) * nblk * 34u;
      if (tv->n_bytes != expect_bytes) {
        err = "dory2-ze: Q8_0 byte size mismatch for: " + name;
        return false;
      }
      // Unpack packed 34B Q8_0 blocks into 32B-aligned SOA (W_qs + W_d FP16) for native Xe2 DPAS.s8!
      // Identical total byte footprint (32 + 2 = 34 B/block), 100% coalesced uint4 loads.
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
      if (!upload_raw(w_qs.data(), w_qs.size(), dst.data, err, &weights_vram_bytes_) ||
          !upload_raw(w_d.data(), w_d.size() * sizeof(uint16_t), dst.scales, err, &weights_vram_bytes_)) {
        return false;
      }
      return maybe_upload_gguf_helix_strand(name, expected_rows, expected_cols, dst, err);
    }

    if (tv->gguf_type == muse_exl3::kGgufTypeBF16) {
      const size_t expect_bytes = static_cast<size_t>(expected_rows) * expected_cols * 2u;
      if (tv->n_bytes != expect_bytes) {
        err = "dory2-ze: BF16 GGUF size mismatch for: " + name;
        return false;
      }
      dst.kind = MatrixKind::BF16;
      if (!upload_raw(tv->data, tv->n_bytes, dst.data, err, &weights_vram_bytes_)) return false;
      return maybe_upload_gguf_helix_strand(name, expected_rows, expected_cols, dst, err);
    }

    // Fallback: decode Q6_K / F32 / F16 to BF16.
    std::vector<float> tmp_f32;
    if (!load_host_tensor_f32(name, tmp_f32, nullptr, err)) return false;
    const size_t elems = static_cast<size_t>(expected_rows) * expected_cols;
    if (tmp_f32.size() != elems) {
      err = "dory2-ze: matrix element count mismatch for: " + name;
      return false;
    }
    std::vector<uint16_t> tmp_bf16(elems);
    for (size_t i = 0; i < elems; ++i) tmp_bf16[i] = f32_to_bf16_rne_host(tmp_f32[i]);
    dst.kind = MatrixKind::BF16;
    if (!upload_raw(tmp_bf16.data(), elems * 2u, dst.data, err, &weights_vram_bytes_)) return false;
    return maybe_upload_gguf_helix_strand(name, expected_rows, expected_cols, dst, err);
  }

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
                            catalyst_ze::ZeDeviceBuffer& dst) -> bool {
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
    return upload_matrix("model.state_update.proj.weight", 3072u, 3072u, state_update_proj_w_, err);
  }

  [[nodiscard]] bool upload_model_weights(std::string& err) {
    layers_.resize(52);
    const std::array<int32_t, 10> rec_states = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9};
    const std::array<int32_t, 4> out_states = {0, 2, 5, 9};

    auto precomp_layer_head = [&](const std::string& prefix, uint32_t out_dim,
                                  std::span<const int32_t> state_ids,
                                  catalyst_ze::ZeDeviceBuffer& dst) -> bool {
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

    return upload_matrix("lm_head.weight", static_cast<uint32_t>(cfg_.vocab_size), 3072u,
                         lm_head_, err);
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
      if (!alloc_dev_buf(pool_k_bytes, k_pool_, err, &kv_vram_bytes_) ||
          !alloc_dev_buf(pool_v_bytes, v_pool_, err, &kv_vram_bytes_) ||
          !alloc_dev_buf(kv_pool_.host_table_bytes(), d_page_table_, err, &kv_vram_bytes_)) {
        return false;
      }
      if (!rt_->copy_h2d(d_page_table_.ptr, kv_pool_.host_table_data(),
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
        if (!alloc_dev_buf(k_bytes_per_slot, sl.k_cache, err, &kv_vram_bytes_) ||
            !alloc_dev_buf(v_bytes_per_slot, sl.v_cache, err, &kv_vram_bytes_)) {
          return false;
        }
      }
      if (!alloc_dev_buf(gdp_s_bytes, sl.gdp_s, err, &gdp_vram_bytes_) ||
          !alloc_dev_buf(gdp_c_bytes, sl.gdp_conv, err, &gdp_vram_bytes_)) {
        return false;
      }
      if (!rt_->fill_zero_sync(sl.gdp_s.ptr, gdp_s_bytes, err) ||
          !rt_->fill_zero_sync(sl.gdp_conv.ptr, gdp_c_bytes, err)) {
        return false;
      }
    }

    const size_t C = static_cast<size_t>(opts_.max_chunk);
    const size_t vocab_bytes = static_cast<size_t>(cfg_.vocab_size) * sizeof(float);
    const size_t z3_gdp_s_bytes = static_cast<size_t>(kOutGdpCount) * kGdpSFloats * sizeof(float);
    const size_t z3_gdp_c_bytes = static_cast<size_t>(kOutGdpCount) * kGdpConvFloats * sizeof(float);

    auto dev_s = [&](size_t bytes, catalyst_ze::ZeDeviceBuffer& b) -> bool {
      return alloc_dev_buf(bytes, b, err, &scratch_vram_bytes_);
    };
    auto host_s = [&](size_t bytes, catalyst_ze::ZeDeviceBuffer& b) -> bool {
      return alloc_host_buf(bytes, b, err);
    };

    const size_t max_b = static_cast<size_t>(std::max<int32_t>(1, opts_.num_slots));
    const bool ok =
           dev_s(C * 3072u * 4u, d_hidden_) &&
           dev_s(C * 3072u * 4u, d_h_in_) &&
           dev_s(C * 3072u * 4u, d_state_) &&
           dev_s(C * 3072u * 4u, d_loop_input_) &&
           dev_s(C * 3072u * 4u, d_normed_) &&
           dev_s(C * 3072u * 4u, d_x_hat_) &&
           dev_s(C * 256u * 4u, d_adapter_) &&
           dev_s(C * 64u * sizeof(float), d_helix_mid_) &&
           dev_s(C * 3072u * 4u, d_mixer_out_) &&
           dev_s(C * 12288u * 4u, d_mlp_buf_) &&
           dev_s(C * 11264u * 4u, d_conv_raw_) &&
           dev_s(C * 11264u * 4u, d_conv_out_) &&
           dev_s(C * 512u * 4u, d_q_norm_) &&
           dev_s(C * 1536u * 4u, d_k_norm_) &&
           dev_s(C * 96u * 4u, d_a_raw_) &&
           dev_s(C * 288u * 4u, d_b_raw_) &&
           dev_s(C * 96u * 4u, d_decay_) &&
           dev_s(C * 288u * 4u, d_beta_) &&
           dev_s(C * 3072u * 4u, d_z_buf_) &&
           dev_s(C * 3072u * 4u, d_readout_) &&
           dev_s(C * 3072u * 4u, d_q_attn_) &&
           dev_s(C * 1024u * 4u, d_k_attn_) &&
           dev_s(C * 1024u * 4u, d_v_attn_) &&
           dev_s(C * 3072u * 4u, d_attn_out_) &&
           dev_s(C * 12288u * 2u, d_bf16_x_) &&
           dev_s(C * 12288u * 2u, d_bf16_x_lo_) &&
           dev_s(C * 12288u, d_q8_x_qs_) &&
           dev_s(C * (12288u / 32u) * 4u, d_q8_x_d_) &&
           dev_s(C * 12288u, d_fitq2_xq8_) &&
           dev_s(C * (12288u / 128u) * 8u, d_fitq2_xds_) &&
           dev_s(vocab_bytes, d_logits_dev_) &&
           dev_s(4096u, d_argmax_dev_) &&
           dev_s(3072u * 4u, d_s3_dev_) &&
           dev_s(3072u * 4u, d_z3_hidden_) &&
           dev_s(z3_gdp_s_bytes, d_z3_gdp_s_) &&
           dev_s(z3_gdp_c_bytes, d_z3_gdp_conv_) &&
           dev_s(z3_gdp_s_bytes, d_z3_gdp_s_post_) &&
           dev_s(z3_gdp_c_bytes, d_z3_gdp_conv_post_) &&
           dev_s(C * kv_k_row_bytes(), d_z3_kv_k_post_) &&
           dev_s(C * kv_v_row_bytes(), d_z3_kv_v_post_) &&
           dev_s(kMaxBatchOpts * sizeof(int32_t), d_opt_ids_dev_) &&
           dev_s(kMaxBatchOpts * sizeof(int32_t), d_opt_row_ids_dev_) &&
           dev_s(kMaxBatchOpts * sizeof(float), d_z4_opt_logits_dev_) &&
           dev_s(kMaxOptionIds * sizeof(float), d_z3_opt_logits_dev_) &&
           dev_s(vocab_bytes, d_z3_full_logits_dev_) &&
           dev_s(max_b * sizeof(uint64_t), d_slot_gdp_s_ptrs_dev_) &&
           dev_s(max_b * sizeof(uint64_t), d_slot_gdp_conv_ptrs_dev_) &&
           dev_s(max_b * sizeof(uint64_t), d_slot_kv_k_ptrs_dev_) &&
           dev_s(max_b * sizeof(uint64_t), d_slot_kv_v_ptrs_dev_) &&
           dev_s(max_b * sizeof(int32_t), d_batch_slots_dev_) &&
           dev_s(max_b * sizeof(uint32_t), d_batch_pos_dev_) &&
           dev_s(max_b * sizeof(int32_t), d_batch_row_idx_dev_) &&
           dev_s(max_b * 3072u * sizeof(float), d_batch_s3_dev_) &&
           dev_s(max_b * 3072u * sizeof(float), d_batch_s4_dev_) &&
           dev_s(max_b * 3072u * sizeof(float), d_batch_h_final_dev_) &&
           host_s(C * 3072u * 4u, d_emb_stage_) &&
           host_s(vocab_bytes, d_logits_stage_) &&
           host_s(4096u, d_argmax_stage_) &&
           host_s(3072u * 4u, d_s3_last_stage_) &&
           host_s(3072u * 4u, d_s4_last_stage_) &&
           host_s(3072u * 4u, d_h_final_stage_) &&
           host_s(kMaxBatchOpts * sizeof(int32_t), d_opt_ids_stage_) &&
           host_s(kMaxBatchOpts * sizeof(int32_t), d_opt_row_ids_stage_) &&
           host_s(kMaxBatchOpts * sizeof(float), d_z4_opt_logits_stage_) &&
           host_s(kMaxOptionIds * sizeof(float), d_z3_opt_logits_stage_) &&
           host_s(vocab_bytes, d_z3_full_logits_stage_) &&
           host_s(max_b * sizeof(int32_t), d_batch_slots_stage_) &&
           host_s(max_b * sizeof(uint32_t), d_batch_pos_stage_) &&
           host_s(max_b * sizeof(int32_t), d_batch_row_idx_stage_) &&
           host_s(max_b * 3072u * sizeof(float), d_batch_s3_stage_) &&
           host_s(max_b * 3072u * sizeof(float), d_batch_s4_stage_) &&
           host_s(max_b * 3072u * sizeof(float), d_batch_h_final_stage_);
    if (!ok) return false;
    const size_t t5p5_scratch_bytes =
        (k_unpack_t5p5_i8_ != nullptr && k_gemm_i8_dpas_ != nullptr)
            ? max_t5p5_scratch_bytes()
            : 0u;
    if (t5p5_scratch_bytes > 0u) {
      if (!dev_s(t5p5_scratch_bytes, d_t5p5_w_i8_)) {
        return false;
      }
    }
    std::vector<uint64_t> ps(slots_.size()), pc(slots_.size()), pk(slots_.size()), pv(slots_.size());
    for (size_t s = 0; s < slots_.size(); ++s) {
      ps[s] = slots_[s].gdp_s.va();
      pc[s] = slots_[s].gdp_conv.va();
      pk[s] = use_elastic_kv() ? k_pool_.va() : slots_[s].k_cache.va();
      pv[s] = use_elastic_kv() ? v_pool_.va() : slots_[s].v_cache.va();
    }
    return rt_->copy_h2d(d_slot_gdp_s_ptrs_dev_.ptr, ps.data(), ps.size() * sizeof(uint64_t), err) &&
           rt_->copy_h2d(d_slot_gdp_conv_ptrs_dev_.ptr, pc.data(), pc.size() * sizeof(uint64_t), err) &&
           rt_->copy_h2d(d_slot_kv_k_ptrs_dev_.ptr, pk.data(), pk.size() * sizeof(uint64_t), err) &&
           rt_->copy_h2d(d_slot_kv_v_ptrs_dev_.ptr, pv.data(), pv.size() * sizeof(uint64_t), err);
  }

  [[nodiscard]] static bool same_fitq2_suh(
      const ZeDeviceMatrix& a, const ZeDeviceMatrix& b) noexcept {
    return a.kind == MatrixKind::FTQ2 && b.kind == MatrixKind::FTQ2 &&
           a.cols == b.cols && a.fitq2_has_suh == b.fitq2_has_suh &&
           a.fitq2_suh_hash == b.fitq2_suh_hash &&
           a.fitq2_suh_host == b.fitq2_suh_host;
  }

  [[nodiscard]] bool can_fast_gather_options() const noexcept {
    return (lm_head_.kind == MatrixKind::BF16 || lm_head_.kind == MatrixKind::Q8_0) &&
           lm_head_.helix_rank == 0u;
  }

  [[nodiscard]] bool launch_option_logits(
      uint64_t h_va,
      uint32_t n_opts,
      uint64_t out_opt_dev_va,
      void* out_opt_stage_ptr,
      uint64_t fallback_full_dev_va,
      void* fallback_full_stage_ptr,
      std::string& err) {
    const uint32_t cols = 3072u;
    const uint32_t vocab = static_cast<uint32_t>(cfg_.vocab_size);
    if (can_fast_gather_options() && lm_head_.kind == MatrixKind::BF16) {
      if (!enqueue_kernel(
              k_lm_head_gather_bf16_, (n_opts + 7u) / 8u, 1u, 1u, 128u, 1u, 1u, err,
              ZePtr{lm_head_.data.va()}, ZePtr{d_opt_ids_dev_.va()}, ZePtr{h_va},
              ZePtr{out_opt_dev_va}, n_opts, cols, vocab)) {
        return false;
      }
      return enqueue_memcpy(
          out_opt_stage_ptr, reinterpret_cast<const void*>(static_cast<uintptr_t>(out_opt_dev_va)),
          static_cast<size_t>(n_opts) * sizeof(float), err);
    }
    if (can_fast_gather_options() && lm_head_.kind == MatrixKind::Q8_0) {
      if (!enqueue_kernel(
              k_quant_x_q8_1_, ((cols >> 5u) + 7u) / 8u, 1u, 1u, 128u, 1u, 1u, err,
              ZePtr{h_va}, ZePtr{d_q8_x_qs_.va()}, ZePtr{d_q8_x_d_.va()}, 1u, cols) ||
          !enqueue_kernel(
              k_lm_head_gather_q8_0_, (n_opts + 7u) / 8u, 1u, 1u, 128u, 1u, 1u, err,
              ZePtr{lm_head_.data.va()}, ZePtr{lm_head_.scales.va()}, ZePtr{d_opt_ids_dev_.va()},
              ZePtr{d_q8_x_qs_.va()}, ZePtr{d_q8_x_d_.va()}, ZePtr{out_opt_dev_va},
              n_opts, cols, vocab)) {
        return false;
      }
      return enqueue_memcpy(
          out_opt_stage_ptr, reinterpret_cast<const void*>(static_cast<uintptr_t>(out_opt_dev_va)),
          static_cast<size_t>(n_opts) * sizeof(float), err);
    }
    if (!launch_linear(lm_head_, h_va, 0ull, fallback_full_dev_va, 1u, 0u, 0u, 0u, err)) {
      return false;
    }
    return enqueue_memcpy(
        fallback_full_stage_ptr,
        reinterpret_cast<const void*>(static_cast<uintptr_t>(fallback_full_dev_va)),
        static_cast<size_t>(vocab) * sizeof(float), err);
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
    if (total_opts == 0u) {
      return flush_burst(true, err);
    }
    if (can_fast_gather_options() && total_opts <= kMaxBatchOpts) {
      auto* tok_dst = reinterpret_cast<int32_t*>(d_opt_ids_stage_.ptr);
      auto* row_dst = reinterpret_cast<int32_t*>(d_opt_row_ids_stage_.ptr);
      uint32_t cur = 0u;
      for (const auto& ps : slices) {
        if (!ps.is_final) continue;
        const auto opts = get_opts(ps.item_idx);
        const int32_t row = static_cast<int32_t>(ps.tok_off + ps.tok_len - 1u);
        for (int32_t tok : opts) {
          tok_dst[cur] = tok;
          row_dst[cur] = row;
          ++cur;
        }
      }
      if (!enqueue_memcpy(d_opt_ids_dev_.ptr, d_opt_ids_stage_.ptr, total_opts * sizeof(int32_t), err) ||
          !enqueue_memcpy(d_opt_row_ids_dev_.ptr, d_opt_row_ids_stage_.ptr, total_opts * sizeof(int32_t), err)) {
        return false;
      }
      const uint32_t cols = 3072u;
      const uint32_t vocab = static_cast<uint32_t>(cfg_.vocab_size);
      if (lm_head_.kind == MatrixKind::BF16) {
        if (!enqueue_kernel(k_lm_head_gather_bf16_packed_, (total_opts + 7u) / 8u, 1u, 1u,
                            128u, 1u, 1u, err,
                            ZePtr{lm_head_.data.va()}, ZePtr{d_opt_ids_dev_.va()},
                            ZePtr{d_opt_row_ids_dev_.va()}, ZePtr{d_hidden_.va()},
                            ZePtr{d_z4_opt_logits_dev_.va()}, total_opts, cols, vocab)) {
          return false;
        }
      } else {
        if (!enqueue_kernel(k_quant_x_q8_1_, ((cols >> 5u) + 7u) / 8u, total_tok, 1u,
                            128u, 1u, 1u, err,
                            ZePtr{d_hidden_.va()}, ZePtr{d_q8_x_qs_.va()},
                            ZePtr{d_q8_x_d_.va()}, total_tok, cols) ||
            !enqueue_kernel(k_lm_head_gather_q8_0_packed_, (total_opts + 7u) / 8u, 1u, 1u,
                            128u, 1u, 1u, err,
                            ZePtr{lm_head_.data.va()}, ZePtr{lm_head_.scales.va()},
                            ZePtr{d_opt_ids_dev_.va()}, ZePtr{d_opt_row_ids_dev_.va()},
                            ZePtr{d_q8_x_qs_.va()}, ZePtr{d_q8_x_d_.va()},
                            ZePtr{d_z4_opt_logits_dev_.va()}, total_opts, cols, vocab)) {
          return false;
        }
      }
      if (!enqueue_memcpy(d_z4_opt_logits_stage_.ptr, d_z4_opt_logits_dev_.ptr,
                          static_cast<size_t>(total_opts) * sizeof(float), err) ||
          !flush_burst(true, err)) {
        return false;
      }
      const auto* z4 = reinterpret_cast<const float*>(d_z4_opt_logits_stage_.ptr);
      cur = 0u;
      for (const auto& ps : slices) {
        if (!ps.is_final) continue;
        const size_t n = get_opts(ps.item_idx).size();
        out_telemetry[ps.item_idx].z4_options.assign(z4 + cur, z4 + cur + n);
        cur += static_cast<uint32_t>(n);
      }
      return true;
    }

    for (const auto& ps : slices) {
      if (!ps.is_final) continue;
      const auto opts = get_opts(ps.item_idx);
      if (opts.empty()) continue;
      const uint32_t n_opts = static_cast<uint32_t>(opts.size());
      const uint64_t h_va =
          d_hidden_.va() + static_cast<size_t>(ps.tok_off + ps.tok_len - 1u) * 3072u * sizeof(float);
      if (!flush_burst(true, err)) return false;
      std::memcpy(d_opt_ids_stage_.ptr, opts.data(), n_opts * sizeof(int32_t));
      if (!enqueue_memcpy(d_opt_ids_dev_.ptr, d_opt_ids_stage_.ptr, n_opts * sizeof(int32_t), err) ||
          !launch_option_logits(h_va, n_opts, d_z4_opt_logits_dev_.va(), d_z4_opt_logits_stage_.ptr,
                                d_logits_dev_.va(), d_logits_stage_.ptr, err) ||
          !flush_burst(true, err)) {
        return false;
      }
      auto& dst = out_telemetry[ps.item_idx].z4_options;
      dst.resize(n_opts);
      if (can_fast_gather_options()) {
        const auto* z4 = reinterpret_cast<const float*>(d_z4_opt_logits_stage_.ptr);
        for (uint32_t i = 0; i < n_opts; ++i) dst[i] = z4[i];
      } else {
        const auto* full = reinterpret_cast<const float*>(d_logits_stage_.ptr);
        for (uint32_t i = 0; i < n_opts; ++i) {
          const int32_t tok = opts[i];
          dst[i] = (tok >= 0 && tok < cfg_.vocab_size) ? full[tok] : -1e30f;
        }
      }
    }
    return true;
  }

  [[nodiscard]] size_t max_t5p5_scratch_bytes() const noexcept {
    constexpr size_t kMaxScratch = 12288ull * 3072ull;  // 36 MiB (Dory2 MLP up/down)
    size_t best = 0u;
    auto consider = [&](const ZeDeviceMatrix& m) {
      if (m.valid() && m.kind == MatrixKind::FTQ2 && m.fitq2_code_id == 5u) {
        const size_t sz = static_cast<size_t>(m.rows) * static_cast<size_t>(m.cols);
        if (sz <= kMaxScratch && sz > best) best = sz;
      }
    };
    for (const auto& lw : layers_) {
      consider(lw.q_proj);
      consider(lw.k_proj);
      consider(lw.v_proj);
      consider(lw.o_proj);
      consider(lw.z_proj);
      consider(lw.a_proj);
      consider(lw.b_proj);
      consider(lw.up_proj);
      consider(lw.down_proj);
      consider(lw.cond_down_proj);
      consider(lw.cond_up_proj);
    }
    consider(state_update_proj_w_);
    consider(lm_head_);
    return best;
  }

  [[nodiscard]] bool launch_fitq2_prepped(
      const ZeDeviceMatrix& mat,
      uint64_t bias_va,
      uint64_t y_va,
      uint32_t M,
      uint32_t out_stride,
      uint32_t col_offset,
      uint32_t add_mode,
      std::string& err) {
    const uint32_t cid = mat.fitq2_code_id;
    const float centre = mat.fitq2_centre;
    if (M >= 48u && cid == 5u &&
        k_unpack_t5p5_i8_ != nullptr && k_gemm_i8_dpas_ != nullptr &&
        d_t5p5_w_i8_.valid() &&
        static_cast<size_t>(mat.rows) * static_cast<size_t>(mat.cols) <= d_t5p5_w_i8_.size) {
      const uint32_t tiles_r = mat.rows >> 4u;
      const uint32_t n_ksup = mat.cols >> 7u;
      if (!enqueue_kernel(
              k_unpack_t5p5_i8_, (n_ksup + 7u) / 8u, tiles_r, 1u,
              128u, 1u, 1u, err,
              ZePtr{mat.data.va()}, ZePtr{d_t5p5_w_i8_.va()},
              tiles_r, mat.cols)) {
        return false;
      }
      return enqueue_kernel(
          k_gemm_i8_dpas_, (mat.rows + 63u) / 64u, (M + 63u) / 64u, 1u,
          256u, 1u, 1u, err,
          ZePtr{d_t5p5_w_i8_.va()}, ZePtr{mat.scales.va()},
          ZePtr{d_fitq2_xq8_.va()}, ZePtr{d_fitq2_xds_.va()},
          ZePtr{bias_va}, ZePtr{y_va},
          mat.rows, mat.cols, M, out_stride, col_offset, add_mode);
    }
    if (M >= 2u && M <= 8u && cid == 5u && bias_va == 0ull && add_mode == 0u &&
        k_gemv_fitq2_t5p5_mr8_quad_ != nullptr) {
      const uint32_t tgs = (mat.rows + 31u) / 32u;
      return enqueue_kernel(
          k_gemv_fitq2_t5p5_mr8_quad_, tgs, 1u, 1u, 128u, 1u, 1u, err,
          ZePtr{mat.data.va()}, ZePtr{mat.scales.va()}, ZePtr{y_va}, mat.rows, out_stride, col_offset,
          ZePtr{0ull}, ZePtr{0ull}, ZePtr{0ull}, uint32_t{0}, uint32_t{0}, uint32_t{0},
          ZePtr{0ull}, ZePtr{0ull}, ZePtr{0ull}, uint32_t{0}, uint32_t{0}, uint32_t{0},
          ZePtr{0ull}, ZePtr{0ull}, ZePtr{0ull}, uint32_t{0}, uint32_t{0}, uint32_t{0},
          tgs, tgs, tgs, ZePtr{d_fitq2_xq8_.va()}, ZePtr{d_fitq2_xds_.va()}, uint32_t{1u}, mat.cols, M);
    }
    if (M >= 2u) {
      if (cid == 5u) {
        return enqueue_kernel(
            k_gemm_fitq2_t5p5_dpas_, (mat.rows + 63u) / 64u, (M + 31u) / 32u, 1u,
            256u, 1u, 1u, err,
            ZePtr{mat.data.va()}, ZePtr{mat.scales.va()},
            ZePtr{d_fitq2_xq8_.va()}, ZePtr{d_fitq2_xds_.va()},
            ZePtr{bias_va}, ZePtr{y_va},
            mat.rows, mat.cols, M, out_stride, col_offset, add_mode);
      }
      return enqueue_kernel(
          k_gemm_fitq2_gen_dpas_, (mat.rows + 63u) / 64u, (M + 31u) / 32u, 1u,
          256u, 1u, 1u, err,
          ZePtr{mat.data.va()}, ZePtr{mat.scales.va()},
          ZePtr{d_fitq2_xq8_.va()}, ZePtr{d_fitq2_xds_.va()},
          ZePtr{bias_va}, ZePtr{y_va},
          mat.rows, mat.cols, M, out_stride, col_offset, cid, centre, add_mode);
    }
    if (cid == 5u) {
      return enqueue_kernel(
          k_gemv_fitq2_t5p5_, ((mat.rows >> 4u) + 1u) / 2u, M, 1u,
          128u, 1u, 1u, err,
          ZePtr{mat.data.va()}, ZePtr{mat.scales.va()},
          ZePtr{d_fitq2_xq8_.va()}, ZePtr{d_fitq2_xds_.va()},
          ZePtr{bias_va}, ZePtr{y_va},
          mat.rows, mat.cols, M, out_stride, col_offset, add_mode);
    }
    return enqueue_kernel(
        k_gemv_fitq2_gen_, mat.rows >> 4u, M, 1u,
        128u, 1u, 1u, err,
        ZePtr{mat.data.va()}, ZePtr{mat.scales.va()},
        ZePtr{d_fitq2_xq8_.va()}, ZePtr{d_fitq2_xds_.va()},
        ZePtr{bias_va}, ZePtr{y_va},
        mat.rows, mat.cols, M, out_stride, col_offset, cid, centre, add_mode);
  }

  [[nodiscard]] bool launch_bf16_linear(
      uint64_t w_va,
      uint32_t rows,
      uint32_t cols,
      uint64_t x_va,
      uint64_t bias_va,
      uint64_t y_va,
      uint32_t M,
      uint32_t out_stride,
      uint32_t col_offset,
      uint32_t add_mode,
      std::string& err) {
    if (M == 1u) {
      return enqueue_kernel(
          k_gemv_bf16_, (rows + 15u) / 16u, M, 1u, 128u, 1u, 1u, err,
          ZePtr{w_va}, ZePtr{x_va}, ZePtr{bias_va}, ZePtr{y_va},
          rows, cols, M, out_stride, col_offset, add_mode);
    }
    const uint32_t n_el = M * cols;
    if (!enqueue_kernel(k_f32_to_bf16_, (n_el + 255u) / 256u, 1u, 1u, 256u, 1u, 1u, err,
                        ZePtr{x_va}, ZePtr{d_bf16_x_.va()}, ZePtr{d_bf16_x_lo_.va()}, n_el)) {
      return false;
    }
    return enqueue_kernel(
        k_gemm_bf16_dpas_, (rows + 63u) / 64u, (M + 63u) / 64u, 1u,
        256u, 1u, 1u, err,
        ZePtr{w_va}, ZePtr{d_bf16_x_.va()}, ZePtr{d_bf16_x_lo_.va()},
        ZePtr{bias_va}, ZePtr{y_va},
        M, rows, cols, out_stride, col_offset, add_mode);
  }

  [[nodiscard]] bool launch_linear(
      const ZeDeviceMatrix& mat,
      uint64_t x_va,
      uint64_t bias_va,
      uint64_t y_va,
      uint32_t M,
      uint32_t out_stride,
      uint32_t col_offset,
      uint32_t add_mode,
      std::string& err,
      bool skip_prep_x = false) {
    if (mat.kind == MatrixKind::BF16) {
      if (!launch_bf16_linear(mat.data.va(), mat.rows, mat.cols, x_va, bias_va, y_va,
                              M, out_stride, col_offset, add_mode, err)) {
        return false;
      }
    } else if (mat.kind == MatrixKind::Q8_0) {
      if (!skip_prep_x) {
        if (!enqueue_kernel(k_quant_x_q8_1_, ((mat.cols >> 5u) + 7u) / 8u, M, 1u,
                            128u, 1u, 1u, err,
                            ZePtr{x_va}, ZePtr{d_q8_x_qs_.va()}, ZePtr{d_q8_x_d_.va()},
                            M, mat.cols)) {
          return false;
        }
      }
      if (M >= 2u && M <= 8u && k_gemv_q8_0_soa_mr8_ != nullptr) {
        if (!enqueue_kernel(
                k_gemv_q8_0_soa_mr8_, (mat.rows + 15u) / 16u, 1u, 1u,
                128u, 1u, 1u, err,
                ZePtr{mat.data.va()}, ZePtr{mat.scales.va()},
                ZePtr{d_q8_x_qs_.va()}, ZePtr{d_q8_x_d_.va()},
                ZePtr{bias_va}, ZePtr{y_va},
                mat.rows, mat.cols, M, out_stride, col_offset, add_mode)) {
          return false;
        }
      } else if (M > 8u) {
        if (!enqueue_kernel(
                k_gemm_q8_0_dpas_, (mat.rows + 63u) / 64u, (M + 63u) / 64u, 1u,
                256u, 1u, 1u, err,
                ZePtr{mat.data.va()}, ZePtr{mat.scales.va()},
                ZePtr{d_q8_x_qs_.va()}, ZePtr{d_q8_x_d_.va()},
                ZePtr{bias_va}, ZePtr{y_va},
                M, mat.rows, mat.cols, out_stride, col_offset, add_mode)) {
          return false;
        }
      } else {
        if (!enqueue_kernel(
                k_gemv_q8_0_soa_, (mat.rows + 15u) / 16u, M, 1u,
                128u, 1u, 1u, err,
                ZePtr{mat.data.va()}, ZePtr{mat.scales.va()},
                ZePtr{d_q8_x_qs_.va()}, ZePtr{d_q8_x_d_.va()},
                ZePtr{bias_va}, ZePtr{y_va},
                mat.rows, mat.cols, M, out_stride, col_offset, add_mode)) {
          return false;
        }
      }
    } else {
      if (!skip_prep_x) {
        const uint64_t suh_va = mat.fitq2_has_suh ? mat.suh.va() : 0ull;
        if (!enqueue_kernel(k_fitq2_prep_x_, ((mat.cols >> 7u) + 7u) / 8u, M, 1u,
                            128u, 1u, 1u, err,
                            ZePtr{x_va}, ZePtr{suh_va},
                            ZePtr{d_fitq2_xq8_.va()}, ZePtr{d_fitq2_xds_.va()},
                            M, mat.cols, mat.cols)) {
          return false;
        }
      }
      if (!launch_fitq2_prepped(mat, bias_va, y_va, M, out_stride, col_offset, add_mode, err)) {
        return false;
      }
    }

    if (mat.helix_rank > 0u) {
      if (!launch_bf16_linear(mat.helix_v.va(), mat.helix_rank, mat.cols,
                              x_va, 0ull, d_helix_mid_.va(),
                              M, /*out_stride=*/0u, /*col_offset=*/0u, /*add_mode=*/0u, err)) {
        return false;
      }
      if (!launch_bf16_linear(mat.helix_u.va(), mat.rows, mat.helix_rank,
                              d_helix_mid_.va(), 0ull, y_va,
                              M, out_stride, col_offset, /*add_mode=*/1u, err)) {
        return false;
      }
    }
    return true;
  }

  [[nodiscard]] bool record_hessian(
      std::map<std::string, HessianSpace>& spaces,
      const std::string& key,
      uint64_t x_va,
      uint32_t M,
      uint32_t K,
      std::string& err,
      double weight = 1.0) {
    if (!ensure_hessian_buffers(err)) return false;
    auto& sp = spaces[key];
    if (sp.K == 0u) {
      sp.K = K;
      sp.diag.assign(K, 0.0);
      sp.blk128.assign(static_cast<size_t>(K / 128u) * 128u * 128u, 0.0);
    }
    const size_t blk_elems = static_cast<size_t>(K / 128u) * 128u * 128u;
    if (!enqueue_kernel(k_gram_diag_, (K + 255u) / 256u, 1u, 1u, 256u, 1u, 1u, err,
                        ZePtr{x_va}, ZePtr{d_gram_diag_dev_.va()}, M, K) ||
        !enqueue_kernel(k_gram_blk128_, K / 128u, 128u, 1u, 128u, 1u, 1u, err,
                        ZePtr{x_va}, ZePtr{d_gram_blk128_dev_.va()}, M, K) ||
        !enqueue_memcpy(d_gram_diag_stage_.ptr, d_gram_diag_dev_.ptr,
                        static_cast<size_t>(K) * sizeof(float), err) ||
        !enqueue_memcpy(d_gram_blk128_stage_.ptr, d_gram_blk128_dev_.ptr,
                        blk_elems * sizeof(float), err) ||
        !flush_burst(true, err)) {
      return false;
    }
    const auto* tmp_d = reinterpret_cast<const float*>(d_gram_diag_stage_.ptr);
    const auto* tmp_b = reinterpret_cast<const float*>(d_gram_blk128_stage_.ptr);
    for (uint32_t i = 0; i < K; ++i) sp.diag[i] += weight * static_cast<double>(tmp_d[i]);
    for (size_t i = 0; i < sp.blk128.size(); ++i) sp.blk128[i] += weight * static_cast<double>(tmp_b[i]);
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
      uint64_t x_io_va,
      std::map<std::string, HessianSpace>* hessians,
      double hessian_weight,
      std::string& err,
      bool skip_pre_norm = false,
      int32_t fuse_next_layer_idx = -1,
      bool use_batched_m1_state = false) {
    const auto& lw = layers_[static_cast<size_t>(layer_idx)];
    const uint32_t D = 3072u;
    const float eps = static_cast<float>(cfg_.rms_norm_eps);

    uint64_t mixer_in_va = d_normed_.va();
    uint64_t gate_va = 0ull;
    if (lw.conditioned) {
      const size_t off_d = static_cast<size_t>(cond_slot_idx) * D * sizeof(float);
      const size_t off_r = static_cast<size_t>(cond_slot_idx) * 256u * sizeof(float);
      const uint64_t gamma_va = lw.cond_gamma.va() + off_d;
      const uint64_t beta_va = lw.cond_beta.va() + off_d;
      gate_va = lw.cond_gate.va() + off_d;
      const uint64_t ag_va = lw.cond_adapter_gate.va() + off_r;

      if (!skip_pre_norm) {
        if (!enqueue_kernel(k_rmsnorm_affine_mod_, T, 1u, 1u, 256u, 1u, 1u, err,
                            ZePtr{x_io_va}, ZePtr{lw.norm_w.va()}, ZePtr{gamma_va}, ZePtr{beta_va},
                            ZePtr{d_x_hat_.va()}, T, D, eps)) {
          return false;
        }
      }
      if (hessians) {
        const std::string key = "model.layers." + std::to_string(layer_idx) + ".cond_in";
        if (!record_hessian(*hessians, key, d_x_hat_.va(), T, D, err, hessian_weight)) return false;
      }
      if (!launch_linear(lw.cond_down_proj, d_x_hat_.va(), 0ull, d_adapter_.va(),
                         T, 0u, 0u, 0u, err)) {
        return false;
      }
      if (hessians == nullptr && T == 1u &&
          lw.cond_up_proj.kind == MatrixKind::BF16 && lw.cond_up_proj.helix_rank == 0u) {
        if (!enqueue_kernel(k_adapter_scale_up_bf16_, (D + 15u) / 16u, 1u, 1u, 128u, 1u, 1u, err,
                            ZePtr{lw.cond_up_proj.data.va()}, ZePtr{d_adapter_.va()},
                            ZePtr{ag_va}, ZePtr{d_x_hat_.va()}, D, 256u, 1u)) {
          return false;
        }
      } else {
        const uint32_t rank = 256u;
        if (!enqueue_kernel(k_adapter_scale_, (T * rank + 255u) / 256u, 1u, 1u, 256u, 1u, 1u, err,
                            ZePtr{d_adapter_.va()}, ZePtr{ag_va}, T, rank)) {
          return false;
        }
        if (hessians) {
          const std::string key = "model.layers." + std::to_string(layer_idx) + ".cond_mid";
          if (!record_hessian(*hessians, key, d_adapter_.va(), T, 256u, err, hessian_weight)) return false;
        }
        if (!launch_linear(lw.cond_up_proj, d_adapter_.va(), 0ull, d_x_hat_.va(),
                           T, 0u, 0u, /*add_mode=*/1u, err)) {
          return false;
        }
      }
      mixer_in_va = d_x_hat_.va();
    } else if (!skip_pre_norm) {
      if (!enqueue_kernel(k_rmsnorm_, T, 1u, 1u, 256u, 1u, 1u, err,
                          ZePtr{x_io_va}, ZePtr{lw.norm_w.va()}, ZePtr{d_normed_.va()}, T, D, eps)) {
        return false;
      }
    }

    if (hessians) {
      const std::string key = "model.layers." + std::to_string(layer_idx) + ".in_x";
      if (!record_hessian(*hessians, key, mixer_in_va, T, D, err, hessian_weight)) return false;
    }

    const ZeDeviceMatrix* prepped_ftq2 = nullptr;
    bool prepped_q8 = false;
    auto launch_shared_in = [&](const ZeDeviceMatrix& mat, uint64_t y_va,
                                uint32_t out_stride, uint32_t col_offset) -> bool {
      bool reuse = false;
      if (mat.kind == MatrixKind::FTQ2) {
        reuse = (prepped_ftq2 != nullptr && same_fitq2_suh(*prepped_ftq2, mat));
      } else if (mat.kind == MatrixKind::Q8_0) {
        reuse = prepped_q8;
      }
      if (!launch_linear(mat, mixer_in_va, 0ull, y_va, T, out_stride, col_offset, 0u, err, reuse)) {
        return false;
      }
      if (mat.kind == MatrixKind::FTQ2 && !reuse) prepped_ftq2 = &mat;
      if (mat.kind == MatrixKind::Q8_0) prepped_q8 = true;
      return true;
    };

    auto try_t5p5_quad = [&](std::span<const ZeSharedProj> sp, bool& handled) -> bool {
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
        const uint64_t suh_va = m0.fitq2_has_suh ? m0.suh.va() : 0ull;
        if (!enqueue_kernel(k_fitq2_prep_x_, ((m0.cols >> 7u) + 7u) / 8u, T, 1u,
                            128u, 1u, 1u, err,
                            ZePtr{mixer_in_va}, ZePtr{suh_va},
                            ZePtr{d_fitq2_xq8_.va()}, ZePtr{d_fitq2_xds_.va()},
                            T, m0.cols, m0.cols)) {
          return false;
        }
        prepped_ftq2 = &m0;
      }
      ZeSharedProj p[4]{};
      uint32_t pref[5]{0u, 0u, 0u, 0u, 0u};
      for (size_t i = 0u; i < 4u; ++i) {
        if (i < sp.size()) {
          p[i] = sp[i];
          pref[i + 1u] = pref[i] + ((sp[i].mat->rows + 31u) / 32u);
        } else {
          p[i] = sp[0];
          pref[i + 1u] = pref[i];
        }
      }
      if (!enqueue_kernel(k_gemv_fitq2_t5p5_mr8_quad_, pref[sp.size()], (T + 7u) / 8u, 1u, 128u, 1u, 1u, err,
                          ZePtr{p[0].mat->data.va()}, ZePtr{p[0].mat->scales.va()}, ZePtr{p[0].y_va}, p[0].mat->rows, p[0].out_stride, p[0].col_offset,
                          ZePtr{p[1].mat->data.va()}, ZePtr{p[1].mat->scales.va()}, ZePtr{p[1].y_va}, p[1].mat->rows, p[1].out_stride, p[1].col_offset,
                          ZePtr{p[2].mat->data.va()}, ZePtr{p[2].mat->scales.va()}, ZePtr{p[2].y_va}, p[2].mat->rows, p[2].out_stride, p[2].col_offset,
                          ZePtr{p[3].mat->data.va()}, ZePtr{p[3].mat->scales.va()}, ZePtr{p[3].y_va}, p[3].mat->rows, p[3].out_stride, p[3].col_offset,
                          pref[1], pref[2], pref[3], ZePtr{d_fitq2_xq8_.va()}, ZePtr{d_fitq2_xds_.va()},
                          static_cast<uint32_t>(sp.size()), m0.cols, T)) {
        return false;
      }
      handled = true;
      return true;
    };

    if (lw.kind == LayerKind::Gdp) {
      const std::array<ZeSharedProj, 4> gdp_q = {{
          {&lw.v_proj, d_conv_raw_.va(), 11264u, 0u},
          {&lw.k_proj, d_conv_raw_.va(), 11264u, 9216u},
          {&lw.q_proj, d_conv_raw_.va(), 11264u, 10752u},
          {&lw.z_proj, d_z_buf_.va(), 0u, 0u},
      }};
      bool quad_done = false;
      if (!try_t5p5_quad(gdp_q, quad_done)) return false;
      if (!quad_done) {
        if (!launch_shared_in(lw.v_proj, d_conv_raw_.va(), 11264u, 0u) ||
            !launch_shared_in(lw.k_proj, d_conv_raw_.va(), 11264u, 9216u) ||
            !launch_shared_in(lw.q_proj, d_conv_raw_.va(), 11264u, 10752u) ||
            !launch_shared_in(lw.z_proj, d_z_buf_.va(), 0u, 0u)) {
          return false;
        }
      }
      if (T <= 256u && k_gemv_bf16_mr8_pair_ != nullptr &&
          lw.a_proj.kind == MatrixKind::BF16 && lw.b_proj.kind == MatrixKind::BF16 &&
          lw.a_proj.helix_rank == 0u && lw.b_proj.helix_rank == 0u &&
          (lw.a_proj.rows + lw.b_proj.rows) <= 512u && (lw.a_proj.cols & 7u) == 0u) {
        const uint32_t tot_r = lw.a_proj.rows + lw.b_proj.rows;
        if (!enqueue_kernel(k_gemv_bf16_mr8_pair_, (tot_r + 7u) / 8u, (T + 7u) / 8u, 1u, 128u, 1u, 1u, err,
                            ZePtr{lw.a_proj.data.va()}, ZePtr{lw.b_proj.data.va()},
                            ZePtr{d_a_raw_.va()}, ZePtr{d_b_raw_.va()}, ZePtr{mixer_in_va},
                            lw.a_proj.rows, lw.b_proj.rows, lw.a_proj.cols, T)) {
          return false;
        }
      } else {
        if (!launch_shared_in(lw.a_proj, d_a_raw_.va(), 0u, 0u) ||
            !launch_shared_in(lw.b_proj, d_b_raw_.va(), 0u, 0u)) {
          return false;
        }
      }

      const int32_t vgdp = virtual_gdp_slot(layer_idx, depth);
      if (T == 1u && use_batched_m1_state) {
        if (!enqueue_kernel(k_gdp_step_m1_fused_, 8u, 1u, 1u, 256u, 1u, 1u, err,
                            ZePtr{d_conv_raw_.va()}, ZePtr{lw.conv_w.va()},
                            ZePtr{d_a_raw_.va()}, ZePtr{d_b_raw_.va()},
                            ZePtr{lw.a_log.va()}, ZePtr{lw.dt_bias.va()},
                            ZePtr{d_z_buf_.va()}, ZePtr{lw.gdp_norm_w.va()},
                            ZePtr{d_slot_gdp_s_ptrs_dev_.va()},
                            ZePtr{d_slot_gdp_conv_ptrs_dev_.va()},
                            ZePtr{d_batch_slots_dev_.va()},
                            ZePtr{d_attn_out_.va()}, static_cast<uint32_t>(vgdp), 1u, eps)) {
          return false;
        }
      } else {
        const uint64_t s_va = sl.gdp_s.va() + static_cast<size_t>(vgdp) * kGdpSFloats * sizeof(float);
        const uint64_t c_va = sl.gdp_conv.va() + static_cast<size_t>(vgdp) * kGdpConvFloats * sizeof(float);
        const uint32_t ch = 11264u, koff = 9216u, qoff = 10752u;

        if (!enqueue_kernel(k_gdp_conv1d_silu_, (ch + 255u) / 256u, 1u, 1u, 256u, 1u, 1u, err,
                            ZePtr{d_conv_raw_.va()}, ZePtr{lw.conv_w.va()},
                            ZePtr{c_va}, ZePtr{d_conv_out_.va()}, T, ch) ||
            !enqueue_kernel(k_gdp_qk_norm_, 32u, T, 1u, 64u, 1u, 1u, err,
                            ZePtr{d_conv_out_.va()}, ZePtr{d_q_norm_.va()}, ZePtr{d_k_norm_.va()},
                            T, ch, koff, qoff) ||
            !enqueue_kernel(k_gdp_scalars_, (T * 288u + 255u) / 256u, 1u, 1u, 256u, 1u, 1u, err,
                            ZePtr{d_a_raw_.va()}, ZePtr{d_b_raw_.va()},
                            ZePtr{lw.a_log.va()}, ZePtr{lw.dt_bias.va()},
                            ZePtr{d_decay_.va()}, ZePtr{d_beta_.va()}, T) ||
            !enqueue_kernel(k_gdp_scan_, 96u, 1u, 1u, 32u, 1u, 1u, err,
                            ZePtr{d_q_norm_.va()}, ZePtr{d_k_norm_.va()}, ZePtr{d_conv_out_.va()},
                            ZePtr{d_decay_.va()}, ZePtr{d_beta_.va()},
                            ZePtr{s_va}, ZePtr{d_readout_.va()}, T, ch) ||
            !enqueue_kernel(k_gdp_gated_rmsnorm_, 8u, T, 1u, 256u, 1u, 1u, err,
                            ZePtr{d_readout_.va()}, ZePtr{d_z_buf_.va()},
                            ZePtr{lw.gdp_norm_w.va()}, ZePtr{d_attn_out_.va()}, T, eps)) {
          return false;
        }
      }
      if (hessians) {
        const std::string key = "model.layers." + std::to_string(layer_idx) + ".gdp_out";
        if (!record_hessian(*hessians, key, d_attn_out_.va(), T, D, err, hessian_weight)) return false;
      }
      if (!launch_linear(lw.o_proj, d_attn_out_.va(), 0ull, d_mixer_out_.va(), T, 0u, 0u, 0u, err)) {
        return false;
      }
    } else if (lw.kind == LayerKind::FullAttn) {
      const std::array<ZeSharedProj, 3> attn_q = {{
          {&lw.q_proj, d_q_attn_.va(), 0u, 0u},
          {&lw.k_proj, d_k_attn_.va(), 0u, 0u},
          {&lw.v_proj, d_v_attn_.va(), 0u, 0u},
      }};
      bool attn_quad_done = false;
      if (!try_t5p5_quad(attn_q, attn_quad_done)) return false;
      if (!attn_quad_done) {
        if (!launch_shared_in(lw.q_proj, d_q_attn_.va(), 0u, 0u) ||
            !launch_shared_in(lw.k_proj, d_k_attn_.va(), 0u, 0u) ||
            !launch_shared_in(lw.v_proj, d_v_attn_.va(), 0u, 0u)) {
          return false;
        }
      }
      const int32_t vattn = virtual_attn_slot(layer_idx, depth);
      const uint64_t kc_va = slot_k_layer_va(sl, vattn);
      const uint64_t vc_va = slot_v_layer_va(sl, vattn);
      const uint64_t pt_va = slot_page_table_va(slot_idx);
      const uint32_t kvd = 1024u;

      if (use_blendq_kv()) {
        if (!enqueue_kernel(k_kv_append_blendq_, 8u, T, 1u, 32u, 1u, 1u, err,
                            ZePtr{d_k_attn_.va()}, ZePtr{d_v_attn_.va()},
                            ZePtr{kc_va}, ZePtr{vc_va}, T, pos, static_cast<uint32_t>(vattn),
                            ZePtr{pt_va})) {
          return false;
        }
      } else {
        if (!enqueue_kernel(k_kv_append_fp16_, (T * kvd + 255u) / 256u, 1u, 1u, 256u, 1u, 1u, err,
                            ZePtr{d_k_attn_.va()}, ZePtr{d_v_attn_.va()},
                            ZePtr{kc_va}, ZePtr{vc_va}, T, pos, kvd)) {
          return false;
        }
      }
      if (!launch_gqa_single_slot(d_q_attn_.va(), kc_va, vc_va, d_attn_out_.va(),
                                  T, pos, static_cast<uint32_t>(vattn), pt_va, err)) {
        return false;
      }
      if (hessians) {
        const std::string key = "model.layers." + std::to_string(layer_idx) + ".attn_out";
        if (!record_hessian(*hessians, key, d_attn_out_.va(), T, D, err, hessian_weight)) return false;
      }
      if (!launch_linear(lw.o_proj, d_attn_out_.va(), 0ull, d_mixer_out_.va(), T, 0u, 0u, 0u, err)) {
        return false;
      }
    } else {
      if (!launch_linear(lw.up_proj, mixer_in_va, 0ull, d_mlp_buf_.va(), T, 0u, 0u, 0u, err)) {
        return false;
      }
      if (hessians == nullptr && k_relu2_fitq2_prep_x_ != nullptr &&
          lw.down_proj.kind == MatrixKind::FTQ2 && lw.down_proj.helix_rank == 0u) {
        const uint64_t suh_va = lw.down_proj.fitq2_has_suh ? lw.down_proj.suh.va() : 0ull;
        if (!enqueue_kernel(k_relu2_fitq2_prep_x_, ((lw.down_proj.cols >> 7u) + 7u) / 8u, T, 1u,
                            128u, 1u, 1u, err,
                            ZePtr{d_mlp_buf_.va()}, ZePtr{suh_va},
                            ZePtr{d_fitq2_xq8_.va()}, ZePtr{d_fitq2_xds_.va()},
                            T, lw.down_proj.cols, lw.down_proj.cols) ||
            !launch_linear(lw.down_proj, d_mlp_buf_.va(), 0ull, d_mixer_out_.va(), T, 0u, 0u, 0u, err,
                           /*skip_prep_x=*/true)) {
          return false;
        }
      } else {
        const uint32_t n_mlp = T * 12288u;
        if (!enqueue_kernel(k_relu2_, (n_mlp + 255u) / 256u, 1u, 1u, 256u, 1u, 1u, err,
                            ZePtr{d_mlp_buf_.va()}, n_mlp)) {
          return false;
        }
        if (hessians) {
          const std::string key = "model.layers." + std::to_string(layer_idx) + ".mlp_act";
          if (!record_hessian(*hessians, key, d_mlp_buf_.va(), T, 12288u, err, hessian_weight)) {
            return false;
          }
        }
        if (!launch_linear(lw.down_proj, d_mlp_buf_.va(), 0ull, d_mixer_out_.va(), T, 0u, 0u, 0u, err)) {
          return false;
        }
      }
    }

    if (lw.conditioned) {
      if (fuse_next_layer_idx >= 0) {
        const auto& nlw = layers_[static_cast<size_t>(fuse_next_layer_idx)];
        const size_t off_d = static_cast<size_t>(cond_slot_idx) * D * sizeof(float);
        return enqueue_kernel(k_gated_residual_rmsnorm_affine_, T, 1u, 1u, 256u, 1u, 1u, err,
                              ZePtr{x_io_va}, ZePtr{d_mixer_out_.va()}, ZePtr{gate_va},
                              ZePtr{nlw.norm_w.va()}, ZePtr{nlw.cond_gamma.va() + off_d},
                              ZePtr{nlw.cond_beta.va() + off_d}, ZePtr{d_x_hat_.va()}, T, D, eps);
      }
      return enqueue_kernel(k_gated_residual_, (T * D + 255u) / 256u, 1u, 1u, 256u, 1u, 1u, err,
                            ZePtr{x_io_va}, ZePtr{d_mixer_out_.va()}, ZePtr{gate_va},
                            ZePtr{x_io_va}, T, D);
    }
    if (fuse_next_layer_idx >= 0) {
      const auto& nlw = layers_[static_cast<size_t>(fuse_next_layer_idx)];
      return enqueue_kernel(k_add_rmsnorm_, T, 1u, 1u, 256u, 1u, 1u, err,
                            ZePtr{x_io_va}, ZePtr{d_mixer_out_.va()},
                            ZePtr{nlw.norm_w.va()}, ZePtr{d_normed_.va()}, T, D, eps);
    }
    const uint32_t n = T * D;
    return enqueue_kernel(k_add_, (n + 255u) / 256u, 1u, 1u, 256u, 1u, 1u, err,
                          ZePtr{x_io_va}, ZePtr{d_mixer_out_.va()}, ZePtr{x_io_va}, n);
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
      if (!run_layer_gpu(sl, slot_idx, l, 0, 0, T, u_pos, d_hidden_.va(), hessians, 1.0, err,
                         allow_fuse && (l > 0), (allow_fuse && l < 13) ? (l + 1) : -1, m1_fused)) {
        return false;
      }
    }

    if (!enqueue_kernel(k_copy_f32_, (chunk_floats + 1023u) / 1024u, 1u, 1u, 256u, 1u, 1u, err,
                        ZePtr{d_hidden_.va()}, ZePtr{d_h_in_.va()}, chunk_floats) ||
        !enqueue_kernel(k_copy_f32_, (chunk_floats + 1023u) / 1024u, 1u, 1u, 256u, 1u, 1u, err,
                        ZePtr{d_hidden_.va()}, ZePtr{d_state_.va()}, chunk_floats)) {
      return false;
    }

    const uint64_t last_row_off = static_cast<size_t>(chunk - 1) * D * sizeof(float);
    for (int32_t depth = 0; depth < loops; ++depth) {
      const int32_t cidx = cond_state_index(loops, depth);
      const size_t seam_off = static_cast<size_t>(cidx) * D * sizeof(float);
      const double depth_w = linear_depth_weighting ? static_cast<double>(depth + 1) : 1.0;

      if (!enqueue_kernel(k_seam_entry_, T, 1u, 1u, 256u, 1u, 1u, err,
                          ZePtr{d_state_.va()}, ZePtr{d_h_in_.va()}, ZePtr{seam_entry_norm_.va()},
                          ZePtr{seam_entry_gamma_.va() + seam_off},
                          ZePtr{seam_entry_beta_.va() + seam_off},
                          ZePtr{seam_input_mix_.va() + seam_off},
                          ZePtr{d_loop_input_.va()}, ZePtr{d_hidden_.va()},
                          T, D, static_cast<uint32_t>(depth), eps)) {
        return false;
      }

      for (int32_t l = 14; l < 38; ++l) {
        if (!run_layer_gpu(sl, slot_idx, l, depth, cidx, T, u_pos, d_hidden_.va(), hessians, depth_w, err,
                           allow_fuse && (l > 14), (allow_fuse && l < 37) ? (l + 1) : -1, m1_fused)) {
          return false;
        }
      }

      if (hessians) {
        if (!record_hessian(*hessians, "state_update.in_x", d_loop_input_.va(), T, D, err, depth_w)) {
          return false;
        }
      }
      if (!launch_linear(state_update_proj_w_, d_loop_input_.va(), state_update_proj_b_.va(),
                         d_mixer_out_.va(), T, 0u, 0u, 0u, err)) {
        return false;
      }

      if (!enqueue_kernel(k_state_update_exit_, (T * D + 255u) / 256u, 1u, 1u, 256u, 1u, 1u, err,
                          ZePtr{d_state_.va()}, ZePtr{d_hidden_.va()}, ZePtr{d_mixer_out_.va()},
                          ZePtr{state_update_base_alpha_.va()},
                          ZePtr{seam_exit_gate_.va() + seam_off},
                          T, D, static_cast<uint32_t>(depth))) {
        return false;
      }

      if (capture_s3_s4 && depth == loops - 2) {
        if (!enqueue_kernel(k_copy_f32_, (D + 1023u) / 1024u, 1u, 1u, 256u, 1u, 1u, err,
                            ZePtr{d_state_.va() + last_row_off}, ZePtr{d_s3_dev_.va()}, D) ||
            !enqueue_memcpy(d_s3_last_stage_.ptr, d_s3_dev_.ptr, D * sizeof(float), err)) {
          return false;
        }
      }
      if (capture_s3_s4 && depth == loops - 1) {
        if (!enqueue_memcpy(
                d_s4_last_stage_.ptr,
                reinterpret_cast<const void*>(static_cast<uintptr_t>(d_state_.va() + last_row_off)),
                D * sizeof(float), err)) {
          return false;
        }
      }
    }

    // Optional post-K L37 recurrent exit capture into idle d_emb_stage_ (0 extra VRAM).
    if (l37_local_count > 0u) {
      const void* l37_src = reinterpret_cast<const void*>(
          static_cast<uintptr_t>(d_state_.va() + static_cast<size_t>(l37_local_start) * D * sizeof(float)));
      if (!enqueue_memcpy(d_emb_stage_.ptr, l37_src,
                          static_cast<size_t>(l37_local_count) * D * sizeof(float), err)) {
        return false;
      }
    }

    const int32_t out_cidx = loops - 1;
    if (!enqueue_kernel(k_copy_f32_, (chunk_floats + 1023u) / 1024u, 1u, 1u, 256u, 1u, 1u, err,
                        ZePtr{d_state_.va()}, ZePtr{d_hidden_.va()}, chunk_floats)) {
      return false;
    }

    if (compute_z3_full && loops >= 2 && n_opts > 0u) {
      const uint64_t out_s_va =
          sl.gdp_s.va() + static_cast<size_t>(kOutGdpFirstSlot) * kGdpSFloats * sizeof(float);
      const uint64_t out_c_va =
          sl.gdp_conv.va() + static_cast<size_t>(kOutGdpFirstSlot) * kGdpConvFloats * sizeof(float);
      const uint32_t out_s_n = static_cast<uint32_t>(kOutGdpCount * kGdpSFloats);
      const uint32_t out_c_n = static_cast<uint32_t>(kOutGdpCount * kGdpConvFloats);
      if (!enqueue_kernel(k_copy_f32_, (out_s_n + 1023u) / 1024u, 1u, 1u, 256u, 1u, 1u, err,
                          ZePtr{out_s_va}, ZePtr{d_z3_gdp_s_.va()}, out_s_n) ||
          !enqueue_kernel(k_copy_f32_, (out_c_n + 1023u) / 1024u, 1u, 1u, 256u, 1u, 1u, err,
                          ZePtr{out_c_va}, ZePtr{d_z3_gdp_conv_.va()}, out_c_n)) {
        return false;
      }

      if (chunk == 1) {
        if (!enqueue_kernel(k_copy_f32_, (D + 1023u) / 1024u, 1u, 1u, 256u, 1u, 1u, err,
                            ZePtr{d_s3_dev_.va()}, ZePtr{d_z3_hidden_.va()}, D)) {
          return false;
        }
        for (int32_t l = 38; l < 52; ++l) {
          if (!run_layer_gpu(sl, slot_idx, l, 0, out_cidx, 1u, u_pos, d_z3_hidden_.va(), nullptr, 1.0, err,
                             l > 38, (l < 51) ? (l + 1) : -1, true)) {
            return false;
          }
        }
        if (!enqueue_kernel(k_rmsnorm_, 1u, 1u, 1u, 256u, 1u, 1u, err,
                            ZePtr{d_z3_hidden_.va()}, ZePtr{norm_f_.va()}, ZePtr{d_z3_hidden_.va()},
                            1u, D, eps)) {
          return false;
        }
        if (!launch_option_logits(d_z3_hidden_.va(), n_opts,
                                  d_z3_opt_logits_dev_.va(), d_z3_opt_logits_stage_.ptr,
                                  d_z3_full_logits_dev_.va(), d_z3_full_logits_stage_.ptr, err)) {
          return false;
        }
        if (!enqueue_kernel(k_copy_f32_, (out_s_n + 1023u) / 1024u, 1u, 1u, 256u, 1u, 1u, err,
                            ZePtr{d_z3_gdp_s_.va()}, ZePtr{out_s_va}, out_s_n) ||
            !enqueue_kernel(k_copy_f32_, (out_c_n + 1023u) / 1024u, 1u, 1u, 256u, 1u, 1u, err,
                            ZePtr{d_z3_gdp_conv_.va()}, ZePtr{out_c_va}, out_c_n)) {
          return false;
        }
        for (int32_t l = 38; l < 52; ++l) {
          if (!run_layer_gpu(sl, slot_idx, l, 0, out_cidx, 1u, u_pos, d_hidden_.va(), hessians, 1.0, err,
                             allow_fuse && (l > 38), (allow_fuse && l < 51) ? (l + 1) : -1, true)) {
            return false;
          }
        }
        return enqueue_kernel(k_rmsnorm_, 1u, 1u, 1u, 256u, 1u, 1u, err,
                              ZePtr{d_hidden_.va()}, ZePtr{norm_f_.va()}, ZePtr{d_hidden_.va()},
                              1u, D, eps);
      }

      for (int32_t l = 38; l < 52; ++l) {
        if (!run_layer_gpu(sl, slot_idx, l, 0, out_cidx, T, u_pos, d_hidden_.va(), hessians, 1.0, err,
                           allow_fuse && (l > 38), (allow_fuse && l < 51) ? (l + 1) : -1, false)) {
          return false;
        }
      }
      if (!enqueue_kernel(k_rmsnorm_, T, 1u, 1u, 256u, 1u, 1u, err,
                          ZePtr{d_hidden_.va()}, ZePtr{norm_f_.va()}, ZePtr{d_hidden_.va()},
                          T, D, eps)) {
        return false;
      }

      if (!enqueue_kernel(k_copy_f32_, (out_s_n + 1023u) / 1024u, 1u, 1u, 256u, 1u, 1u, err,
                          ZePtr{out_s_va}, ZePtr{d_z3_gdp_s_post_.va()}, out_s_n) ||
          !enqueue_kernel(k_copy_f32_, (out_c_n + 1023u) / 1024u, 1u, 1u, 256u, 1u, 1u, err,
                          ZePtr{out_c_va}, ZePtr{d_z3_gdp_conv_post_.va()}, out_c_n) ||
          !copy_z3_kv_slice(slot_idx, u_pos, T, /*save_to_buf=*/true, err)) {
        return false;
      }

      if (!enqueue_kernel(k_copy_f32_, (out_s_n + 1023u) / 1024u, 1u, 1u, 256u, 1u, 1u, err,
                          ZePtr{d_z3_gdp_s_.va()}, ZePtr{out_s_va}, out_s_n) ||
          !enqueue_kernel(k_copy_f32_, (out_c_n + 1023u) / 1024u, 1u, 1u, 256u, 1u, 1u, err,
                          ZePtr{d_z3_gdp_conv_.va()}, ZePtr{out_c_va}, out_c_n)) {
        return false;
      }
      const uint32_t T_prev = T - 1u;
      for (int32_t l = 38; l < 52; ++l) {
        if (!run_layer_gpu(sl, slot_idx, l, 0, out_cidx, T_prev, u_pos, d_state_.va(), nullptr, 1.0, err,
                           l > 38, (l < 51) ? (l + 1) : -1, false)) {
          return false;
        }
      }
      const uint32_t last_pos = u_pos + T - 1u;
      if (!enqueue_kernel(k_copy_f32_, (D + 1023u) / 1024u, 1u, 1u, 256u, 1u, 1u, err,
                          ZePtr{d_s3_dev_.va()}, ZePtr{d_z3_hidden_.va()}, D)) {
        return false;
      }
      for (int32_t l = 38; l < 52; ++l) {
        if (!run_layer_gpu(sl, slot_idx, l, 0, out_cidx, 1u, last_pos, d_z3_hidden_.va(), nullptr, 1.0, err,
                           l > 38, (l < 51) ? (l + 1) : -1, false)) {
          return false;
        }
      }
      if (!enqueue_kernel(k_rmsnorm_, 1u, 1u, 1u, 256u, 1u, 1u, err,
                          ZePtr{d_z3_hidden_.va()}, ZePtr{norm_f_.va()}, ZePtr{d_z3_hidden_.va()},
                          1u, D, eps)) {
        return false;
      }
      if (!launch_option_logits(d_z3_hidden_.va(), n_opts,
                                d_z3_opt_logits_dev_.va(), d_z3_opt_logits_stage_.ptr,
                                d_z3_full_logits_dev_.va(), d_z3_full_logits_stage_.ptr, err)) {
        return false;
      }

      return enqueue_kernel(k_copy_f32_, (out_s_n + 1023u) / 1024u, 1u, 1u, 256u, 1u, 1u, err,
                            ZePtr{d_z3_gdp_s_post_.va()}, ZePtr{out_s_va}, out_s_n) &&
             enqueue_kernel(k_copy_f32_, (out_c_n + 1023u) / 1024u, 1u, 1u, 256u, 1u, 1u, err,
                            ZePtr{d_z3_gdp_conv_post_.va()}, ZePtr{out_c_va}, out_c_n) &&
             copy_z3_kv_slice(slot_idx, u_pos, T, /*save_to_buf=*/false, err);
    }

    for (int32_t l = 38; l < 52; ++l) {
      if (!run_layer_gpu(sl, slot_idx, l, 0, out_cidx, T, u_pos, d_hidden_.va(), hessians, 1.0, err,
                         allow_fuse && (l > 38), (allow_fuse && l < 51) ? (l + 1) : -1, m1_fused)) {
        return false;
      }
    }
    return enqueue_kernel(k_rmsnorm_, T, 1u, 1u, 256u, 1u, 1u, err,
                          ZePtr{d_hidden_.va()}, ZePtr{norm_f_.va()}, ZePtr{d_hidden_.va()},
                          T, D, eps);
  }

  // Packed multi-slot layer execution: ONE DPAS GEMM across all `total_tok` tokens of all B slots!
  [[nodiscard]] bool run_packed_layer_gpu(
      const std::vector<PackedSlice>& slices,
      uint32_t total_tok,
      bool all_len1,
      int32_t layer_idx,
      int32_t depth,
      int32_t cond_slot_idx,
      uint64_t x_io_va,
      bool skip_pre_norm,
      int32_t fuse_next_layer_idx,
      std::string& err) {
    const auto& lw = layers_[static_cast<size_t>(layer_idx)];
    const uint32_t D = 3072u;
    const float eps = static_cast<float>(cfg_.rms_norm_eps);

    uint64_t mixer_in_va = d_normed_.va();
    uint64_t gate_va = 0ull;
    if (lw.conditioned) {
      const size_t off_d = static_cast<size_t>(cond_slot_idx) * D * sizeof(float);
      const size_t off_r = static_cast<size_t>(cond_slot_idx) * 256u * sizeof(float);
      const uint64_t gamma_va = lw.cond_gamma.va() + off_d;
      const uint64_t beta_va = lw.cond_beta.va() + off_d;
      gate_va = lw.cond_gate.va() + off_d;
      const uint64_t ag_va = lw.cond_adapter_gate.va() + off_r;

      if (!skip_pre_norm) {
        if (!enqueue_kernel(k_rmsnorm_affine_mod_, total_tok, 1u, 1u, 256u, 1u, 1u, err,
                            ZePtr{x_io_va}, ZePtr{lw.norm_w.va()}, ZePtr{gamma_va}, ZePtr{beta_va},
                            ZePtr{d_x_hat_.va()}, total_tok, D, eps)) {
          return false;
        }
      }
      if (!launch_linear(lw.cond_down_proj, d_x_hat_.va(), 0ull, d_adapter_.va(),
                         total_tok, 0u, 0u, 0u, err)) {
        return false;
      }
      if (total_tok == 1u &&
          lw.cond_up_proj.kind == MatrixKind::BF16 && lw.cond_up_proj.helix_rank == 0u) {
        if (!enqueue_kernel(k_adapter_scale_up_bf16_, (D + 15u) / 16u, 1u, 1u, 128u, 1u, 1u, err,
                            ZePtr{lw.cond_up_proj.data.va()}, ZePtr{d_adapter_.va()},
                            ZePtr{ag_va}, ZePtr{d_x_hat_.va()}, D, 256u, 1u)) {
          return false;
        }
      } else {
        const uint32_t rank = 256u;
        if (!enqueue_kernel(k_adapter_scale_, (total_tok * rank + 255u) / 256u, 1u, 1u,
                            256u, 1u, 1u, err, ZePtr{d_adapter_.va()}, ZePtr{ag_va},
                            total_tok, rank) ||
            !launch_linear(lw.cond_up_proj, d_adapter_.va(), 0ull, d_x_hat_.va(),
                           total_tok, 0u, 0u, /*add_mode=*/1u, err)) {
          return false;
        }
      }
      mixer_in_va = d_x_hat_.va();
    } else if (!skip_pre_norm) {
      if (!enqueue_kernel(k_rmsnorm_, total_tok, 1u, 1u, 256u, 1u, 1u, err,
                          ZePtr{x_io_va}, ZePtr{lw.norm_w.va()}, ZePtr{d_normed_.va()},
                          total_tok, D, eps)) {
        return false;
      }
    }

    const ZeDeviceMatrix* prepped_ftq2 = nullptr;
    bool prepped_q8 = false;
    auto launch_shared_in = [&](const ZeDeviceMatrix& mat, uint64_t y_va,
                                uint32_t out_stride, uint32_t col_offset) -> bool {
      bool reuse = false;
      if (mat.kind == MatrixKind::FTQ2) {
        reuse = (prepped_ftq2 != nullptr && same_fitq2_suh(*prepped_ftq2, mat));
      } else if (mat.kind == MatrixKind::Q8_0) {
        reuse = prepped_q8;
      }
      if (!launch_linear(mat, mixer_in_va, 0ull, y_va, total_tok, out_stride, col_offset, 0u, err, reuse)) {
        return false;
      }
      if (mat.kind == MatrixKind::FTQ2 && !reuse) prepped_ftq2 = &mat;
      if (mat.kind == MatrixKind::Q8_0) prepped_q8 = true;
      return true;
    };

    if (lw.kind == LayerKind::Gdp) {
      if (!launch_shared_in(lw.v_proj, d_conv_raw_.va(), 11264u, 0u) ||
          !launch_shared_in(lw.k_proj, d_conv_raw_.va(), 11264u, 9216u) ||
          !launch_shared_in(lw.q_proj, d_conv_raw_.va(), 11264u, 10752u) ||
          !launch_shared_in(lw.z_proj, d_z_buf_.va(), 0u, 0u) ||
          !launch_shared_in(lw.a_proj, d_a_raw_.va(), 0u, 0u) ||
          !launch_shared_in(lw.b_proj, d_b_raw_.va(), 0u, 0u)) {
        return false;
      }
      const int32_t vgdp = virtual_gdp_slot(layer_idx, depth);
      if (all_len1) {
        const uint32_t B = static_cast<uint32_t>(slices.size());
        if (!enqueue_kernel(k_gdp_step_m1_fused_, 8u, B, 1u, 256u, 1u, 1u, err,
                            ZePtr{d_conv_raw_.va()}, ZePtr{lw.conv_w.va()},
                            ZePtr{d_a_raw_.va()}, ZePtr{d_b_raw_.va()},
                            ZePtr{lw.a_log.va()}, ZePtr{lw.dt_bias.va()},
                            ZePtr{d_z_buf_.va()}, ZePtr{lw.gdp_norm_w.va()},
                            ZePtr{d_slot_gdp_s_ptrs_dev_.va()},
                            ZePtr{d_slot_gdp_conv_ptrs_dev_.va()},
                            ZePtr{d_batch_slots_dev_.va()},
                            ZePtr{d_attn_out_.va()}, static_cast<uint32_t>(vgdp), B, eps)) {
          return false;
        }
      } else {
        const uint32_t ch = 11264u, koff = 9216u, qoff = 10752u;
        for (const auto& ps : slices) {
          const auto& sl = slots_[static_cast<size_t>(ps.slot)];
          const uint64_t c_va = sl.gdp_conv.va() + static_cast<size_t>(vgdp) * kGdpConvFloats * sizeof(float);
          const uint64_t raw_va = d_conv_raw_.va() + static_cast<size_t>(ps.tok_off) * ch * sizeof(float);
          const uint64_t out_va = d_conv_out_.va() + static_cast<size_t>(ps.tok_off) * ch * sizeof(float);
          if (!enqueue_kernel(k_gdp_conv1d_silu_, (ch + 255u) / 256u, 1u, 1u, 256u, 1u, 1u, err,
                              ZePtr{raw_va}, ZePtr{lw.conv_w.va()}, ZePtr{c_va}, ZePtr{out_va},
                              ps.tok_len, ch)) {
            return false;
          }
        }
        if (!enqueue_kernel(k_gdp_qk_norm_, 32u, total_tok, 1u, 64u, 1u, 1u, err,
                            ZePtr{d_conv_out_.va()}, ZePtr{d_q_norm_.va()}, ZePtr{d_k_norm_.va()},
                            total_tok, ch, koff, qoff) ||
            !enqueue_kernel(k_gdp_scalars_, (total_tok * 288u + 255u) / 256u, 1u, 1u,
                            256u, 1u, 1u, err,
                            ZePtr{d_a_raw_.va()}, ZePtr{d_b_raw_.va()},
                            ZePtr{lw.a_log.va()}, ZePtr{lw.dt_bias.va()},
                            ZePtr{d_decay_.va()}, ZePtr{d_beta_.va()}, total_tok)) {
          return false;
        }
        for (const auto& ps : slices) {
          const auto& sl = slots_[static_cast<size_t>(ps.slot)];
          const uint64_t s_va = sl.gdp_s.va() + static_cast<size_t>(vgdp) * kGdpSFloats * sizeof(float);
          const uint64_t qn_va = d_q_norm_.va() + static_cast<size_t>(ps.tok_off) * 512u * sizeof(float);
          const uint64_t kn_va = d_k_norm_.va() + static_cast<size_t>(ps.tok_off) * 1536u * sizeof(float);
          const uint64_t vc_va = d_conv_out_.va() + static_cast<size_t>(ps.tok_off) * ch * sizeof(float);
          const uint64_t dc_va = d_decay_.va() + static_cast<size_t>(ps.tok_off) * 96u * sizeof(float);
          const uint64_t bt_va = d_beta_.va() + static_cast<size_t>(ps.tok_off) * 288u * sizeof(float);
          const uint64_t ro_va = d_readout_.va() + static_cast<size_t>(ps.tok_off) * D * sizeof(float);
          if (!enqueue_kernel(k_gdp_scan_, 96u, 1u, 1u, 32u, 1u, 1u, err,
                              ZePtr{qn_va}, ZePtr{kn_va}, ZePtr{vc_va},
                              ZePtr{dc_va}, ZePtr{bt_va}, ZePtr{s_va}, ZePtr{ro_va},
                              ps.tok_len, ch)) {
            return false;
          }
        }
        if (!enqueue_kernel(k_gdp_gated_rmsnorm_, 8u, total_tok, 1u, 256u, 1u, 1u, err,
                            ZePtr{d_readout_.va()}, ZePtr{d_z_buf_.va()},
                            ZePtr{lw.gdp_norm_w.va()}, ZePtr{d_attn_out_.va()}, total_tok, eps)) {
          return false;
        }
      }
      if (!launch_linear(lw.o_proj, d_attn_out_.va(), 0ull, d_mixer_out_.va(), total_tok, 0u, 0u, 0u, err)) {
        return false;
      }
    } else if (lw.kind == LayerKind::FullAttn) {
      if (!launch_shared_in(lw.q_proj, d_q_attn_.va(), 0u, 0u) ||
          !launch_shared_in(lw.k_proj, d_k_attn_.va(), 0u, 0u) ||
          !launch_shared_in(lw.v_proj, d_v_attn_.va(), 0u, 0u)) {
        return false;
      }
      const int32_t vattn = virtual_attn_slot(layer_idx, depth);
      const uint32_t kvd = 1024u;
      if (all_len1) {
        const uint32_t B = static_cast<uint32_t>(slices.size());
        if (use_blendq_kv()) {
          const uint32_t kv_stride = kv_layer_stride_tokens();
          const uint64_t pt_va = batch_page_table_va();
          const uint32_t pt_stride = page_table_stride();
          if (!enqueue_kernel(k_kv_append_blendq_batched_, 8u, B, 1u, 32u, 1u, 1u, err,
                              ZePtr{d_k_attn_.va()}, ZePtr{d_v_attn_.va()},
                              ZePtr{d_slot_kv_k_ptrs_dev_.va()}, ZePtr{d_slot_kv_v_ptrs_dev_.va()},
                              ZePtr{d_batch_slots_dev_.va()}, ZePtr{d_batch_pos_dev_.va()},
                              static_cast<uint32_t>(vattn), kv_stride, B,
                              ZePtr{pt_va}, pt_stride) ||
              !enqueue_kernel(k_gqa_attn_batched_blendq_, 24u, B, 1u, 128u, 1u, 1u, err,
                              ZePtr{d_q_attn_.va()},
                              ZePtr{d_slot_kv_k_ptrs_dev_.va()}, ZePtr{d_slot_kv_v_ptrs_dev_.va()},
                              ZePtr{d_batch_slots_dev_.va()}, ZePtr{d_batch_pos_dev_.va()},
                              ZePtr{d_attn_out_.va()},
                              static_cast<uint32_t>(vattn), kv_stride, B,
                              ZePtr{pt_va}, pt_stride)) {
            return false;
          }
        } else {
          if (!enqueue_kernel(k_kv_append_fp16_batched_, (kvd + 255u) / 256u, B, 1u,
                              256u, 1u, 1u, err,
                              ZePtr{d_k_attn_.va()}, ZePtr{d_v_attn_.va()},
                              ZePtr{d_slot_kv_k_ptrs_dev_.va()}, ZePtr{d_slot_kv_v_ptrs_dev_.va()},
                              ZePtr{d_batch_slots_dev_.va()}, ZePtr{d_batch_pos_dev_.va()},
                              static_cast<uint32_t>(vattn), static_cast<uint32_t>(opts_.max_ctx),
                              B, kvd) ||
              !enqueue_kernel(k_gqa_attn_batched_, 24u, B, 1u, 128u, 1u, 1u, err,
                              ZePtr{d_q_attn_.va()},
                              ZePtr{d_slot_kv_k_ptrs_dev_.va()}, ZePtr{d_slot_kv_v_ptrs_dev_.va()},
                              ZePtr{d_batch_slots_dev_.va()}, ZePtr{d_batch_pos_dev_.va()},
                              ZePtr{d_attn_out_.va()},
                              static_cast<uint32_t>(vattn), static_cast<uint32_t>(opts_.max_ctx), B)) {
            return false;
          }
        }
      } else {
        for (const auto& ps : slices) {
          const auto& sl = slots_[static_cast<size_t>(ps.slot)];
          const uint64_t kc_va = slot_k_layer_va(sl, vattn);
          const uint64_t vc_va = slot_v_layer_va(sl, vattn);
          const uint64_t pt_va = slot_page_table_va(ps.slot);
          const uint64_t q_va = d_q_attn_.va() + static_cast<size_t>(ps.tok_off) * D * sizeof(float);
          const uint64_t k_va = d_k_attn_.va() + static_cast<size_t>(ps.tok_off) * kvd * sizeof(float);
          const uint64_t v_va = d_v_attn_.va() + static_cast<size_t>(ps.tok_off) * kvd * sizeof(float);
          const uint64_t ao_va = d_attn_out_.va() + static_cast<size_t>(ps.tok_off) * D * sizeof(float);
          if (use_blendq_kv()) {
            if (!enqueue_kernel(k_kv_append_blendq_, 8u, ps.tok_len, 1u, 32u, 1u, 1u, err,
                                ZePtr{k_va}, ZePtr{v_va}, ZePtr{kc_va}, ZePtr{vc_va},
                                ps.tok_len, ps.start_pos, static_cast<uint32_t>(vattn),
                                ZePtr{pt_va})) {
              return false;
            }
          } else {
            if (!enqueue_kernel(k_kv_append_fp16_, (ps.tok_len * kvd + 255u) / 256u, 1u, 1u,
                                256u, 1u, 1u, err,
                                ZePtr{k_va}, ZePtr{v_va}, ZePtr{kc_va}, ZePtr{vc_va},
                                ps.tok_len, ps.start_pos, kvd)) {
              return false;
            }
          }
          if (!launch_gqa_single_slot(q_va, kc_va, vc_va, ao_va,
                                      ps.tok_len, ps.start_pos, static_cast<uint32_t>(vattn),
                                      pt_va, err)) {
            return false;
          }
        }
      }
      if (!launch_linear(lw.o_proj, d_attn_out_.va(), 0ull, d_mixer_out_.va(), total_tok, 0u, 0u, 0u, err)) {
        return false;
      }
    } else {
      if (!launch_linear(lw.up_proj, mixer_in_va, 0ull, d_mlp_buf_.va(), total_tok, 0u, 0u, 0u, err)) {
        return false;
      }
      const uint32_t n_mlp = total_tok * 12288u;
      if (!enqueue_kernel(k_relu2_, (n_mlp + 255u) / 256u, 1u, 1u, 256u, 1u, 1u, err,
                          ZePtr{d_mlp_buf_.va()}, n_mlp) ||
          !launch_linear(lw.down_proj, d_mlp_buf_.va(), 0ull, d_mixer_out_.va(), total_tok, 0u, 0u, 0u, err)) {
        return false;
      }
    }

    if (lw.conditioned) {
      if (fuse_next_layer_idx >= 0) {
        const auto& nlw = layers_[static_cast<size_t>(fuse_next_layer_idx)];
        const size_t off_d = static_cast<size_t>(cond_slot_idx) * D * sizeof(float);
        return enqueue_kernel(k_gated_residual_rmsnorm_affine_, total_tok, 1u, 1u, 256u, 1u, 1u, err,
                              ZePtr{x_io_va}, ZePtr{d_mixer_out_.va()}, ZePtr{gate_va},
                              ZePtr{nlw.norm_w.va()}, ZePtr{nlw.cond_gamma.va() + off_d},
                              ZePtr{nlw.cond_beta.va() + off_d}, ZePtr{d_x_hat_.va()},
                              total_tok, D, eps);
      }
      return enqueue_kernel(k_gated_residual_, (total_tok * D + 255u) / 256u, 1u, 1u,
                            256u, 1u, 1u, err, ZePtr{x_io_va}, ZePtr{d_mixer_out_.va()},
                            ZePtr{gate_va}, ZePtr{x_io_va}, total_tok, D);
    }
    if (fuse_next_layer_idx >= 0) {
      const auto& nlw = layers_[static_cast<size_t>(fuse_next_layer_idx)];
      return enqueue_kernel(k_add_rmsnorm_, total_tok, 1u, 1u, 256u, 1u, 1u, err,
                            ZePtr{x_io_va}, ZePtr{d_mixer_out_.va()},
                            ZePtr{nlw.norm_w.va()}, ZePtr{d_normed_.va()},
                            total_tok, D, eps);
    }
    const uint32_t n = total_tok * D;
    return enqueue_kernel(k_add_, (n + 255u) / 256u, 1u, 1u, 256u, 1u, 1u, err,
                          ZePtr{x_io_va}, ZePtr{d_mixer_out_.va()}, ZePtr{x_io_va}, n);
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
      bool capture_l37_chunk = false) {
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
      if (!run_packed_layer_gpu(slices, total_tok, all_len1, l, 0, 0, d_hidden_.va(),
                                l > 0, (l < 13) ? (l + 1) : -1, err)) {
        return false;
      }
    }

    if (!enqueue_kernel(k_copy_f32_, (chunk_floats + 1023u) / 1024u, 1u, 1u, 256u, 1u, 1u, err,
                        ZePtr{d_hidden_.va()}, ZePtr{d_h_in_.va()}, chunk_floats) ||
        !enqueue_kernel(k_copy_f32_, (chunk_floats + 1023u) / 1024u, 1u, 1u, 256u, 1u, 1u, err,
                        ZePtr{d_hidden_.va()}, ZePtr{d_state_.va()}, chunk_floats)) {
      return false;
    }

    for (int32_t depth = 0; depth < loops; ++depth) {
      const int32_t cidx = cond_state_index(loops, depth);
      const size_t seam_off = static_cast<size_t>(cidx) * D * sizeof(float);

      if (!enqueue_kernel(k_seam_entry_, total_tok, 1u, 1u, 256u, 1u, 1u, err,
                          ZePtr{d_state_.va()}, ZePtr{d_h_in_.va()}, ZePtr{seam_entry_norm_.va()},
                          ZePtr{seam_entry_gamma_.va() + seam_off},
                          ZePtr{seam_entry_beta_.va() + seam_off},
                          ZePtr{seam_input_mix_.va() + seam_off},
                          ZePtr{d_loop_input_.va()}, ZePtr{d_hidden_.va()},
                          total_tok, D, static_cast<uint32_t>(depth), eps)) {
        return false;
      }

      for (int32_t l = 14; l < 38; ++l) {
        if (!run_packed_layer_gpu(slices, total_tok, all_len1, l, depth, cidx, d_hidden_.va(),
                                  l > 14, (l < 37) ? (l + 1) : -1, err)) {
          return false;
        }
      }

      if (!launch_linear(state_update_proj_w_, d_loop_input_.va(), state_update_proj_b_.va(),
                         d_mixer_out_.va(), total_tok, 0u, 0u, 0u, err) ||
          !enqueue_kernel(k_state_update_exit_, (total_tok * D + 255u) / 256u, 1u, 1u,
                          256u, 1u, 1u, err,
                          ZePtr{d_state_.va()}, ZePtr{d_hidden_.va()}, ZePtr{d_mixer_out_.va()},
                          ZePtr{state_update_base_alpha_.va()},
                          ZePtr{seam_exit_gate_.va() + seam_off},
                          total_tok, D, static_cast<uint32_t>(depth))) {
        return false;
      }

      if (any_s3_s4 && n_finals > 0u && depth == loops - 2) {
        if (!enqueue_kernel(k_gather_rows_f32_, n_finals, 1u, 1u, 256u, 1u, 1u, err,
                            ZePtr{d_state_.va()}, ZePtr{d_batch_row_idx_dev_.va()},
                            ZePtr{d_batch_s3_dev_.va()}, n_finals, D) ||
            !enqueue_memcpy(d_batch_s3_stage_.ptr, d_batch_s3_dev_.ptr,
                            static_cast<size_t>(n_finals) * D * sizeof(float), err)) {
          return false;
        }
      }
      if (any_s3_s4 && n_finals > 0u && depth == loops - 1) {
        if (!enqueue_kernel(k_gather_rows_f32_, n_finals, 1u, 1u, 256u, 1u, 1u, err,
                            ZePtr{d_state_.va()}, ZePtr{d_batch_row_idx_dev_.va()},
                            ZePtr{d_batch_s4_dev_.va()}, n_finals, D) ||
            !enqueue_memcpy(d_batch_s4_stage_.ptr, d_batch_s4_dev_.ptr,
                            static_cast<size_t>(n_finals) * D * sizeof(float), err)) {
          return false;
        }
      }
    }

    if (capture_l37_chunk) {
      if (!enqueue_memcpy(d_emb_stage_.ptr, d_state_.ptr,
                          static_cast<size_t>(chunk_floats) * sizeof(float), err)) {
        return false;
      }
    }

    const int32_t out_cidx = loops - 1;
    if (!enqueue_kernel(k_copy_f32_, (chunk_floats + 1023u) / 1024u, 1u, 1u, 256u, 1u, 1u, err,
                        ZePtr{d_state_.va()}, ZePtr{d_hidden_.va()}, chunk_floats)) {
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
      if (!ensure_snapshot_stage(err)) return false;
      pre_z3_gdp.resize(z3_slice_indices.size());
      for (size_t zi = 0; zi < z3_slice_indices.size(); ++zi) {
        const auto& ps = slices[z3_slice_indices[zi]];
        auto& sl = slots_[static_cast<size_t>(ps.slot)];
        const uint64_t out_s_va =
            sl.gdp_s.va() + static_cast<size_t>(kOutGdpFirstSlot) * kGdpSFloats * sizeof(float);
        const uint64_t out_c_va =
            sl.gdp_conv.va() + static_cast<size_t>(kOutGdpFirstSlot) * kGdpConvFloats * sizeof(float);
        if (!enqueue_memcpy(d_snap_gdp_s_stage_.ptr,
                            reinterpret_cast<const void*>(static_cast<uintptr_t>(out_s_va)),
                            out_s_n * sizeof(float), err) ||
            !enqueue_memcpy(d_snap_gdp_conv_stage_.ptr,
                            reinterpret_cast<const void*>(static_cast<uintptr_t>(out_c_va)),
                            out_c_n * sizeof(float), err) ||
            !flush_burst(true, err)) {
          return false;
        }
        pre_z3_gdp[zi].s.resize(out_s_n);
        pre_z3_gdp[zi].c.resize(out_c_n);
        std::memcpy(pre_z3_gdp[zi].s.data(), d_snap_gdp_s_stage_.ptr, out_s_n * sizeof(float));
        std::memcpy(pre_z3_gdp[zi].c.data(), d_snap_gdp_conv_stage_.ptr, out_c_n * sizeof(float));
      }
    }

    for (int32_t l = 38; l < 52; ++l) {
      if (!run_packed_layer_gpu(slices, total_tok, all_len1, l, 0, out_cidx, d_hidden_.va(),
                                l > 38, (l < 51) ? (l + 1) : -1, err)) {
        return false;
      }
    }
    if (!enqueue_kernel(k_rmsnorm_, total_tok, 1u, 1u, 256u, 1u, 1u, err,
                        ZePtr{d_hidden_.va()}, ZePtr{norm_f_.va()}, ZePtr{d_hidden_.va()},
                        total_tok, D, eps)) {
      return false;
    }

    for (size_t zi = 0; zi < z3_slice_indices.size(); ++zi) {
      const auto& ps = slices[z3_slice_indices[zi]];
      auto& sl = slots_[static_cast<size_t>(ps.slot)];
      const auto opts = get_opts(ps.item_idx);
      const uint32_t n_opts = static_cast<uint32_t>(opts.size());
      const uint64_t out_s_va =
          sl.gdp_s.va() + static_cast<size_t>(kOutGdpFirstSlot) * kGdpSFloats * sizeof(float);
      const uint64_t out_c_va =
          sl.gdp_conv.va() + static_cast<size_t>(kOutGdpFirstSlot) * kGdpConvFloats * sizeof(float);

      if (!enqueue_kernel(k_copy_f32_, (out_s_n + 1023u) / 1024u, 1u, 1u, 256u, 1u, 1u, err,
                          ZePtr{out_s_va}, ZePtr{d_z3_gdp_s_post_.va()}, out_s_n) ||
          !enqueue_kernel(k_copy_f32_, (out_c_n + 1023u) / 1024u, 1u, 1u, 256u, 1u, 1u, err,
                          ZePtr{out_c_va}, ZePtr{d_z3_gdp_conv_post_.va()}, out_c_n) ||
          !copy_z3_kv_slice(ps.slot, ps.start_pos, ps.tok_len, /*save_to_buf=*/true, err) ||
          !flush_burst(true, err)) {
        return false;
      }

      std::memcpy(d_snap_gdp_s_stage_.ptr, pre_z3_gdp[zi].s.data(), out_s_n * sizeof(float));
      std::memcpy(d_snap_gdp_conv_stage_.ptr, pre_z3_gdp[zi].c.data(), out_c_n * sizeof(float));
      std::memcpy(d_opt_ids_stage_.ptr, opts.data(), n_opts * sizeof(int32_t));
      if (!enqueue_memcpy(reinterpret_cast<void*>(static_cast<uintptr_t>(out_s_va)),
                          d_snap_gdp_s_stage_.ptr, out_s_n * sizeof(float), err) ||
          !enqueue_memcpy(reinterpret_cast<void*>(static_cast<uintptr_t>(out_c_va)),
                          d_snap_gdp_conv_stage_.ptr, out_c_n * sizeof(float), err) ||
          !enqueue_memcpy(d_opt_ids_dev_.ptr, d_opt_ids_stage_.ptr, n_opts * sizeof(int32_t), err)) {
        return false;
      }

      if (ps.tok_len > 1u) {
        const uint64_t prefix_va = d_state_.va() + static_cast<size_t>(ps.tok_off) * D * sizeof(float);
        for (int32_t l = 38; l < 52; ++l) {
          if (!run_layer_gpu(sl, ps.slot, l, 0, out_cidx, ps.tok_len - 1u, ps.start_pos, prefix_va,
                             nullptr, 1.0, err, l > 38, (l < 51) ? (l + 1) : -1, false)) {
            return false;
          }
        }
      }
      const uint32_t last_pos = ps.start_pos + ps.tok_len - 1u;
      const uint64_t s3_va =
          d_batch_s3_dev_.va() + static_cast<size_t>(ps.final_rank) * D * sizeof(float);
      if (!enqueue_kernel(k_copy_f32_, (D + 1023u) / 1024u, 1u, 1u, 256u, 1u, 1u, err,
                          ZePtr{s3_va}, ZePtr{d_z3_hidden_.va()}, D)) {
        return false;
      }
      for (int32_t l = 38; l < 52; ++l) {
        if (!run_layer_gpu(sl, ps.slot, l, 0, out_cidx, 1u, last_pos, d_z3_hidden_.va(),
                           nullptr, 1.0, err, l > 38, (l < 51) ? (l + 1) : -1, false)) {
          return false;
        }
      }
      if (!enqueue_kernel(k_rmsnorm_, 1u, 1u, 1u, 256u, 1u, 1u, err,
                          ZePtr{d_z3_hidden_.va()}, ZePtr{norm_f_.va()}, ZePtr{d_z3_hidden_.va()},
                          1u, D, eps) ||
          !launch_option_logits(d_z3_hidden_.va(), n_opts,
                                d_z3_opt_logits_dev_.va(), d_z3_opt_logits_stage_.ptr,
                                d_z3_full_logits_dev_.va(), d_z3_full_logits_stage_.ptr, err)) {
        return false;
      }
      if (!enqueue_kernel(k_copy_f32_, (out_s_n + 1023u) / 1024u, 1u, 1u, 256u, 1u, 1u, err,
                          ZePtr{d_z3_gdp_s_post_.va()}, ZePtr{out_s_va}, out_s_n) ||
          !enqueue_kernel(k_copy_f32_, (out_c_n + 1023u) / 1024u, 1u, 1u, 256u, 1u, 1u, err,
                          ZePtr{d_z3_gdp_conv_post_.va()}, ZePtr{out_c_va}, out_c_n) ||
          !copy_z3_kv_slice(ps.slot, ps.start_pos, ps.tok_len, /*save_to_buf=*/false, err) ||
          !flush_burst(true, err)) {
        return false;
      }
      auto& dst = z3_opts_out[ps.item_idx];
      dst.resize(n_opts);
      if (can_fast_gather_options()) {
        const auto* z3 = reinterpret_cast<const float*>(d_z3_opt_logits_stage_.ptr);
        for (uint32_t i = 0; i < n_opts; ++i) dst[i] = z3[i];
      } else {
        const auto* full = reinterpret_cast<const float*>(d_z3_full_logits_stage_.ptr);
        for (uint32_t i = 0; i < n_opts; ++i) {
          const int32_t tok = opts[i];
          dst[i] = (tok >= 0 && tok < cfg_.vocab_size) ? full[tok] : -1e30f;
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
  muse_exl3::MixAGgufTensor embed_gguf_tv_{};

  std::unique_ptr<catalyst_ze::ZeRuntime> rt_;
  catalyst_ze::ZeModule mod_{};
  catalyst_ze::ZeCommandList burst_cl_{};
  bool burst_open_ = false;

  // Kernel handles (all 45 zero-spill simd16 kernels from dory2_bmg_g31.zebin)
  const catalyst_ze::ZeKernelInfo* k_copy_f32_ = nullptr;
  const catalyst_ze::ZeKernelInfo* k_zero_f32_ = nullptr;
  const catalyst_ze::ZeKernelInfo* k_gather_rows_f32_ = nullptr;
  const catalyst_ze::ZeKernelInfo* k_f32_to_bf16_ = nullptr;
  const catalyst_ze::ZeKernelInfo* k_gemv_bf16_ = nullptr;
  const catalyst_ze::ZeKernelInfo* k_gemm_bf16_dpas_ = nullptr;
  const catalyst_ze::ZeKernelInfo* k_quant_x_q8_1_ = nullptr;
  const catalyst_ze::ZeKernelInfo* k_gemv_q8_0_soa_ = nullptr;
  const catalyst_ze::ZeKernelInfo* k_gemm_q8_0_dpas_ = nullptr;
  const catalyst_ze::ZeKernelInfo* k_fitq2_prep_x_ = nullptr;
  const catalyst_ze::ZeKernelInfo* k_gemv_fitq2_t5p5_ = nullptr;
  const catalyst_ze::ZeKernelInfo* k_gemv_fitq2_gen_ = nullptr;
  const catalyst_ze::ZeKernelInfo* k_gemm_fitq2_t5p5_dpas_ = nullptr;
  const catalyst_ze::ZeKernelInfo* k_gemm_fitq2_gen_dpas_ = nullptr;
  const catalyst_ze::ZeKernelInfo* k_unpack_t5p5_i8_ = nullptr;
  const catalyst_ze::ZeKernelInfo* k_gemm_i8_dpas_ = nullptr;
  const catalyst_ze::ZeKernelInfo* k_lm_head_exact_slice_bf16_ = nullptr;
  const catalyst_ze::ZeKernelInfo* k_lm_head_gather_bf16_ = nullptr;
  const catalyst_ze::ZeKernelInfo* k_lm_head_gather_bf16_packed_ = nullptr;
  const catalyst_ze::ZeKernelInfo* k_lm_head_exact_slice_q8_0_ = nullptr;
  const catalyst_ze::ZeKernelInfo* k_lm_head_gather_q8_0_ = nullptr;
  const catalyst_ze::ZeKernelInfo* k_lm_head_gather_q8_0_packed_ = nullptr;
  const catalyst_ze::ZeKernelInfo* k_rmsnorm_ = nullptr;
  const catalyst_ze::ZeKernelInfo* k_affine_mod_ = nullptr;
  const catalyst_ze::ZeKernelInfo* k_rmsnorm_affine_mod_ = nullptr;
  const catalyst_ze::ZeKernelInfo* k_add_rmsnorm_ = nullptr;
  const catalyst_ze::ZeKernelInfo* k_gated_residual_rmsnorm_affine_ = nullptr;
  const catalyst_ze::ZeKernelInfo* k_adapter_scale_ = nullptr;
  const catalyst_ze::ZeKernelInfo* k_adapter_scale_up_bf16_ = nullptr;
  const catalyst_ze::ZeKernelInfo* k_gated_residual_ = nullptr;
  const catalyst_ze::ZeKernelInfo* k_add_ = nullptr;
  const catalyst_ze::ZeKernelInfo* k_relu2_ = nullptr;
  const catalyst_ze::ZeKernelInfo* k_gdp_conv1d_silu_ = nullptr;
  const catalyst_ze::ZeKernelInfo* k_gdp_qk_norm_ = nullptr;
  const catalyst_ze::ZeKernelInfo* k_gdp_scalars_ = nullptr;
  const catalyst_ze::ZeKernelInfo* k_gdp_scan_ = nullptr;
  const catalyst_ze::ZeKernelInfo* k_gdp_gated_rmsnorm_ = nullptr;
  const catalyst_ze::ZeKernelInfo* k_gdp_step_m1_fused_ = nullptr;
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
  [[nodiscard]] uint64_t slot_k_layer_va(const SlotState& sl, int32_t vattn) const noexcept {
    const uint64_t base = use_elastic_kv() ? k_pool_.va() : sl.k_cache.va();
    return base + static_cast<size_t>(vattn) * layer_k_bytes_;
  }
  [[nodiscard]] uint64_t slot_v_layer_va(const SlotState& sl, int32_t vattn) const noexcept {
    const uint64_t base = use_elastic_kv() ? v_pool_.va() : sl.v_cache.va();
    return base + static_cast<size_t>(vattn) * layer_v_bytes_;
  }
  [[nodiscard]] uint64_t slot_page_table_va(int32_t slot) const noexcept {
    if (!use_elastic_kv()) return 0ull;
    return d_page_table_.va() +
           static_cast<size_t>(slot) * static_cast<size_t>(kv_pool_.max_pages_per_slot()) * sizeof(int32_t);
  }
  [[nodiscard]] uint64_t batch_page_table_va() const noexcept {
    return use_elastic_kv() ? d_page_table_.va() : 0ull;
  }
  [[nodiscard]] bool sync_slot_page_table(int32_t slot, std::string& err) {
    if (!use_elastic_kv()) return true;
    if (burst_open_ && !flush_burst(true, err)) return false;
    const size_t row_bytes = static_cast<size_t>(kv_pool_.max_pages_per_slot()) * sizeof(int32_t);
    void* dst = static_cast<uint8_t*>(d_page_table_.ptr) + static_cast<size_t>(slot) * row_bytes;
    return rt_->copy_h2d(dst, kv_pool_.slot_row(slot), row_bytes, err);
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
      const uint64_t k_va = sl.k_cache.va() + static_cast<size_t>(14) * layer_k_bytes_ +
                            static_cast<size_t>(start_pos) * kv_k_row_bytes();
      const uint64_t v_va = sl.v_cache.va() + static_cast<size_t>(14) * layer_v_bytes_ +
                            static_cast<size_t>(start_pos) * kv_v_row_bytes();
      const uint32_t k_n = tok_len * k_row_f32;
      const uint32_t v_n = tok_len * v_row_f32;
      return enqueue_kernel(k_copy_f32_, (k_n + 1023u) / 1024u, 1u, 1u, 256u, 1u, 1u, err,
                            ZePtr{save_to_buf ? k_va : d_z3_kv_k_post_.va()},
                            ZePtr{save_to_buf ? d_z3_kv_k_post_.va() : k_va}, k_n) &&
             enqueue_kernel(k_copy_f32_, (v_n + 1023u) / 1024u, 1u, 1u, 256u, 1u, 1u, err,
                            ZePtr{save_to_buf ? v_va : d_z3_kv_v_post_.va()},
                            ZePtr{save_to_buf ? d_z3_kv_v_post_.va() : v_va}, v_n);
    }
    const int32_t* pt_row = kv_pool_.slot_row(slot_idx);
    const uint64_t k_layer_va = k_pool_.va() + static_cast<size_t>(14) * layer_k_bytes_;
    const uint64_t v_layer_va = v_pool_.va() + static_cast<size_t>(14) * layer_v_bytes_;
    for (uint32_t t = 0u; t < tok_len;) {
      const uint32_t lpos = start_pos + t;
      const uint32_t page_idx = lpos >> static_cast<uint32_t>(kDory2KvPageShift);
      const uint32_t in_page = lpos & static_cast<uint32_t>(kDory2KvPageMask);
      const uint32_t run =
          std::min<uint32_t>(tok_len - t, static_cast<uint32_t>(kDory2KvPageTokens) - in_page);
      const uint32_t phys_tok =
          (static_cast<uint32_t>(pt_row[page_idx]) << static_cast<uint32_t>(kDory2KvPageShift)) |
          in_page;
      const uint64_t k_va = k_layer_va + static_cast<size_t>(phys_tok) * kv_k_row_bytes();
      const uint64_t v_va = v_layer_va + static_cast<size_t>(phys_tok) * kv_v_row_bytes();
      const uint64_t k_buf = d_z3_kv_k_post_.va() + static_cast<size_t>(t) * kv_k_row_bytes();
      const uint64_t v_buf = d_z3_kv_v_post_.va() + static_cast<size_t>(t) * kv_v_row_bytes();
      const uint32_t k_n = run * k_row_f32;
      const uint32_t v_n = run * v_row_f32;
      if (!enqueue_kernel(k_copy_f32_, (k_n + 1023u) / 1024u, 1u, 1u, 256u, 1u, 1u, err,
                          ZePtr{save_to_buf ? k_va : k_buf},
                          ZePtr{save_to_buf ? k_buf : k_va}, k_n) ||
          !enqueue_kernel(k_copy_f32_, (v_n + 1023u) / 1024u, 1u, 1u, 256u, 1u, 1u, err,
                          ZePtr{save_to_buf ? v_va : v_buf},
                          ZePtr{save_to_buf ? v_buf : v_va}, v_n)) {
        return false;
      }
      t += run;
    }
    return true;
  }

  const catalyst_ze::ZeKernelInfo* k_kv_append_fp16_ = nullptr;
  const catalyst_ze::ZeKernelInfo* k_kv_append_fp16_batched_ = nullptr;
  const catalyst_ze::ZeKernelInfo* k_kv_append_blendq_ = nullptr;
  const catalyst_ze::ZeKernelInfo* k_kv_append_blendq_batched_ = nullptr;
  [[nodiscard]] bool launch_gqa_single_slot(
      uint64_t q_va, uint64_t kc_va, uint64_t vc_va, uint64_t ao_va,
      uint32_t T, uint32_t pos, uint32_t vattn, uint64_t pt_va, std::string& err) {
    if (use_blendq_kv()) {
      if (T >= 16u) {
        return enqueue_kernel(k_gqa_prefill_fa2_blendq_, 8u, (T + 7u) / 8u, 1u, 192u, 1u, 1u, err,
                              ZePtr{q_va}, ZePtr{kc_va}, ZePtr{vc_va}, ZePtr{ao_va},
                              T, pos, vattn, ZePtr{pt_va});
      }
      return enqueue_kernel(k_gqa_decode_fast_blendq_, 24u, T, 1u, 128u, 1u, 1u, err,
                            ZePtr{q_va}, ZePtr{kc_va}, ZePtr{vc_va}, ZePtr{ao_va},
                            T, pos, vattn, ZePtr{pt_va});
    }
    if (T >= 16u) {
      return enqueue_kernel(k_gqa_prefill_fa2_, 8u, (T + 7u) / 8u, 1u, 192u, 1u, 1u, err,
                            ZePtr{q_va}, ZePtr{kc_va}, ZePtr{vc_va}, ZePtr{ao_va}, T, pos);
    }
    return enqueue_kernel(k_gqa_decode_fast_, 24u, T, 1u, 128u, 1u, 1u, err,
                          ZePtr{q_va}, ZePtr{kc_va}, ZePtr{vc_va}, ZePtr{ao_va}, T, pos);
  }

  const catalyst_ze::ZeKernelInfo* k_gqa_attn_ = nullptr;
  const catalyst_ze::ZeKernelInfo* k_gqa_decode_fast_ = nullptr;
  const catalyst_ze::ZeKernelInfo* k_gqa_prefill_fa2_ = nullptr;
  const catalyst_ze::ZeKernelInfo* k_gqa_attn_batched_ = nullptr;
  const catalyst_ze::ZeKernelInfo* k_gqa_attn_blendq_ = nullptr;
  const catalyst_ze::ZeKernelInfo* k_gqa_decode_fast_blendq_ = nullptr;
  const catalyst_ze::ZeKernelInfo* k_gqa_prefill_fa2_blendq_ = nullptr;
  const catalyst_ze::ZeKernelInfo* k_gqa_attn_batched_blendq_ = nullptr;
  const catalyst_ze::ZeKernelInfo* k_seam_entry_ = nullptr;
  const catalyst_ze::ZeKernelInfo* k_state_update_exit_ = nullptr;
  const catalyst_ze::ZeKernelInfo* k_argmax_ = nullptr;
  const catalyst_ze::ZeKernelInfo* k_gram_diag_ = nullptr;
  const catalyst_ze::ZeKernelInfo* k_gram_blk128_ = nullptr;
  const catalyst_ze::ZeKernelInfo* k_gemv_fitq2_t5p5_mr8_quad_ = nullptr;
  const catalyst_ze::ZeKernelInfo* k_gemv_q8_0_soa_mr8_ = nullptr;
  const catalyst_ze::ZeKernelInfo* k_gemv_bf16_mr8_pair_ = nullptr;
  const catalyst_ze::ZeKernelInfo* k_relu2_fitq2_prep_x_ = nullptr;

  struct ZeSharedProj {
    const ZeDeviceMatrix* mat = nullptr;
    uint64_t y_va = 0ull;
    uint32_t out_stride = 0u;
    uint32_t col_offset = 0u;
  };

  std::vector<int32_t> local_gdp_idx_;
  std::vector<int32_t> local_attn_idx_;
  std::vector<std::vector<float>> cond_vecs_;
  Dory2BiweaveMultimodal biweave_mm_{};

  // Device weights
  std::vector<LayerDeviceWeights> layers_;
  ZeDeviceMatrix lm_head_;
  ZeDeviceMatrix state_update_proj_w_;
  catalyst_ze::ZeDeviceBuffer state_update_proj_b_{};
  catalyst_ze::ZeDeviceBuffer state_update_base_alpha_{};
  catalyst_ze::ZeDeviceBuffer seam_entry_norm_{};
  catalyst_ze::ZeDeviceBuffer seam_entry_gamma_{};
  catalyst_ze::ZeDeviceBuffer seam_entry_beta_{};
  catalyst_ze::ZeDeviceBuffer seam_input_mix_{};
  catalyst_ze::ZeDeviceBuffer seam_exit_gate_{};
  catalyst_ze::ZeDeviceBuffer norm_f_{};

  // Per-slot state & causal snapshots
  std::vector<SlotState> slots_;
  std::unordered_map<std::string, SlotSnapshot> snapshots_;
  Dory2KvPagePool kv_pool_{};
  catalyst_ze::ZeDeviceBuffer k_pool_{};
  catalyst_ze::ZeDeviceBuffer v_pool_{};
  catalyst_ze::ZeDeviceBuffer d_page_table_{};

  // Shared device-private execution scratch
  catalyst_ze::ZeDeviceBuffer d_hidden_{};
  catalyst_ze::ZeDeviceBuffer d_h_in_{};
  catalyst_ze::ZeDeviceBuffer d_state_{};
  catalyst_ze::ZeDeviceBuffer d_loop_input_{};
  catalyst_ze::ZeDeviceBuffer d_normed_{};
  catalyst_ze::ZeDeviceBuffer d_x_hat_{};
  catalyst_ze::ZeDeviceBuffer d_adapter_{};
  catalyst_ze::ZeDeviceBuffer d_helix_mid_{};
  catalyst_ze::ZeDeviceBuffer d_mixer_out_{};
  catalyst_ze::ZeDeviceBuffer d_mlp_buf_{};
  catalyst_ze::ZeDeviceBuffer d_conv_raw_{};
  catalyst_ze::ZeDeviceBuffer d_conv_out_{};
  catalyst_ze::ZeDeviceBuffer d_q_norm_{};
  catalyst_ze::ZeDeviceBuffer d_k_norm_{};
  catalyst_ze::ZeDeviceBuffer d_a_raw_{};
  catalyst_ze::ZeDeviceBuffer d_b_raw_{};
  catalyst_ze::ZeDeviceBuffer d_decay_{};
  catalyst_ze::ZeDeviceBuffer d_beta_{};
  catalyst_ze::ZeDeviceBuffer d_z_buf_{};
  catalyst_ze::ZeDeviceBuffer d_readout_{};
  catalyst_ze::ZeDeviceBuffer d_q_attn_{};
  catalyst_ze::ZeDeviceBuffer d_k_attn_{};
  catalyst_ze::ZeDeviceBuffer d_v_attn_{};
  catalyst_ze::ZeDeviceBuffer d_attn_out_{};
  catalyst_ze::ZeDeviceBuffer d_bf16_x_{};
  catalyst_ze::ZeDeviceBuffer d_bf16_x_lo_{};
  catalyst_ze::ZeDeviceBuffer d_q8_x_qs_{};
  catalyst_ze::ZeDeviceBuffer d_q8_x_d_{};
  catalyst_ze::ZeDeviceBuffer d_fitq2_xq8_{};
  catalyst_ze::ZeDeviceBuffer d_fitq2_xds_{};
  catalyst_ze::ZeDeviceBuffer d_t5p5_w_i8_{};
  catalyst_ze::ZeDeviceBuffer d_logits_dev_{};
  catalyst_ze::ZeDeviceBuffer d_argmax_dev_{};
  catalyst_ze::ZeDeviceBuffer d_gram_diag_dev_{};
  catalyst_ze::ZeDeviceBuffer d_gram_blk128_dev_{};
  catalyst_ze::ZeDeviceBuffer d_s3_dev_{};
  catalyst_ze::ZeDeviceBuffer d_z3_hidden_{};
  catalyst_ze::ZeDeviceBuffer d_z3_gdp_s_{};
  catalyst_ze::ZeDeviceBuffer d_z3_gdp_conv_{};
  catalyst_ze::ZeDeviceBuffer d_z3_gdp_s_post_{};
  catalyst_ze::ZeDeviceBuffer d_z3_gdp_conv_post_{};
  catalyst_ze::ZeDeviceBuffer d_z3_kv_k_post_{};
  catalyst_ze::ZeDeviceBuffer d_z3_kv_v_post_{};
  catalyst_ze::ZeDeviceBuffer d_opt_ids_dev_{};
  catalyst_ze::ZeDeviceBuffer d_opt_row_ids_dev_{};
  catalyst_ze::ZeDeviceBuffer d_z4_opt_logits_dev_{};
  catalyst_ze::ZeDeviceBuffer d_z3_opt_logits_dev_{};
  catalyst_ze::ZeDeviceBuffer d_z3_full_logits_dev_{};
  catalyst_ze::ZeDeviceBuffer d_slot_gdp_s_ptrs_dev_{};
  catalyst_ze::ZeDeviceBuffer d_slot_gdp_conv_ptrs_dev_{};
  catalyst_ze::ZeDeviceBuffer d_slot_kv_k_ptrs_dev_{};
  catalyst_ze::ZeDeviceBuffer d_slot_kv_v_ptrs_dev_{};
  catalyst_ze::ZeDeviceBuffer d_batch_slots_dev_{};
  catalyst_ze::ZeDeviceBuffer d_batch_pos_dev_{};
  catalyst_ze::ZeDeviceBuffer d_batch_row_idx_dev_{};
  catalyst_ze::ZeDeviceBuffer d_batch_s3_dev_{};
  catalyst_ze::ZeDeviceBuffer d_batch_s4_dev_{};
  catalyst_ze::ZeDeviceBuffer d_batch_h_final_dev_{};
  catalyst_ze::ZeDeviceBuffer d_batch_logits_dev_{};

  // Pinned host USM staging buffers (host RAM, zero GPU VRAM)
  catalyst_ze::ZeDeviceBuffer d_emb_stage_{};
  catalyst_ze::ZeDeviceBuffer d_logits_stage_{};
  catalyst_ze::ZeDeviceBuffer d_argmax_stage_{};
  catalyst_ze::ZeDeviceBuffer d_gram_diag_stage_{};
  catalyst_ze::ZeDeviceBuffer d_gram_blk128_stage_{};
  catalyst_ze::ZeDeviceBuffer d_s3_last_stage_{};
  catalyst_ze::ZeDeviceBuffer d_s4_last_stage_{};
  catalyst_ze::ZeDeviceBuffer d_h_final_stage_{};
  catalyst_ze::ZeDeviceBuffer d_opt_ids_stage_{};
  catalyst_ze::ZeDeviceBuffer d_opt_row_ids_stage_{};
  catalyst_ze::ZeDeviceBuffer d_z4_opt_logits_stage_{};
  catalyst_ze::ZeDeviceBuffer d_z3_opt_logits_stage_{};
  catalyst_ze::ZeDeviceBuffer d_z3_full_logits_stage_{};
  catalyst_ze::ZeDeviceBuffer d_batch_slots_stage_{};
  catalyst_ze::ZeDeviceBuffer d_batch_pos_stage_{};
  catalyst_ze::ZeDeviceBuffer d_batch_row_idx_stage_{};
  catalyst_ze::ZeDeviceBuffer d_batch_s3_stage_{};
  catalyst_ze::ZeDeviceBuffer d_batch_s4_stage_{};
  catalyst_ze::ZeDeviceBuffer d_batch_h_final_stage_{};
  catalyst_ze::ZeDeviceBuffer d_batch_logits_stage_{};
  catalyst_ze::ZeDeviceBuffer d_snap_gdp_s_stage_{};
  catalyst_ze::ZeDeviceBuffer d_snap_gdp_conv_stage_{};

  size_t vram_allocated_bytes_ = 0;
  size_t weights_vram_bytes_ = 0;
  size_t kv_vram_bytes_ = 0;
  size_t gdp_vram_bytes_ = 0;
  size_t scratch_vram_bytes_ = 0;
  size_t layer_k_bytes_ = 0;
  size_t layer_v_bytes_ = 0;
};

}  // namespace kps::keel::dory2
