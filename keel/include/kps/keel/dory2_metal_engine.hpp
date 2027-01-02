// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// KPS Keel — Clean-Room Catalyst-Metal (Apple Silicon Metal 3.1 / UMA)
// Dory 2.0 (Dory2ForCausalLM / Tetractys v4) Inference Engine.
//
// Supports:
//   * Stock BF16 safetensors (model-00001/00002-of-00002.safetensors)
//   * Raw F32 per-tensor weights directory (--weights-f32-dir + --stock-fallback)
//   * Native "FTQ2" (T1p5/T2/T2p5/T3/T3p5/T5p5 + SUH Hadamard-128) + Q8_0 SOA +
//     Q6_K + BF16 GGUF + DNA Helix-r32 (<name>.helix_v / <name>.helix_u)
//   * Elastic Latent Recurrence K in {1, 2, 3, 4} with host-precomputed loop conditioning
//   * Zero-copy Apple Silicon UMA (MTLResourceStorageModeShared) — zero staging copies
//   * High-concurrency multi-slot FP16 KV cache (15 virtual layers) & FP32 GDP state
//     (56 virtual layers) supporting 32–64+ concurrent lanes (--slots 32/48/64, --ctx 8192)
//   * Hardware AMX simdgroup_half8x8 -> float8x8 (exact int8xint8 FITQ2 + FA2 prefill)
//     and simdgroup_float8x8 (BF16 + Q8_0) batched GEMMs
//   * All 3 Serving-Engine API Primitives:
//       1. dory_telemetry (z4_options, loop_delta_norm, cos_s3_s4, zero-mutation z3_full_options)
//       2. Two-point causal state snapshot / rewind (GDP-only 49.2 MiB, zero KV copy)
//       3. Post-</think> verdict_option_logits support
//   * Exact host FP32 parity verification (K=1 & K=4), KLD/PPL witness evaluation, and
//     per-matrix block-128 + diagonal Hessian collection across K=1..4 loops.
//
// Zero external ML frameworks (system Metal.framework + Foundation.framework only).
// Header-only C++20.

#pragma once

#include "kps/keel/catalyst_metal_runtime.hpp"
#include "kps/keel/dory2_arch.hpp"
#include "kps/keel/dory2_biweave_adapter.hpp"
#include "kps/keel/dory2_gdp.hpp"
#include "kps/keel/dory2_loop.hpp"
#include "kps/keel/dory2_relu2_equalize_and_sensitivity.hpp"
#include "kps/keel/dory2_shard.hpp"
#include "kps/keel/dory2_stock_sequence.hpp"
#include "kps/keel/muse_fitq2_kernels.hpp"

#if defined(__APPLE__)
#include <mach-o/dyld.h>
#endif

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <memory>
#include <numeric>
#include <span>
#include <sstream>
#include <string>
#include <string_view>
#include <thread>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

namespace kps::keel::dory2 {

// ---------------------------------------------------------------------------
// 1. Device Weight Structures (Metal UMA Buffers)
// ---------------------------------------------------------------------------

struct MetalDeviceMatrix {
  MatrixKind kind = MatrixKind::BF16;
  uint32_t rows = 0;
  uint32_t cols = 0;
  catalyst_metal::MetalUmaAlloc data{};    // BF16 weights, Q8_0 SOA W_qs, or FTQ2 tiles
  catalyst_metal::MetalUmaAlloc scales{};  // Q8_0 SOA W_d (FP16) or FTQ2 s_eff (FP32)
  catalyst_metal::MetalUmaAlloc suh{};     // FTQ2 suh_bits[cols/8] (optional)
  uint8_t fitq2_code_id = 0;
  float fitq2_centre = 0.0f;
  bool fitq2_has_suh = false;
  bool fitq2_unpacked_i8 = false;            // Pre-unpacked T5P5 -> coalesced int8_t[rows, cols]
  uint64_t fitq2_suh_hash = 0;
  std::vector<uint8_t> fitq2_suh_host;
  uint32_t helix_rank = 0;                   // Optional DNA Helix rank-r BF16 residual strand (0 = off)
  catalyst_metal::MetalUmaAlloc helix_v{};   // [rank, cols] BF16 ("<name>.helix_v")
  catalyst_metal::MetalUmaAlloc helix_u{};   // [rows, rank] BF16 ("<name>.helix_u")

  [[nodiscard]] bool valid() const noexcept { return data.valid() && rows > 0 && cols > 0; }
};

// ---------------------------------------------------------------------------
// 2. Clean-Room Catalyst-Metal Dory 2.0 Engine (Apple Silicon Metal 3.1 UMA)
// ---------------------------------------------------------------------------

class Dory2MetalEngine {
 public:
  static constexpr bool kSupportsCausalRewind = true;
  static constexpr bool kSupportsLoopTelemetry = true;

  Dory2MetalEngine() = default;
  ~Dory2MetalEngine() { shutdown(); }
  Dory2MetalEngine(const Dory2MetalEngine&) = delete;
  Dory2MetalEngine& operator=(const Dory2MetalEngine&) = delete;

  // Locate metal_dory2.metal via override, env var, executable-relative, or default paths.
  [[nodiscard]] static std::string find_default_metal_src(const std::string& override_path = "") {
    std::error_code ec;
    auto check_path = [&](const std::filesystem::path& p) -> std::string {
      if (p.empty()) return {};
      if (std::filesystem::is_regular_file(p, ec)) return p.string();
      if (std::filesystem::is_directory(p, ec)) {
        const auto f = p / "metal_dory2.metal";
        if (std::filesystem::is_regular_file(f, ec)) return f.string();
      }
      return {};
    };
    if (!override_path.empty()) {
      if (auto hit = check_path(override_path); !hit.empty()) return hit;
    }
    if (const char* env_src = std::getenv("ANNUL_DORY2_METAL_SRC"); env_src && *env_src) {
      if (auto hit = check_path(env_src); !hit.empty()) return hit;
    }
    if (const char* env_dir = std::getenv("ANNUL_CATALYST_METAL_DIR"); env_dir && *env_dir) {
      if (auto hit = check_path(env_dir); !hit.empty()) return hit;
    }
#if defined(__APPLE__)
    {
      uint32_t sz = 0u;
      (void)_NSGetExecutablePath(nullptr, &sz);
      if (sz > 0u) {
        std::string buf(sz, '\0');
        if (_NSGetExecutablePath(buf.data(), &sz) == 0) {
          const auto exe = std::filesystem::weakly_canonical(
              std::filesystem::path(buf.c_str()), ec);
          const auto exe_dir = (ec ? std::filesystem::path(buf.c_str()) : exe).parent_path();
          const std::array<std::filesystem::path, 5> rels = {
              exe_dir / "metal_dory2.metal",
              exe_dir / "metal" / "metal_dory2.metal",
              exe_dir / "keel" / "src" / "metal" / "metal_dory2.metal",
              exe_dir.parent_path() / "keel" / "src" / "metal" / "metal_dory2.metal",
              exe_dir.parent_path().parent_path() / "keel" / "src" / "metal" / "metal_dory2.metal",
          };
          for (const auto& c : rels) {
            if (auto hit = check_path(c); !hit.empty()) return hit;
          }
        }
      }
    }
#endif
#if defined(ANNUL_CATALYST_METAL_DEFAULT_DIR)
    if (auto hit = check_path(ANNUL_CATALYST_METAL_DEFAULT_DIR); !hit.empty()) return hit;
#endif
    if (auto hit = check_path("keel/src/metal/metal_dory2.metal"); !hit.empty()) return hit;
    return {};
  }

  // Primary lifecycle entrypoints (1-for-1 with Dory2ZeEngine / Dory2AqlEngine).
  [[nodiscard]] bool init(const Dory2MetalConfig& cfg, std::string& err) {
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
      err = "dory2-metal: --loops must be in 1..4";
      return false;
    }
    if (opts_.num_slots < 1 || opts_.max_ctx < 16 || opts_.max_chunk < 1) {
      err = "dory2-metal: invalid slots / ctx / chunk parameters";
      return false;
    }
    if (opts_.elastic_kv && !dory2_is_tq_kv(opts_.kv_quant)) {
      err = "dory2-metal: elastic_kv requires kv_quant == BlendQ or TQ8";
      return false;
    }

    // 1. Open requested weight source(s).
    cfg_ = Config{};
    cfg_.layer_types = default_dory2_layer_types();

    if (!opts_.gguf_path.empty()) {
      gguf_file_ = std::make_unique<muse_exl3::MixAGgufFile>();
      if (!gguf_file_->open(opts_.gguf_path, err)) {
        err = "dory2-metal: failed to open GGUF: " + err;
        gguf_file_.reset();
        return false;
      }
      source_mode_ = SourceMode::Gguf;
    } else if (!opts_.weights_f32_dir.empty()) {
      if (!std::filesystem::is_directory(opts_.weights_f32_dir)) {
        err = "dory2-metal: weights-f32-dir not found: " + opts_.weights_f32_dir;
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
      err = "dory2-metal: must specify --model, --gguf, or --weights-f32-dir";
      return false;
    }

    // 2. Initialize Catalyst-Metal device and compile metal_dory2.metal (or load .metallib).
    dev_ = std::make_unique<catalyst_metal::MetalDevice>();
    if (!dev_->init(opts_.device_ordinal, err)) {
      shutdown();
      return false;
    }
    if (opts_.max_vram_mib == 0u) {
      const uint64_t rec = dev_->recommended_max_working_set_bytes();
      opts_.max_vram_mib = (rec > 0u) ? static_cast<size_t>(rec / (1024ull * 1024ull)) : 65536u;
    }

    // Wave-2 Roofline Default: keep native 6.00-bpw T5P5 tiles (-25.0% DRAM weight traffic vs
    // 8.00-bpw unpacked INT8) now that 4-way T5P5 quad GEMV & M8_AMX quad GEMM fuse shared-input
    // projections natively! Override via ANNUL_DORY2_PREUNPACK_I8=1.
    preunpack_i8_ = false;
    if (const char* env_pu = std::getenv("ANNUL_DORY2_PREUNPACK_I8"); env_pu && *env_pu) {
      preunpack_i8_ = (env_pu[0] == '1');
    }
    kprof_enabled_ = false;
    if (const char* env_kp = std::getenv("ANNUL_DORY2_METAL_KPROF"); env_kp && env_kp[0] == '1') {
      kprof_enabled_ = true;
    }
    lora_1tg_ = false;
    if (const char* env_l1 = std::getenv("ANNUL_DORY2_LORA_1TG"); env_l1 && env_l1[0] == '1') {
      lora_1tg_ = true;
    }
    // Wave-2 Roofline Default: enable 0-ULP 8-bucket Hardware AMX for M=2..8 verify (2.15x faster!).
    m8_amx_ = true;
    if (const char* env_m8 = std::getenv("ANNUL_DORY2_M8_AMX"); env_m8 && *env_m8) {
      m8_amx_ = (env_m8[0] != '0');
    }
    elr_reuse_enabled_ = true;
    if (const char* env_elr = std::getenv("ANNUL_DORY2_ELR_REUSE"); env_elr && *env_elr) {
      elr_reuse_enabled_ = (env_elr[0] != '0');
    }
    q8_exact_gemm_ = true;
    if (const char* env_q8 = std::getenv("ANNUL_DORY2_Q8_H8"); env_q8 && env_q8[0] == '1') {
      q8_exact_gemm_ = false;
    }
    wy32_enabled_ = true;
    wy32_min_len_ = 2048u;
    if (const char* env_wy = std::getenv("ANNUL_DORY2_WY32"); env_wy && *env_wy) {
      if (env_wy[0] == '0') wy32_enabled_ = false;
      else if (env_wy[0] == '1') { wy32_enabled_ = true; wy32_min_len_ = 16u; }
    }
    if (const char* env_wyt = std::getenv("ANNUL_DORY2_WY32_MIN_T"); env_wyt && *env_wyt) {
      const long v = std::strtol(env_wyt, nullptr, 10);
      if (v >= 16) wy32_min_len_ = static_cast<uint32_t>(v);
    }

    if (!load_dory2_metal_module(err)) {
      shutdown();
      return false;
    }
    if (!resolve_kernels(err)) {
      shutdown();
      return false;
    }
    burst_ = std::make_unique<catalyst_metal::MetalBurstBuilder>(*dev_);

    // 3. Build layer & virtual-state index maps.
    build_layer_maps();

    // 4. Keep embed_tokens on host (zero Metal UMA slab overhead).
    if (!bind_host_embeddings(err)) {
      shutdown();
      return false;
    }

    // 5. Precompute loop-conditioning vectors and global seam modulations on host (K=1..4).
    if (!precompute_conditioning_and_seam(err)) {
      shutdown();
      return false;
    }

    // 6. Upload model weights (BF16 / Q8_0 SOA / FTQ2 + Helix-r32) into UMA shared buffers.
    if (!upload_model_weights(err)) {
      shutdown();
      return false;
    }

    // 7. Allocate per-slot KV caches, GDP states, and zero-copy UMA execution scratch.
    if (!allocate_runtime_state(err)) {
      shutdown();
      return false;
    }

    loaded_ = true;
    // Warm up Metal PSOs, AMX pipelines, GPU clocks & residency tables before first request!
    if (!warmup_metal_pipelines(err)) {
      shutdown();
      return false;
    }
    return true;
  }

  [[nodiscard]] bool warmup_metal_pipelines(std::string& err) {
    if (!loaded_ || slots_.empty()) return true;
    const int32_t warm_cap =
        is_elastic_kv() ? std::min(opts_.max_ctx, kv_pool_.total_tokens()) : opts_.max_ctx;
    if (warm_cap >= 20 && cfg_.vocab_size > 16) {
      std::array<int32_t, 16> warm_toks{};
      for (int32_t i = 0; i < 16; ++i) warm_toks[static_cast<size_t>(i)] = (i + 1) % cfg_.vocab_size;
      DoryTelemetryResult dummy_tel{};
      const std::array<int32_t, 2> warm_opts = {1, 2};
      if (!forward_tokens_with_telemetry(0, warm_toks, opts_.default_loops, warm_opts,
                                         false, nullptr, &dummy_tel, err)) {
        return false;
      }
      int32_t nxt = 0;
      if (!decode_token_argmax(0, warm_toks[0], opts_.default_loops, nxt, err)) {
        return false;
      }
      return reset_slot(0, err);
    }
    if (!k_zero_f32_ || !d_argmax_dev_.valid()) return true;
    return enqueue_kernel(k_zero_f32_, 1u, 1u, 1u, 64u, 1u, 1u, err,
                          MetalPtr{d_argmax_dev_.gpu_addr}, 64u) &&
           flush_burst(true, err);
  }

  void shutdown() noexcept {
    loaded_ = false;
    if (burst_) {
      burst_->reset();
      burst_.reset();
    }
    if (dev_ && dev_->is_initialized()) {
      std::string dummy_err;
      (void)dev_->synchronize(dummy_err);
      for (auto& kv : snapshots_) free_snapshot(kv.second);
      snapshots_.clear();

      free_matrix(lm_head_);
      free_matrix(state_update_proj_w_);
      free_uma_buf(state_update_proj_b_);
      free_uma_buf(state_update_base_alpha_);
      free_uma_buf(seam_entry_norm_);
      free_uma_buf(norm_f_);
      free_uma_buf(seam_entry_gamma_);
      free_uma_buf(seam_entry_beta_);
      free_uma_buf(seam_input_mix_);
      free_uma_buf(seam_exit_gate_);

      for (auto& lw : layers_) {
        free_uma_buf(lw.norm_w);
        free_matrix(lw.q_proj);
        free_matrix(lw.k_proj);
        free_matrix(lw.v_proj);
        free_matrix(lw.o_proj);
        free_matrix(lw.z_proj);
        free_matrix(lw.a_proj);
        free_matrix(lw.b_proj);
        free_matrix(lw.up_proj);
        free_matrix(lw.down_proj);
        free_uma_buf(lw.conv_w);
        free_uma_buf(lw.a_log);
        free_uma_buf(lw.dt_bias);
        free_uma_buf(lw.gdp_norm_w);
        free_matrix(lw.cond_down_proj);
        free_matrix(lw.cond_up_proj);
        free_uma_buf(lw.cond_gamma);
        free_uma_buf(lw.cond_beta);
        free_uma_buf(lw.cond_gate);
        free_uma_buf(lw.cond_adapter_gate);
      }
      layers_.clear();

      for (auto& sl : slots_) {
        free_uma_buf(sl.k_cache);
        free_uma_buf(sl.v_cache);
        free_uma_buf(sl.gdp_s);
        free_uma_buf(sl.gdp_conv);
      }
      slots_.clear();
      free_uma_buf(k_pool_);
      free_uma_buf(v_pool_);
      free_uma_buf(d_page_table_);
      kv_pool_.reset();

      free_uma_buf(d_hidden_);
      free_uma_buf(d_h_in_);
      free_uma_buf(d_state_);
      free_uma_buf(d_loop_input_);
      free_uma_buf(d_normed_);
      free_uma_buf(d_x_hat_);
      free_uma_buf(d_adapter_);
      free_uma_buf(d_helix_mid_);
      free_uma_buf(d_mixer_out_);
      free_uma_buf(d_mlp_buf_);
      free_uma_buf(d_conv_raw_);
      free_uma_buf(d_conv_out_);
      free_uma_buf(d_q_norm_);
      free_uma_buf(d_k_norm_);
      free_uma_buf(d_a_raw_);
      free_uma_buf(d_b_raw_);
      free_uma_buf(d_decay_);
      free_uma_buf(d_beta_);
      free_uma_buf(d_z_buf_);
      free_uma_buf(d_readout_);
      free_uma_buf(d_q_attn_);
      free_uma_buf(d_k_attn_);
      free_uma_buf(d_v_attn_);
      free_uma_buf(d_attn_out_);
      free_uma_buf(d_q8_x_qs_);
      free_uma_buf(d_q8_x_d_);
      free_uma_buf(d_fitq2_xq8_);
      free_uma_buf(d_fitq2_xds_);
      free_uma_buf(d_t5p5_w_i8_);
      free_uma_buf(d_logits_dev_);
      free_uma_buf(d_argmax_dev_);
      free_uma_buf(d_gram_diag_dev_);
      free_uma_buf(d_gram_blk128_dev_);
      free_uma_buf(d_s3_dev_);
      free_uma_buf(d_s4_dev_);
      free_uma_buf(d_l37_dev_);
      free_uma_buf(d_z3_hidden_);
      free_uma_buf(d_z3_gdp_s_);
      free_uma_buf(d_z3_gdp_conv_);
      free_uma_buf(d_z3_gdp_s_post_);
      free_uma_buf(d_z3_gdp_conv_post_);
      free_uma_buf(d_z3_kv_k_post_);
      free_uma_buf(d_z3_kv_v_post_);
      free_uma_buf(d_opt_ids_dev_);
      free_uma_buf(d_opt_row_ids_dev_);
      free_uma_buf(d_z4_opt_logits_dev_);
      free_uma_buf(d_z3_opt_logits_dev_);
      free_uma_buf(d_z3_full_logits_dev_);
      free_uma_buf(d_slot_gdp_s_ptrs_dev_);
      free_uma_buf(d_slot_gdp_conv_ptrs_dev_);
      free_uma_buf(d_slot_kv_k_ptrs_dev_);
      free_uma_buf(d_slot_kv_v_ptrs_dev_);
      free_uma_buf(d_batch_slots_dev_);
      free_uma_buf(d_batch_pos_dev_);
      free_uma_buf(d_batch_row_idx_dev_);
      free_uma_buf(d_packed_slices_dev_);
      free_uma_buf(d_batch_s3_dev_);
      free_uma_buf(d_batch_s4_dev_);
      free_uma_buf(d_batch_h_final_dev_);
      free_uma_buf(d_batch_logits_dev_);
      free_uma_buf(d_gdp_qk_small_);
      free_uma_buf(d_wy32_tasks_);
      free_uma_buf(d_wy32_slice_base_);
      free_uma_buf(d_wy32_kk_);
      free_uma_buf(d_wy32_qk_);
      free_uma_buf(d_wy32_u_);
      free_uma_buf(d_wy32_w_);
      free_uma_buf(d_spec_h_in_);
      free_uma_buf(d_spec_in_gdp_s_);
      free_uma_buf(d_spec_in_gdp_conv_);
      free_uma_buf(d_spec_rec_out_gdp_s_);
      free_uma_buf(d_spec_rec_out_gdp_conv_);
      wy32_cap_chunks_ = 0u;
      wy32_cap_slices_ = 0u;
      wy32_total_chunks_ = 0u;

      mod_.unload();
      dev_->shutdown();
    }
    dev_.reset();
    vram_allocated_bytes_ = 0;
    weights_vram_bytes_ = 0;
    kv_vram_bytes_ = 0;
    gdp_vram_bytes_ = 0;
    scratch_vram_bytes_ = 0;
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
  [[nodiscard]] biweave_gpu::BiweaveGpuOptions make_biweave_gpu_opts() const {
    biweave_gpu::BiweaveGpuOptions g{};
    g.backend = biweave_gpu::BiweaveGpuBackend::Metal;
    g.require_gpu = false;
    const std::string src_path = find_default_metal_src(opts_.metal_src_path);
    if (!src_path.empty()) {
      g.module_path = std::filesystem::path(src_path).parent_path().string();
    }
    return g;
  }
  [[nodiscard]] bool load_biweave_vision_model(
      const std::filesystem::path& trunk_path,
      const std::filesystem::path& projector_path,
      int32_t max_image_tokens,
      std::string& err) {
    return biweave_mm_.load_biweave_vision_model(
        trunk_path, projector_path, max_image_tokens, cfg_.hidden_size, err,
        make_biweave_gpu_opts());
  }
  [[nodiscard]] bool load_biweave_audio_model(
      const std::filesystem::path& trunk_path,
      const std::filesystem::path& projector_path,
      std::string& err) {
    return biweave_mm_.load_biweave_audio_model(
        trunk_path, projector_path, cfg_.hidden_size, err, make_biweave_gpu_opts());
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
  [[nodiscard]] bool supports_snapshots() const noexcept { return true; }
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

  [[nodiscard]] std::string device_name() const {
    if (!dev_ || !dev_->is_initialized()) return "uninitialized";
    return dev_->device_name() + " (Catalyst-Metal " + dev_->arch_name() + ", UMA)";
  }

  [[nodiscard]] int32_t slot_pos(int32_t slot) const noexcept {
    return (slot >= 0 && slot < static_cast<int32_t>(slots_.size())) ? slots_[slot].pos : 0;
  }

  [[nodiscard]] bool compute_embed_tokens_rms(
      size_t sample_rows, float& out_rms, std::string& err) const {
    if (!loaded_) {
      err = "dory2-metal: engine not loaded";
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
      err = "dory2-metal: invalid slot index";
      return false;
    }
    auto& sl = slots_[slot];
    sl.pos = 0;
    spec_clear_checkpoint(slot);
    if (!erase_slot_snapshots(slot, err)) return false;
    if (is_elastic_kv()) {
      if (!flush_burst(true, err)) return false;
      if (kv_pool_.release_slot(slot)) sync_slot_page_table_row(slot);
    }
    const uint32_t n_s = static_cast<uint32_t>(kNumVirtualGdp * kGdpSFloats);
    const uint32_t n_c = static_cast<uint32_t>(kNumVirtualGdp * kGdpConvFloats);
    if (!enqueue_kernel(k_zero_f32_, (n_s + 1023u) / 1024u, 1u, 1u, 256u, 1u, 1u, err,
                        MetalPtr{sl.gdp_s.gpu_addr}, n_s) ||
        !enqueue_kernel(k_zero_f32_, (n_c + 1023u) / 1024u, 1u, 1u, 256u, 1u, 1u, err,
                        MetalPtr{sl.gdp_conv.gpu_addr}, n_c)) {
      return false;
    }
    return flush_burst(true, err);
  }

  // -------------------------------------------------------------------------
  // Primitive 2: Two-Point Causal State Snapshot & Rewind (UMA GPU-Resident, 0 KV copy)
  // -------------------------------------------------------------------------
  [[nodiscard]] bool snapshot_slot(
      int32_t slot, const std::string& snapshot_id, int32_t& out_pos, std::string& err) {
    if (!loaded_ || slot < 0 || slot >= static_cast<int32_t>(slots_.size())) {
      err = "dory2-metal: invalid slot index";
      return false;
    }
    if (snapshot_id.empty()) {
      err = "dory2-metal: snapshot_id must be non-empty";
      return false;
    }

    auto& sl = slots_[slot];
    const uint32_t n_s = static_cast<uint32_t>(kNumVirtualGdp * kGdpSFloats);
    const uint32_t n_c = static_cast<uint32_t>(kNumVirtualGdp * kGdpConvFloats);
    const size_t bytes_s = static_cast<size_t>(n_s) * sizeof(float);
    const size_t bytes_c = static_cast<size_t>(n_c) * sizeof(float);

    // Fast path 1: reuse existing UMA snapshot buffers in-place (0 alloc/free, GPU copy).
    if (const auto it = snapshots_.find(snapshot_id); it != snapshots_.end() && it->second.on_device) {
      auto& snap = it->second;
      snap.slot = slot;
      snap.pos = sl.pos;
      if (!enqueue_kernel(k_copy_f32_, (n_s + 1023u) / 1024u, 1u, 1u, 256u, 1u, 1u, err,
                          MetalPtr{sl.gdp_s.gpu_addr}, MetalPtr{snap.gdp_s_dev.gpu_addr}, n_s) ||
          !enqueue_kernel(k_copy_f32_, (n_c + 1023u) / 1024u, 1u, 1u, 256u, 1u, 1u, err,
                          MetalPtr{sl.gdp_conv.gpu_addr}, MetalPtr{snap.gdp_conv_dev.gpu_addr}, n_c)) {
        return false;
      }
      out_pos = snap.pos;
      return true;
    }

    // Flush active burst BEFORE dynamically allocating new MTLBuffers so the next encoder
    // binds all active slabs via useResources.
    if (!flush_burst(true, err)) return false;

    const size_t aligned_s = std::max<size_t>((bytes_s + 4095u) & ~size_t{4095u}, 4096u);
    const size_t aligned_c = std::max<size_t>((bytes_c + 4095u) & ~size_t{4095u}, 4096u);
    const size_t cap_bytes = vram_budget_bytes();
    if (cap_bytes == 0u || vram_allocated_bytes_ + aligned_s + aligned_c <= cap_bytes) {
      catalyst_metal::MetalUmaAlloc s_dev{}, c_dev{};
      std::string alloc_err;
      if (alloc_uma_buf(bytes_s, s_dev, alloc_err, &scratch_vram_bytes_) &&
          alloc_uma_buf(bytes_c, c_dev, alloc_err, &scratch_vram_bytes_)) {
        if (const auto it = snapshots_.find(snapshot_id); it != snapshots_.end()) {
          free_snapshot(it->second);
        }
        SlotSnapshot snap{};
        snap.slot = slot;
        snap.pos = sl.pos;
        snap.on_device = true;
        snap.gdp_s_dev = s_dev;
        snap.gdp_conv_dev = c_dev;
        if (!enqueue_kernel(k_copy_f32_, (n_s + 1023u) / 1024u, 1u, 1u, 256u, 1u, 1u, err,
                            MetalPtr{sl.gdp_s.gpu_addr}, MetalPtr{snap.gdp_s_dev.gpu_addr}, n_s) ||
            !enqueue_kernel(k_copy_f32_, (n_c + 1023u) / 1024u, 1u, 1u, 256u, 1u, 1u, err,
                            MetalPtr{sl.gdp_conv.gpu_addr}, MetalPtr{snap.gdp_conv_dev.gpu_addr}, n_c)) {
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
        free_uma_buf(s_dev);
      }
      if (c_dev.valid()) {
        const size_t sz = c_dev.size;
        vram_allocated_bytes_ = (vram_allocated_bytes_ >= sz) ? (vram_allocated_bytes_ - sz) : 0u;
        scratch_vram_bytes_ = (scratch_vram_bytes_ >= sz) ? (scratch_vram_bytes_ - sz) : 0u;
        free_uma_buf(c_dev);
      }
    }

    // Host-vector fallback if UMA working-set cap would be exceeded (already synced above).
    if (const auto it = snapshots_.find(snapshot_id); it != snapshots_.end()) {
      free_snapshot(it->second);
    }
    SlotSnapshot snap{};
    snap.slot = slot;
    snap.pos = sl.pos;
    snap.gdp_s.resize(n_s);
    snap.gdp_conv.resize(n_c);
    std::memcpy(snap.gdp_s.data(), sl.gdp_s.host_ptr, bytes_s);
    std::memcpy(snap.gdp_conv.data(), sl.gdp_conv.host_ptr, bytes_c);
    out_pos = snap.pos;
    snapshots_[snapshot_id] = std::move(snap);
    return true;
  }

  bool erase_snapshot(std::string_view snapshot_id) noexcept {
    const auto it = snapshots_.find(std::string(snapshot_id));
    if (it == snapshots_.end()) return false;
    if (it->second.on_device && dev_) {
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
      err = "dory2-metal: invalid slot index";
      return false;
    }
    spec_clear_checkpoint(slot);
    const auto it = snapshots_.find(snapshot_id);
    if (it == snapshots_.end()) {
      err = "dory2-metal: unknown snapshot_id: " + snapshot_id;
      return false;
    }
    const auto& snap = it->second;
    auto& sl = slots_[slot];
    if (snap.slot != slot) {
      err = "dory2-metal: snapshot '" + snapshot_id + "' belongs to slot " +
            std::to_string(snap.slot) + ", cannot rewind slot " + std::to_string(slot);
      return false;
    }
    if (sl.pos < snap.pos) {
      err = "dory2-metal: slot " + std::to_string(slot) + " pos (" + std::to_string(sl.pos) +
            ") is behind snapshot '" + snapshot_id + "' pos (" + std::to_string(snap.pos) +
            "); KV prefix no longer matches";
      return false;
    }

    if (snap.on_device) {
      if (is_elastic_kv()) {
        if (!flush_burst(true, err)) return false;
        if (kv_pool_.truncate_slot(slot, snap.pos)) sync_slot_page_table_row(slot);
      }
      const uint32_t n_s = static_cast<uint32_t>(kNumVirtualGdp * kGdpSFloats);
      const uint32_t n_c = static_cast<uint32_t>(kNumVirtualGdp * kGdpConvFloats);
      if (!enqueue_kernel(k_copy_f32_, (n_s + 1023u) / 1024u, 1u, 1u, 256u, 1u, 1u, err,
                          MetalPtr{snap.gdp_s_dev.gpu_addr}, MetalPtr{sl.gdp_s.gpu_addr}, n_s) ||
          !enqueue_kernel(k_copy_f32_, (n_c + 1023u) / 1024u, 1u, 1u, 256u, 1u, 1u, err,
                          MetalPtr{snap.gdp_conv_dev.gpu_addr}, MetalPtr{sl.gdp_conv.gpu_addr}, n_c)) {
        return false;
      }
      sl.pos = snap.pos;
      out_pos = snap.pos;
      return true;
    }

    if (!flush_burst(true, err)) return false;
    if (is_elastic_kv() && kv_pool_.truncate_slot(slot, snap.pos)) {
      sync_slot_page_table_row(slot);
    }
    std::memcpy(sl.gdp_s.host_ptr, snap.gdp_s.data(), snap.gdp_s.size() * sizeof(float));
    std::memcpy(sl.gdp_conv.host_ptr, snap.gdp_conv.data(), snap.gdp_conv.size() * sizeof(float));
    sl.pos = snap.pos;
    out_pos = snap.pos;
    return true;
  }

  [[nodiscard]] bool restore_slot(
      int32_t slot, const std::string& snapshot_id, int32_t& out_pos, std::string& err) {
    return rewind_slot(slot, snapshot_id, out_pos, err);
  }

  // -------------------------------------------------------------------------
  // Wave A Shared-Prefix Slot Clone (Copies [0..src.pos) KV + GDP in ONE concurrent burst)
  // -------------------------------------------------------------------------
  [[nodiscard]] bool clone_slot_prefix(int32_t src_slot, int32_t dst_slot, std::string& err) {
    if (!loaded_) {
      err = "dory2-metal: engine not loaded";
      return false;
    }
    const int32_t n_slots = static_cast<int32_t>(slots_.size());
    if (src_slot < 0 || src_slot >= n_slots || dst_slot < 0 || dst_slot >= n_slots) {
      err = "dory2-metal: invalid slot index in clone_slot_prefix";
      return false;
    }
    if (src_slot == dst_slot) {
      err = "dory2-metal: clone_slot_prefix requires src_slot != dst_slot";
      return false;
    }
    if (!erase_slot_snapshots(dst_slot, err)) return false;

    const auto& src = slots_[static_cast<size_t>(src_slot)];
    auto& dst = slots_[static_cast<size_t>(dst_slot)];
    const int32_t pos = src.pos;

    if (is_elastic_kv()) {
      const size_t need_pages =
          (pos > 0) ? static_cast<size_t>((pos + kDory2KvPageTokens - 1) / kDory2KvPageTokens) : 0u;
      if (kv_pool_.slot_pages(dst_slot).size() > need_pages) {
        if (!flush_burst(true, err)) return false;
      }
      const bool trunc_dirty = kv_pool_.truncate_slot(dst_slot, pos);
      bool alloc_dirty = false;
      if (!kv_pool_.ensure_pages(dst_slot, pos, alloc_dirty, err)) {
        if (trunc_dirty) sync_slot_page_table_row(dst_slot);
        return false;
      }
      if (trunc_dirty || alloc_dirty) sync_slot_page_table_row(dst_slot);
    }

    const uint32_t n_s = static_cast<uint32_t>(kNumVirtualGdp * kGdpSFloats);
    const uint32_t n_c = static_cast<uint32_t>(kNumVirtualGdp * kGdpConvFloats);
    if (!enqueue_kernel(k_copy_f32_, (n_s + 1023u) / 1024u, 1u, 1u, 256u, 1u, 1u, err,
                        MetalPtr{src.gdp_s.gpu_addr}, MetalPtr{dst.gdp_s.gpu_addr}, n_s) ||
        !enqueue_kernel_nb(k_copy_f32_, (n_c + 1023u) / 1024u, 1u, 1u, 256u, 1u, 1u, err,
                           MetalPtr{src.gdp_conv.gpu_addr}, MetalPtr{dst.gdp_conv.gpu_addr}, n_c)) {
      return false;
    }

    if (pos > 0) {
      if (is_elastic_kv()) {
        const int32_t n_pages = (pos + kDory2KvPageTokens - 1) / kDory2KvPageTokens;
        const int32_t* src_pt = kv_pool_.slot_row(src_slot);
        const int32_t* dst_pt = kv_pool_.slot_row(dst_slot);
        const size_t page_k_bytes = static_cast<size_t>(kDory2KvPageTokens) * kv_k_row_bytes();
        const size_t page_v_bytes = static_cast<size_t>(kDory2KvPageTokens) * kv_v_row_bytes();
        for (int32_t lp = 0; lp < n_pages;) {
          const int32_t src_pp = src_pt[lp];
          const int32_t dst_pp = dst_pt[lp];
          if (src_pp < 0 || dst_pp < 0) {
            err = "dory2-metal: unmapped KV page in clone_slot_prefix";
            return false;
          }
          int32_t run = 1;
          while (lp + run < n_pages &&
                 src_pt[lp + run] == src_pp + run &&
                 dst_pt[lp + run] == dst_pp + run) {
            ++run;
          }
          const uint32_t k_f32 = static_cast<uint32_t>(static_cast<size_t>(run) * (page_k_bytes / 4u));
          const uint32_t v_f32 = static_cast<uint32_t>(static_cast<size_t>(run) * (page_v_bytes / 4u));
          const uint32_t k_gx = (k_f32 + 1023u) / 1024u;
          const uint32_t v_gx = (v_f32 + 1023u) / 1024u;
          const size_t src_k_pg = static_cast<size_t>(src_pp) * page_k_bytes;
          const size_t dst_k_pg = static_cast<size_t>(dst_pp) * page_k_bytes;
          const size_t src_v_pg = static_cast<size_t>(src_pp) * page_v_bytes;
          const size_t dst_v_pg = static_cast<size_t>(dst_pp) * page_v_bytes;
          for (int32_t v = 0; v < kNumVirtualAttn; ++v) {
            const size_t k_off = static_cast<size_t>(v) * layer_k_bytes_;
            const size_t v_off = static_cast<size_t>(v) * layer_v_bytes_;
            if (!enqueue_kernel_nb(k_copy_f32_, k_gx, 1u, 1u, 256u, 1u, 1u, err,
                                   MetalPtr{k_pool_.gpu_addr + k_off + src_k_pg},
                                   MetalPtr{k_pool_.gpu_addr + k_off + dst_k_pg}, k_f32) ||
                !enqueue_kernel_nb(k_copy_f32_, v_gx, 1u, 1u, 256u, 1u, 1u, err,
                                   MetalPtr{v_pool_.gpu_addr + v_off + src_v_pg},
                                   MetalPtr{v_pool_.gpu_addr + v_off + dst_v_pg}, v_f32)) {
              return false;
            }
          }
          lp += run;
        }
      } else {
        const uint32_t k_f32 = static_cast<uint32_t>(static_cast<size_t>(pos) * (kv_k_row_bytes() / 4u));
        const uint32_t v_f32 = static_cast<uint32_t>(static_cast<size_t>(pos) * (kv_v_row_bytes() / 4u));
        const uint32_t k_gx = (k_f32 + 1023u) / 1024u;
        const uint32_t v_gx = (v_f32 + 1023u) / 1024u;
        for (int32_t v = 0; v < kNumVirtualAttn; ++v) {
          const size_t k_off = static_cast<size_t>(v) * layer_k_bytes_;
          const size_t v_off = static_cast<size_t>(v) * layer_v_bytes_;
          if (!enqueue_kernel_nb(k_copy_f32_, k_gx, 1u, 1u, 256u, 1u, 1u, err,
                                 MetalPtr{src.k_cache.gpu_addr + k_off},
                                 MetalPtr{dst.k_cache.gpu_addr + k_off}, k_f32) ||
              !enqueue_kernel_nb(k_copy_f32_, v_gx, 1u, 1u, 256u, 1u, 1u, err,
                                 MetalPtr{src.v_cache.gpu_addr + v_off},
                                 MetalPtr{dst.v_cache.gpu_addr + v_off}, v_f32)) {
            return false;
          }
        }
      }
    }

    dst.pos = pos;
    return true;
  }

  // -------------------------------------------------------------------------
  // Primitive 1 & Core Forward: Multimodal Sequence + Optional DoryTelemetry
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
      err = "dory2-metal: engine not loaded";
      return false;
    }
    if (slot < 0 || slot >= static_cast<int32_t>(slots_.size())) {
      err = "dory2-metal: invalid slot index";
      return false;
    }
    if (loops < 1 || loops > 4) {
      err = "dory2-metal: loops must be 1..4";
      return false;
    }
    if (option_token_ids.size() > kMaxOptionIds) {
      err = "dory2-metal: option_token_ids exceeds max " + std::to_string(kMaxOptionIds);
      return false;
    }
    if (!validate_dory2_media_spans(tokens.size(), media_spans, err)) return false;
    if (tokens.empty()) return true;

    auto& sl = slots_[slot];
    if (sl.pos + static_cast<int32_t>(tokens.size()) > opts_.max_ctx) {
      err = "dory2-metal: sequence exceeds max_ctx (" + std::to_string(opts_.max_ctx) + ")";
      return false;
    }

    // Ensure any prior deferred burst (e.g., from rewind_slot) completes before CPU writes UMA inputs.
    if (!flush_burst(true, err)) return false;
    if (!ensure_slot_kv_pages(slot, sl.pos + static_cast<int32_t>(tokens.size()), err)) {
      return false;
    }

    const uint32_t n_opts = static_cast<uint32_t>(option_token_ids.size());
    if (n_opts > 0u) {
      std::memcpy(d_opt_ids_dev_.host_ptr, option_token_ids.data(), n_opts * sizeof(int32_t));
    }

    const bool want_tel = (out_telemetry != nullptr);
    const bool want_z3 = want_tel && compute_z3_full && (loops >= 2) && (n_opts > 0u);
    if (want_z3) {
      if (!ensure_z3_buffers(err)) return false;
    }
    const bool want_last_hidden = want_tel && hidden_capture.capture_last_hidden;
    const bool want_l37_mean = want_tel && hidden_capture.capture_l37_mean;
    if (want_l37_mean) {
      if (!ensure_l37_buf(err)) return false;
    }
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

      // 1. Write embeddings directly into zero-copy UMA d_hidden_.host_ptr!
      auto* emb_dst = reinterpret_cast<float*>(d_hidden_.host_ptr);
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
            err = "dory2-metal: token id out of range: " + std::to_string(tok);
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

      if (chunk == 1) {
        reinterpret_cast<int32_t*>(d_batch_slots_dev_.host_ptr)[0] = slot;
        reinterpret_cast<uint32_t*>(d_batch_pos_dev_.host_ptr)[0] = static_cast<uint32_t>(sl.pos);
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
      bool skip_in_seq = false;
      int32_t cache_single_idx = -1;
      if (elr_reuse_enabled_ && spec_active_ && spec_slot_ == slot &&
          media_spans.empty() && !biweave_mm_.has_pending_scatter() &&
          hessians == nullptr && !want_tel && off == 0) {
        if (chunk == 1 && sl.pos == spec_base_pos_ + static_cast<int32_t>(spec_len_) &&
            spec_len_ < kMaxSpecCache) {
          if (!ensure_spec_buffers(err)) return false;
          if (spec_in_cursor_ != spec_len_) {
            if (!restore_spec_input_gdp(sl, spec_len_, err)) return false;
          }
          cache_single_idx = static_cast<int32_t>(spec_len_);
        } else if (sl.pos == spec_base_pos_ && static_cast<uint32_t>(chunk) <= kMaxSpecCache &&
                   spec_len_ > 0u) {
          if (!prepare_spec_verify_chunk(
                  sl, slot, tokens.subspan(0, static_cast<size_t>(chunk)), loops, skip_in_seq, err)) {
            return false;
          }
        }
      }
      if (!run_chunk_gpu(sl, slot, chunk, sl.pos, loops, capture_s3_s4, do_z3_probe, n_opts,
                         hessians, linear_depth_weighting, err, l37_local_start,
                         l37_local_count, skip_in_seq, cache_single_idx)) {
        return false;
      }
      if (cache_single_idx >= 0) {
        spec_tokens_[spec_len_] = tokens[0];
        ++spec_len_;
        spec_in_cursor_ = spec_len_;
      }
      sl.pos += chunk;

      // 3. LM Head projections.
      if (out_all_logits != nullptr) {
        if (hessians == nullptr && chunk > 1) {
          if (!ensure_batch_logits_buf(err)) return false;
          for (int32_t off_t = 0; off_t < chunk;
               off_t += static_cast<int32_t>(kBatchLogitsChunk)) {
            const uint32_t mb = static_cast<uint32_t>(
                std::min<int32_t>(static_cast<int32_t>(kBatchLogitsChunk), chunk - off_t));
            const uint64_t h_va =
                d_hidden_.gpu_addr + static_cast<size_t>(off_t) * 3072u * sizeof(float);
            if (!launch_linear(lm_head_, h_va, 0ull, d_batch_logits_dev_.gpu_addr,
                               mb, 0u, 0u, 0u, err) ||
                !flush_burst(true, err)) {
              return false;
            }
            const auto* src = reinterpret_cast<const float*>(d_batch_logits_dev_.host_ptr);
            for (uint32_t i = 0u; i < mb; ++i) {
              out_all_logits->emplace_back(src + static_cast<size_t>(i) * vocab,
                                           src + static_cast<size_t>(i + 1u) * vocab);
            }
          }
        } else {
          for (int32_t t = 0; t < chunk; ++t) {
            const uint64_t h_va = d_hidden_.gpu_addr + static_cast<size_t>(t) * 3072u * sizeof(float);
            if (hessians) {
              if (!record_hessian(*hessians, "lm_head.in_x", h_va, 1u, 3072u, err)) return false;
            }
            if (!launch_linear(lm_head_, h_va, 0ull, d_logits_dev_.gpu_addr, 1u, 0u, 0u, 0u, err) ||
                !flush_burst(true, err)) {
              return false;
            }
            std::vector<float> lv(vocab);
            std::memcpy(lv.data(), d_logits_dev_.host_ptr, vocab * sizeof(float));
            out_all_logits->push_back(std::move(lv));
          }
        }
        if (is_last_chunk && out_last_logits != nullptr && !out_all_logits->empty()) {
          *out_last_logits = out_all_logits->back();
        }
      } else if (is_last_chunk && out_last_logits != nullptr) {
        const uint64_t h_va = d_hidden_.gpu_addr + static_cast<size_t>(chunk - 1) * 3072u * sizeof(float);
        if (hessians) {
          if (!record_hessian(*hessians, "lm_head.in_x", h_va, 1u, 3072u, err)) return false;
        }
        if (!launch_linear(lm_head_, h_va, 0ull, d_logits_dev_.gpu_addr, 1u, 0u, 0u, 0u, err) ||
            !flush_burst(true, err)) {
          return false;
        }
        out_last_logits->resize(vocab);
        std::memcpy(out_last_logits->data(), d_logits_dev_.host_ptr, vocab * sizeof(float));
      } else if (is_last_chunk && want_tel && n_opts > 0u) {
        const uint64_t h_va = d_hidden_.gpu_addr + static_cast<size_t>(chunk - 1) * 3072u * sizeof(float);
        if (!launch_option_logits(h_va, n_opts, d_z4_opt_logits_dev_.gpu_addr,
                                  d_logits_dev_.gpu_addr, err) ||
            !flush_burst(true, err)) {
          return false;
        }
      } else {
        if (hessians) {
          if (!record_hessian(*hessians, "lm_head.in_x", d_hidden_.gpu_addr,
                              static_cast<uint32_t>(chunk), 3072u, err)) {
            return false;
          }
        }
        if (!flush_burst(true, err)) return false;
      }

      if (l37_local_count > 0u) {
        const auto* h37 = reinterpret_cast<const float*>(d_l37_dev_.host_ptr);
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
            reinterpret_cast<const float*>(d_s3_dev_.host_ptr),
            reinterpret_cast<const float*>(d_s4_dev_.host_ptr),
            tel.loop_delta_norm, tel.cos_s3_s4);
      } else {
        tel.loop_delta_norm = 0.0;
        tel.cos_s3_s4 = 1.0;
      }

      if (want_last_hidden) {
        const int32_t last_chunk = ((total - 1) % opts_.max_chunk) + 1;
        const auto* h_last = reinterpret_cast<const float*>(d_hidden_.host_ptr) +
                             static_cast<size_t>(last_chunk - 1) * 3072u;
        tel.h_final.assign(h_last, h_last + 3072u);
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
          const auto* z4 = reinterpret_cast<const float*>(d_z4_opt_logits_dev_.host_ptr);
          for (uint32_t i = 0; i < n_opts; ++i) tel.z4_options[i] = z4[i];
        } else {
          const auto* full = reinterpret_cast<const float*>(d_logits_dev_.host_ptr);
          for (uint32_t i = 0; i < n_opts; ++i) {
            const int32_t tok = option_token_ids[i];
            tel.z4_options[i] = (tok >= 0 && tok < cfg_.vocab_size) ? full[tok] : -1e30f;
          }
        }

        if (want_z3) {
          tel.has_z3_full = true;
          tel.z3_full_options.resize(n_opts);
          if (fast_opt_gather) {
            const auto* z3 = reinterpret_cast<const float*>(d_z3_opt_logits_dev_.host_ptr);
            for (uint32_t i = 0; i < n_opts; ++i) tel.z3_full_options[i] = z3[i];
          } else {
            const auto* full = reinterpret_cast<const float*>(d_z3_full_logits_dev_.host_ptr);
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
  // Batched Multi-Slot 1-Token Forward (Amortizes weights across B slots!)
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
      err = "dory2-metal: engine not loaded";
      return false;
    }
    if (loops < 1 || loops > 4) {
      err = "dory2-metal: loops must be 1..4";
      return false;
    }
    const size_t B = items.size();
    if (B > static_cast<size_t>(opts_.max_chunk)) {
      err = "dory2-metal: forward_batch_1tok batch size exceeds max_chunk";
      return false;
    }
    std::vector<uint8_t> seen(slots_.size(), 0u);
    for (size_t b = 0; b < B; ++b) {
      const auto& it = items[b];
      if (it.slot < 0 || it.slot >= static_cast<int32_t>(slots_.size())) {
        err = "dory2-metal: invalid slot index in forward_batch_1tok";
        return false;
      }
      if (seen[static_cast<size_t>(it.slot)]) {
        err = "dory2-metal: duplicate slot in forward_batch_1tok";
        return false;
      }
      seen[static_cast<size_t>(it.slot)] = 1u;
      if (it.token < 0 || it.token >= cfg_.vocab_size) {
        err = "dory2-metal: token id out of range in forward_batch_1tok";
        return false;
      }
      if (slots_[static_cast<size_t>(it.slot)].pos + 1 > opts_.max_ctx) {
        err = "dory2-metal: slot exceeds max_ctx in forward_batch_1tok";
        return false;
      }
      if (it.option_token_ids.size() > kMaxOptionIds) {
        err = "dory2-metal: option_token_ids exceeds max in forward_batch_1tok";
        return false;
      }
    }

    if (!flush_burst(true, err)) return false;
    if (is_elastic_kv()) {
      int32_t total_new_pages = 0;
      for (size_t b = 0; b < B; ++b) {
        const int32_t sl_idx = items[b].slot;
        const int32_t req = slots_[static_cast<size_t>(sl_idx)].pos + 1;
        const size_t need =
            static_cast<size_t>((req + kDory2KvPageTokens - 1) / kDory2KvPageTokens);
        const size_t have = kv_pool_.slot_pages(sl_idx).size();
        if (need > have) total_new_pages += static_cast<int32_t>(need - have);
      }
      if (total_new_pages > kv_pool_.stats().free_pages) {
        err = "Dory2KvPagePool: elastic KV pool exhausted (" +
              std::to_string(kv_pool_.total_tokens()) + " tokens)";
        return false;
      }
      for (size_t b = 0; b < B; ++b) {
        const int32_t sl_idx = items[b].slot;
        if (!ensure_slot_kv_pages(sl_idx, slots_[static_cast<size_t>(sl_idx)].pos + 1, err)) {
          return false;
        }
      }
    }

    const bool want_tel = (out_telemetry != nullptr);
    if (want_tel && loops >= 2) {
      for (size_t b = 0; b < B; ++b) {
        if (items[b].compute_z3_full && !items[b].option_token_ids.empty()) {
          if (!ensure_z3_buffers(err)) return false;
          break;
        }
      }
    }
    std::vector<PackedSlice> slices;
    slices.reserve(B);
    auto* emb_dst = reinterpret_cast<float*>(d_hidden_.host_ptr);
    auto* slot_dst = reinterpret_cast<int32_t*>(d_batch_slots_dev_.host_ptr);
    auto* pos_dst = reinterpret_cast<uint32_t*>(d_batch_pos_dev_.host_ptr);
    auto* row_dst = reinterpret_cast<int32_t*>(d_batch_row_idx_dev_.host_ptr);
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

    const size_t vocab = static_cast<size_t>(cfg_.vocab_size);
    if (out_logits != nullptr) {
      out_logits->resize(B);
      if (B == 1u) {
        if (!launch_linear(lm_head_, d_hidden_.gpu_addr, 0ull, d_logits_dev_.gpu_addr,
                           1u, 0u, 0u, 0u, err) ||
            !flush_burst(true, err)) {
          return false;
        }
        (*out_logits)[0].resize(vocab);
        std::memcpy((*out_logits)[0].data(), d_logits_dev_.host_ptr, vocab * sizeof(float));
      } else {
        if (!ensure_batch_logits_buf(err)) return false;
        for (size_t off = 0; off < B; off += kBatchLogitsChunk) {
          const uint32_t mb = static_cast<uint32_t>(std::min(kBatchLogitsChunk, B - off));
          const uint64_t h_va = d_hidden_.gpu_addr + off * 3072u * sizeof(float);
          if (!launch_linear(lm_head_, h_va, 0ull, d_batch_logits_dev_.gpu_addr,
                             mb, 0u, 0u, 0u, err) ||
              !flush_burst(true, err)) {
            return false;
          }
          const auto* src = reinterpret_cast<const float*>(d_batch_logits_dev_.host_ptr);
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
      const auto* s3_all = reinterpret_cast<const float*>(d_batch_s3_dev_.host_ptr);
      const auto* s4_all = reinterpret_cast<const float*>(d_batch_s4_dev_.host_ptr);
      const auto* hf_all = reinterpret_cast<const float*>(d_hidden_.host_ptr);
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
  // Batched Multi-Slot Zero-Generated-Token Prompt Scoring (C=32/48/64 Rocket!)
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
      err = "dory2-metal: engine not loaded";
      return false;
    }
    if (loops < 1 || loops > 4) {
      err = "dory2-metal: loops must be 1..4";
      return false;
    }
    if (biweave_mm_.has_pending_scatter() && items.size() != 1u) {
      err = "dory2-metal: multimodal scatter requires single-item score_batch_prompts";
      return false;
    }
    const size_t B = items.size();
    std::vector<uint8_t> seen(slots_.size(), 0u);
    std::vector<std::vector<double>> l37_sums(B);
    std::vector<size_t> l37_counts(B, 0u);
    std::vector<size_t> l37_starts(B, 0u);
    std::vector<size_t> l37_ends(B, 0u);
    bool any_l37_requested = false;
    for (size_t b = 0; b < B; ++b) {
      const auto& it = items[b];
      if (it.tokens.empty()) {
        err = "dory2-metal: empty token span in score_batch_prompts";
        return false;
      }
      if (it.slot < 0 || it.slot >= static_cast<int32_t>(slots_.size())) {
        err = "dory2-metal: invalid slot index in score_batch_prompts";
        return false;
      }
      if (seen[static_cast<size_t>(it.slot)]) {
        err = "dory2-metal: duplicate slot in score_batch_prompts";
        return false;
      }
      seen[static_cast<size_t>(it.slot)] = 1u;
      if (slots_[static_cast<size_t>(it.slot)].pos + static_cast<int32_t>(it.tokens.size()) > opts_.max_ctx) {
        err = "dory2-metal: slot exceeds max_ctx in score_batch_prompts";
        return false;
      }
      if (it.option_token_ids.size() > kMaxOptionIds) {
        err = "dory2-metal: option_token_ids exceeds max in score_batch_prompts";
        return false;
      }
      if (!validate_dory2_media_spans(it.tokens.size(), it.media_spans, err)) return false;
      if (it.capture_l37_mean) {
        any_l37_requested = true;
        l37_sums[b].assign(3072u, 0.0);
        const bool has_span =
            (it.l37_pool_end > it.l37_pool_start && it.l37_pool_start < it.tokens.size());
        l37_starts[b] = has_span ? it.l37_pool_start : 0u;
        l37_ends[b] = has_span ? std::min(it.l37_pool_end, it.tokens.size()) : it.tokens.size();
      }
    }
    if (any_l37_requested) {
      if (!ensure_l37_buf(err)) return false;
    }
    if (loops >= 2) {
      for (size_t b = 0; b < B; ++b) {
        if (items[b].compute_z3_full && !items[b].option_token_ids.empty()) {
          if (!ensure_z3_buffers(err)) return false;
          break;
        }
      }
    }
    if (is_elastic_kv()) {
      if (!flush_burst(true, err)) return false;
      int32_t total_new_pages = 0;
      for (size_t b = 0; b < B; ++b) {
        const int32_t sl_idx = items[b].slot;
        const int32_t req =
            slots_[static_cast<size_t>(sl_idx)].pos + static_cast<int32_t>(items[b].tokens.size());
        const size_t need =
            static_cast<size_t>((req + kDory2KvPageTokens - 1) / kDory2KvPageTokens);
        const size_t have = kv_pool_.slot_pages(sl_idx).size();
        if (need > have) total_new_pages += static_cast<int32_t>(need - have);
      }
      if (total_new_pages > kv_pool_.stats().free_pages) {
        err = "Dory2KvPagePool: elastic KV pool exhausted (" +
              std::to_string(kv_pool_.total_tokens()) + " tokens)";
        return false;
      }
      for (size_t b = 0; b < B; ++b) {
        const int32_t sl_idx = items[b].slot;
        const int32_t req =
            slots_[static_cast<size_t>(sl_idx)].pos + static_cast<int32_t>(items[b].tokens.size());
        if (!ensure_slot_kv_pages(sl_idx, req, err)) return false;
      }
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

      if (!flush_burst(true, err)) return false;

      // Complete-slot chunk packing: pack full slot tails up to max_chunk before
      // splitting at most one boundary slot (eliminates ~2x redundant GDP/GQA passes!).
      std::vector<size_t> packed_active;
      std::vector<size_t> take;
      packed_active.reserve(active.size());
      take.reserve(active.size());
      if (total_rem <= max_chunk) {
        packed_active = active;
        take.resize(active.size());
        for (size_t i = 0; i < active.size(); ++i) {
          take[i] = items[active[i]].tokens.size() - consumed[active[i]];
        }
      } else {
        size_t used = 0u;
        size_t next_unpacked = 0u;
        for (size_t i = 0; i < active.size(); ++i) {
          const size_t rem = items[active[i]].tokens.size() - consumed[active[i]];
          if (used + rem <= max_chunk) {
            packed_active.push_back(active[i]);
            take.push_back(rem);
            used += rem;
            next_unpacked = i + 1u;
          } else {
            next_unpacked = i;
            break;
          }
        }
        if (packed_active.empty()) {
          const size_t rem = items[active[0]].tokens.size() - consumed[active[0]];
          packed_active.push_back(active[0]);
          take.push_back(std::min(rem, max_chunk));
        } else if (next_unpacked < active.size() && (max_chunk - used) >= 64u) {
          const size_t rem = items[active[next_unpacked]].tokens.size() - consumed[active[next_unpacked]];
          packed_active.push_back(active[next_unpacked]);
          take.push_back(std::min(rem, max_chunk - used));
        }
      }
      const size_t n_pack = packed_active.size();

      std::vector<PackedSlice> slices;
      slices.reserve(n_pack);
      auto* emb_dst = reinterpret_cast<float*>(d_hidden_.host_ptr);
      auto* slot_dst = reinterpret_cast<int32_t*>(d_batch_slots_dev_.host_ptr);
      auto* pos_dst = reinterpret_cast<uint32_t*>(d_batch_pos_dev_.host_ptr);
      auto* row_dst = reinterpret_cast<int32_t*>(d_batch_row_idx_dev_.host_ptr);
      uint32_t tok_cursor = 0u;
      bool all_len1 = true;
      uint32_t n_finals = 0u;
      bool any_h_final = false;
      bool any_l37_in_chunk = false;
      std::vector<size_t> slice_seq_off(n_pack, 0u);

      for (size_t i = 0; i < n_pack; ++i) {
        const size_t b = packed_active[i];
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
          float* r_dst = emb_dst + static_cast<size_t>(tok_cursor + t) * 3072u;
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
            std::memcpy(r_dst, it.media_spans[sp_idx].embeddings + rel * 3072u,
                        3072u * sizeof(float));
          } else {
            const int32_t tok = it.tokens[seq_pos];
            if (tok < 0 || tok >= cfg_.vocab_size) {
              err = "dory2-metal: token id out of range in score_batch_prompts";
              return false;
            }
            gather_embedding_row(tok, r_dst);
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
                              MetalPtr{d_hidden_.gpu_addr}, MetalPtr{d_batch_row_idx_dev_.gpu_addr},
                              MetalPtr{d_batch_h_final_dev_.gpu_addr}, n_finals, 3072u)) {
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
        const auto* h37_all = reinterpret_cast<const float*>(d_l37_dev_.host_ptr);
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
        const auto* s3_all = reinterpret_cast<const float*>(d_batch_s3_dev_.host_ptr);
        const auto* s4_all = reinterpret_cast<const float*>(d_batch_s4_dev_.host_ptr);
        const auto* hf_all = reinterpret_cast<const float*>(d_batch_h_final_dev_.host_ptr);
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

  // Standard forward_tokens matching Dory2AqlEngine / Dory2CudaEngine / Dory2ZeEngine.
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

  // Fast single-token greedy decode step (ONE Metal command buffer, zero-copy UMA readback!).
  [[nodiscard]] bool decode_token_argmax(
      int32_t slot, int32_t token, int32_t loops, int32_t& out_next_token, std::string& err) {
    if (!loaded_ || slot < 0 || slot >= static_cast<int32_t>(slots_.size())) {
      err = "dory2-metal: invalid engine/slot";
      return false;
    }
    auto& sl = slots_[slot];
    if (sl.pos >= opts_.max_ctx) {
      err = "dory2-metal: context full";
      return false;
    }
    if (!flush_burst(true, err)) return false;
    if (!ensure_slot_kv_pages(slot, sl.pos + 1, err)) return false;

    gather_embedding_row(token, reinterpret_cast<float*>(d_hidden_.host_ptr));
    reinterpret_cast<int32_t*>(d_batch_slots_dev_.host_ptr)[0] = slot;
    reinterpret_cast<uint32_t*>(d_batch_pos_dev_.host_ptr)[0] = static_cast<uint32_t>(sl.pos);

    const bool cache_spec_step =
        elr_reuse_enabled_ && spec_active_ && spec_slot_ == slot &&
        sl.pos == spec_base_pos_ + static_cast<int32_t>(spec_len_) &&
        spec_len_ < kMaxSpecCache;
    if (cache_spec_step) {
      if (!ensure_spec_buffers(err)) return false;
      if (spec_in_cursor_ != spec_len_) {
        if (!restore_spec_input_gdp(sl, spec_len_, err)) return false;
      }
    }

    if (!run_chunk_gpu(sl, slot, 1, sl.pos, loops, false, false, 0u, nullptr, false, err,
                       0u, 0u, /*skip_input_block=*/false,
                       cache_spec_step ? static_cast<int32_t>(spec_len_) : -1)) {
      return false;
    }
    if (cache_spec_step) {
      spec_tokens_[spec_len_] = token;
      ++spec_len_;
      spec_in_cursor_ = spec_len_;
    }
    ++sl.pos;
    if (!launch_linear(lm_head_, d_hidden_.gpu_addr, 0ull, d_logits_dev_.gpu_addr,
                       1u, 0u, 0u, 0u, err)) {
      return false;
    }
    const uint32_t vocab = static_cast<uint32_t>(cfg_.vocab_size);
    if (!enqueue_kernel(k_argmax_, 1u, 1u, 1u, 256u, 1u, 1u, err,
                        MetalPtr{d_logits_dev_.gpu_addr}, MetalPtr{d_argmax_dev_.gpu_addr}, vocab) ||
        !flush_burst(true, err)) {
      return false;
    }
    out_next_token = *reinterpret_cast<const int32_t*>(d_argmax_dev_.host_ptr);
    return true;
  }

  [[nodiscard]] bool decode_token(
      int32_t slot, int32_t token, int32_t loops, int32_t& out_next_token, std::string& err) {
    return decode_token_argmax(slot, token, loops, out_next_token, err);
  }

  // Wave-2 Roofline: Lossless on-device speculative checkpoint & L0..L13 unconditioned h_in cache.
  void spec_clear_checkpoint(int32_t slot) noexcept {
    if (slot < 0 || spec_slot_ == slot) {
      spec_active_ = false;
      spec_slot_ = -1;
      spec_base_pos_ = 0;
      spec_draft_loops_ = 1;
      spec_len_ = 0u;
      spec_in_cursor_ = 0u;
    }
  }

  [[nodiscard]] bool spec_save_checkpoint(int32_t slot, int32_t draft_loops, std::string& err) {
    if (!loaded_ || slot < 0 || slot >= static_cast<int32_t>(slots_.size())) {
      err = "dory2-metal: invalid slot in spec_save_checkpoint";
      return false;
    }
    if (!ensure_spec_buffers(err)) return false;
    auto& sl = slots_[slot];
    const int32_t dl = std::clamp(draft_loops, 1, 2);
    const bool keep_prefix =
        elr_reuse_enabled_ && spec_active_ && spec_slot_ == slot && spec_base_pos_ == sl.pos;
    spec_active_ = true;
    spec_slot_ = slot;
    spec_base_pos_ = sl.pos;
    spec_draft_loops_ = std::max(keep_prefix ? spec_draft_loops_ : 1, dl);
    if (!keep_prefix) {
      spec_len_ = 0u;
      spec_in_cursor_ = 0u;
      if (!save_spec_input_gdp(sl, 0u, err)) return false;
    } else if (spec_in_cursor_ != 0u) {
      if (!restore_spec_input_gdp(sl, 0u, err)) return false;
    }
    const uint32_t rec_slots = static_cast<uint32_t>(11 * spec_draft_loops_);
    const uint32_t rec_s_n = rec_slots * static_cast<uint32_t>(kGdpSFloats);
    const uint32_t rec_c_n = rec_slots * static_cast<uint32_t>(kGdpConvFloats);
    const uint64_t rec_s_va = sl.gdp_s.gpu_addr + static_cast<size_t>(6u * kGdpSFloats) * sizeof(float);
    const uint64_t rec_c_va = sl.gdp_conv.gpu_addr + static_cast<size_t>(6u * kGdpConvFloats) * sizeof(float);
    const uint32_t out_s_n = static_cast<uint32_t>(kOutGdpCount * kGdpSFloats);
    const uint32_t out_c_n = static_cast<uint32_t>(kOutGdpCount * kGdpConvFloats);
    const uint64_t out_s_va = sl.gdp_s.gpu_addr + static_cast<size_t>(kOutGdpFirstSlot * kGdpSFloats) * sizeof(float);
    const uint64_t out_c_va = sl.gdp_conv.gpu_addr + static_cast<size_t>(kOutGdpFirstSlot * kGdpConvFloats) * sizeof(float);
    const uint64_t dst_out_s = d_spec_rec_out_gdp_s_.gpu_addr + static_cast<size_t>(22u * kGdpSFloats) * sizeof(float);
    const uint64_t dst_out_c = d_spec_rec_out_gdp_conv_.gpu_addr + static_cast<size_t>(22u * kGdpConvFloats) * sizeof(float);
    return enqueue_kernel(k_copy_f32_, (rec_s_n + 1023u) / 1024u, 1u, 1u, 256u, 1u, 1u, err,
                          MetalPtr{rec_s_va}, MetalPtr{d_spec_rec_out_gdp_s_.gpu_addr}, rec_s_n) &&
           enqueue_kernel(k_copy_f32_, (rec_c_n + 1023u) / 1024u, 1u, 1u, 256u, 1u, 1u, err,
                          MetalPtr{rec_c_va}, MetalPtr{d_spec_rec_out_gdp_conv_.gpu_addr}, rec_c_n) &&
           enqueue_kernel(k_copy_f32_, (out_s_n + 1023u) / 1024u, 1u, 1u, 256u, 1u, 1u, err,
                          MetalPtr{out_s_va}, MetalPtr{dst_out_s}, out_s_n) &&
           enqueue_kernel(k_copy_f32_, (out_c_n + 1023u) / 1024u, 1u, 1u, 256u, 1u, 1u, err,
                          MetalPtr{out_c_va}, MetalPtr{dst_out_c}, out_c_n);
  }

  // Rewind slot to spec_base_pos_ on-device while preserving cached L0..L13 h_in prefix!
  // When full_loop_restore is true (e.g. partial-accept rollback after K=target_loops verify),
  // also restores Loops 1..3 GDP slots saved prior to verify.
  [[nodiscard]] bool spec_rewind_to_checkpoint(
      int32_t slot, std::string& err, bool full_loop_restore = false) {
    if (!loaded_ || !spec_active_ || spec_slot_ != slot) {
      err = "dory2-metal: no active spec checkpoint for slot";
      return false;
    }
    auto& sl = slots_[slot];
    sl.pos = spec_base_pos_;
    const uint32_t rec_slots = full_loop_restore ? 44u : static_cast<uint32_t>(11 * spec_draft_loops_);
    const uint32_t rec_s_n = rec_slots * static_cast<uint32_t>(kGdpSFloats);
    const uint32_t rec_c_n = rec_slots * static_cast<uint32_t>(kGdpConvFloats);
    const uint64_t rec_s_va = sl.gdp_s.gpu_addr + static_cast<size_t>(6u * kGdpSFloats) * sizeof(float);
    const uint64_t rec_c_va = sl.gdp_conv.gpu_addr + static_cast<size_t>(6u * kGdpConvFloats) * sizeof(float);
    const uint32_t out_s_n = static_cast<uint32_t>(kOutGdpCount * kGdpSFloats);
    const uint32_t out_c_n = static_cast<uint32_t>(kOutGdpCount * kGdpConvFloats);
    const uint64_t out_s_va = sl.gdp_s.gpu_addr + static_cast<size_t>(kOutGdpFirstSlot * kGdpSFloats) * sizeof(float);
    const uint64_t out_c_va = sl.gdp_conv.gpu_addr + static_cast<size_t>(kOutGdpFirstSlot * kGdpConvFloats) * sizeof(float);
    const uint64_t src_out_s = d_spec_rec_out_gdp_s_.gpu_addr + static_cast<size_t>(44u * kGdpSFloats) * sizeof(float);
    const uint64_t src_out_c = d_spec_rec_out_gdp_conv_.gpu_addr + static_cast<size_t>(44u * kGdpConvFloats) * sizeof(float);
    const uint64_t eff_out_s = full_loop_restore
        ? src_out_s
        : (d_spec_rec_out_gdp_s_.gpu_addr + static_cast<size_t>(22u * kGdpSFloats) * sizeof(float));
    const uint64_t eff_out_c = full_loop_restore
        ? src_out_c
        : (d_spec_rec_out_gdp_conv_.gpu_addr + static_cast<size_t>(22u * kGdpConvFloats) * sizeof(float));
    if (!restore_spec_input_gdp(sl, 0u, err)) return false;
    return enqueue_kernel(k_copy_f32_, (rec_s_n + 1023u) / 1024u, 1u, 1u, 256u, 1u, 1u, err,
                          MetalPtr{d_spec_rec_out_gdp_s_.gpu_addr}, MetalPtr{rec_s_va}, rec_s_n) &&
           enqueue_kernel(k_copy_f32_, (rec_c_n + 1023u) / 1024u, 1u, 1u, 256u, 1u, 1u, err,
                          MetalPtr{d_spec_rec_out_gdp_conv_.gpu_addr}, MetalPtr{rec_c_va}, rec_c_n) &&
           enqueue_kernel(k_copy_f32_, (out_s_n + 1023u) / 1024u, 1u, 1u, 256u, 1u, 1u, err,
                          MetalPtr{eff_out_s}, MetalPtr{out_s_va}, out_s_n) &&
           enqueue_kernel(k_copy_f32_, (out_c_n + 1023u) / 1024u, 1u, 1u, 256u, 1u, 1u, err,
                          MetalPtr{eff_out_c}, MetalPtr{out_c_va}, out_c_n);
  }

  // Fast batched greedy verify: ONE Metal burst + single M<=8 AMX lm_head pass + device argmax
  // (32-byte UMA readback instead of M * 524 KiB host logits copy!).
  [[nodiscard]] bool forward_tokens_argmax_batch(
      int32_t slot,
      std::span<const int32_t> tokens,
      int32_t loops,
      std::vector<int32_t>& out_argmax_ids,
      std::string& err) {
    out_argmax_ids.clear();
    if (tokens.empty()) return true;
    if (!loaded_ || slot < 0 || slot >= static_cast<int32_t>(slots_.size())) {
      err = "dory2-metal: invalid engine/slot";
      return false;
    }
    if (loops < 1 || loops > 4) {
      err = "dory2-metal: loops must be 1..4";
      return false;
    }
    auto& sl = slots_[slot];
    const int32_t total = static_cast<int32_t>(tokens.size());
    if (sl.pos + total > opts_.max_ctx) {
      err = "dory2-metal: sequence exceeds max_ctx";
      return false;
    }
    for (int32_t tok : tokens) {
      if (tok < 0 || tok >= cfg_.vocab_size) {
        err = "dory2-metal: token id out of range";
        return false;
      }
    }
    if (!ensure_batch_logits_buf(err)) return false;
    if (!flush_burst(true, err)) return false;
    if (!ensure_slot_kv_pages(slot, sl.pos + total, err)) return false;

    out_argmax_ids.resize(static_cast<size_t>(total));
    const uint32_t vocab = static_cast<uint32_t>(cfg_.vocab_size);
    const int32_t max_step = std::min<int32_t>(opts_.max_chunk, static_cast<int32_t>(kBatchLogitsChunk));

    for (int32_t off = 0; off < total; off += max_step) {
      const int32_t chunk = std::min<int32_t>(max_step, total - off);
      bool skip_in = false;
      if (elr_reuse_enabled_ && spec_active_ && spec_slot_ == slot &&
          off == 0 && sl.pos == spec_base_pos_ &&
          static_cast<uint32_t>(chunk) <= kMaxSpecCache) {
        if (!prepare_spec_verify_chunk(sl, slot, tokens.subspan(0, static_cast<size_t>(chunk)), loops, skip_in, err)) {
          return false;
        }
      }
      if (!skip_in) {
        float* dst = reinterpret_cast<float*>(d_hidden_.host_ptr);
        for (int32_t i = 0; i < chunk; ++i) {
          gather_embedding_row(tokens[static_cast<size_t>(off + i)], dst + static_cast<size_t>(i) * 3072u);
        }
      }
      if (!run_chunk_gpu(sl, slot, chunk, sl.pos, loops, false, false, 0u, nullptr, false, err,
                         0u, 0u, skip_in, -1)) {
        return false;
      }
      sl.pos += chunk;
      const uint32_t mb = static_cast<uint32_t>(chunk);
      if (!launch_linear(lm_head_, d_hidden_.gpu_addr, 0ull, d_batch_logits_dev_.gpu_addr,
                         mb, 0u, 0u, 0u, err) ||
          !enqueue_kernel(k_argmax_, mb, 1u, 1u, 256u, 1u, 1u, err,
                          MetalPtr{d_batch_logits_dev_.gpu_addr},
                          MetalPtr{d_argmax_dev_.gpu_addr}, vocab) ||
          !flush_burst(true, err)) {
        return false;
      }
      const auto* ids = reinterpret_cast<const int32_t*>(d_argmax_dev_.host_ptr);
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
        e = "dory2-metal: token id out of range";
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
  // 5. Logit Dump (D2LG / D2L2) & Full-Vocab KLD / Delta-PPL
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
      err = "dory2-metal: cannot write logits dump: " + path;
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
      err = "dory2-metal: dump_logits_sequences requires at least one sequence";
      return false;
    }
    std::ofstream ofs(path, std::ios::binary);
    if (!ofs) {
      err = "dory2-metal: cannot write logits dump: " + path;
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
      err = "dory2-metal: cannot open ref logits file: " + ref_path;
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
      err = "dory2-metal: invalid ref logits header";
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
      err = "dory2-metal: invalid ref logits magic";
      return false;
    }
    if (!ifs) {
      err = "dory2-metal: truncated ref logits tokens";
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
        if (!ifs) { err = "dory2-metal: truncated ref logits"; return false; }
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
      err = "dory2-metal: collect_hessians requires at least one token sequence";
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
    if (!man) { err = "dory2-metal: cannot write manifest.json"; return false; }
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
        if (!df) { err = "dory2-metal: failed writing diag for " + key; return false; }
      }
      {
        std::ofstream bf(out_dir + "/" + key + ".blk128.f32", std::ios::binary);
        bf.write(reinterpret_cast<const char*>(blk_f32.data()),
                 static_cast<std::streamsize>(blk_f32.size() * sizeof(float)));
        if (!bf) { err = "dory2-metal: failed writing blk128 for " + key; return false; }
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
  struct MetalPtr {
    uint64_t va = 0;
  };
  static_assert(sizeof(MetalPtr) == 8u && alignof(MetalPtr) == 8u &&
                    std::is_trivially_copyable_v<MetalPtr>,
                "MetalPtr must match 64-bit MSL device pointer ABI");

  enum class SourceMode : uint8_t { Safetensors = 0, F32Dir = 1, Gguf = 2 };
  enum class LayerKind : uint8_t { Gdp = 0, FullAttn = 1, Mlp = 2 };

  struct LayerDeviceWeights {
    LayerKind kind = LayerKind::Mlp;
    bool conditioned = false;
    catalyst_metal::MetalUmaAlloc norm_w{};

    MetalDeviceMatrix q_proj;
    MetalDeviceMatrix k_proj;
    MetalDeviceMatrix v_proj;
    MetalDeviceMatrix o_proj;
    MetalDeviceMatrix z_proj;
    MetalDeviceMatrix a_proj;
    MetalDeviceMatrix b_proj;
    MetalDeviceMatrix up_proj;
    MetalDeviceMatrix down_proj;

    catalyst_metal::MetalUmaAlloc conv_w{};
    catalyst_metal::MetalUmaAlloc a_log{};
    catalyst_metal::MetalUmaAlloc dt_bias{};
    catalyst_metal::MetalUmaAlloc gdp_norm_w{};

    MetalDeviceMatrix cond_down_proj;
    MetalDeviceMatrix cond_up_proj;
    catalyst_metal::MetalUmaAlloc cond_gamma{};
    catalyst_metal::MetalUmaAlloc cond_beta{};
    catalyst_metal::MetalUmaAlloc cond_gate{};
    catalyst_metal::MetalUmaAlloc cond_adapter_gate{};
  };

  struct SlotState {
    int32_t slot_idx = 0;
    int32_t pos = 0;
    catalyst_metal::MetalUmaAlloc k_cache{};   // [15, max_ctx, row_bytes] (static mode only)
    catalyst_metal::MetalUmaAlloc v_cache{};   // [15, max_ctx, row_bytes] (static mode only)
    catalyst_metal::MetalUmaAlloc gdp_s{};     // [56, 96*64*32] FP32
    catalyst_metal::MetalUmaAlloc gdp_conv{};  // [56, 3*11264] FP32
  };

  struct SlotSnapshot {
    int32_t slot = 0;
    int32_t pos = 0;
    bool on_device = false;
    catalyst_metal::MetalUmaAlloc gdp_s_dev{};
    catalyst_metal::MetalUmaAlloc gdp_conv_dev{};
    std::vector<float> gdp_s;
    std::vector<float> gdp_conv;
  };

  struct PackedSliceMetaDev {
    int32_t slot = 0;
    uint32_t tok_off = 0;
    uint32_t tok_len = 0;
    uint32_t start_pos = 0;
  };
  static_assert(sizeof(PackedSliceMetaDev) == 16u && alignof(PackedSliceMetaDev) == 4u &&
                    std::is_trivially_copyable_v<PackedSliceMetaDev>,
                "PackedSliceMetaDev must match MSL Dory2PackedSliceMeta");

  struct Wy32ChunkTaskDev {
    uint32_t slice_idx = 0;
    uint32_t tok_off = 0;
    uint32_t chunk_len = 0;
    uint32_t pad0 = 0;
  };
  static_assert(sizeof(Wy32ChunkTaskDev) == 16u && alignof(Wy32ChunkTaskDev) == 4u &&
                    std::is_trivially_copyable_v<Wy32ChunkTaskDev>,
                "Wy32ChunkTaskDev must match MSL Dory2Wy32ChunkTask");

  struct Dory2I8MultiOutArgsDev {
    uint64_t w_i8[4]{};
    uint64_t s_eff[4]{};
    uint64_t bias[4]{};
    uint64_t y[4]{};
    uint32_t rows[4]{};
    uint32_t out_stride[4]{};
    uint32_t col_offset[4]{};
    uint32_t tg_prefix[5]{};
    uint64_t x_q8 = 0;
    uint64_t x_ds = 0;
    uint32_t n_mats = 0;
    uint32_t K_pad = 0;
    uint32_t batch = 0;
    uint32_t add_mode = 0;
  };
  static_assert(sizeof(Dory2I8MultiOutArgsDev) == 232u && alignof(Dory2I8MultiOutArgsDev) == 8u &&
                    std::is_trivially_copyable_v<Dory2I8MultiOutArgsDev>,
                "Dory2I8MultiOutArgsDev must match MSL Dory2I8MultiOutArgs");

  struct Dory2Fitq2T5p5MultiOutArgsDev {
    uint64_t tiles[4]{};
    uint64_t s_eff[4]{};
    uint64_t bias[4]{};
    uint64_t y[4]{};
    uint32_t rows[4]{};
    uint32_t out_stride[4]{};
    uint32_t col_offset[4]{};
    uint32_t tg_prefix[5]{};
    uint64_t x_q8 = 0;
    uint64_t x_ds = 0;
    uint32_t n_mats = 0;
    uint32_t K_pad = 0;
    uint32_t batch = 0;
    uint32_t add_mode = 0;
  };
  static_assert(sizeof(Dory2Fitq2T5p5MultiOutArgsDev) == 232u &&
                    alignof(Dory2Fitq2T5p5MultiOutArgsDev) == 8u &&
                    std::is_trivially_copyable_v<Dory2Fitq2T5p5MultiOutArgsDev>,
                "Dory2Fitq2T5p5MultiOutArgsDev must match MSL Dory2Fitq2T5p5MultiOutArgs");

  struct Dory2Q8MultiOutArgsDev {
    uint64_t w_qs[4]{};
    uint64_t w_d[4]{};
    uint64_t bias[4]{};
    uint64_t y[4]{};
    uint32_t rows[4]{};
    uint32_t out_stride[4]{};
    uint32_t col_offset[4]{};
    uint32_t tg_prefix[5]{};
    uint64_t x_qs = 0;
    uint64_t x_d = 0;
    uint32_t n_mats = 0;
    uint32_t cols = 0;
    uint32_t batch = 0;
    uint32_t add_mode = 0;
  };
  static_assert(sizeof(Dory2Q8MultiOutArgsDev) == 232u && alignof(Dory2Q8MultiOutArgsDev) == 8u &&
                    std::is_trivially_copyable_v<Dory2Q8MultiOutArgsDev>,
                "Dory2Q8MultiOutArgsDev must match MSL Dory2Q8MultiOutArgs");

  struct SharedProjSpec {
    const MetalDeviceMatrix* mat = nullptr;
    uint64_t y_va = 0;
    uint32_t out_stride = 0;
    uint32_t col_offset = 0;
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
  static constexpr size_t kBatchLogitsChunk = 16u;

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
    if (d_batch_logits_dev_.valid()) return true;
    if (!flush_burst(true, err)) return false;
    const size_t bytes = kBatchLogitsChunk * static_cast<size_t>(cfg_.vocab_size) * sizeof(float);
    return alloc_uma_buf(bytes, d_batch_logits_dev_, err, &scratch_vram_bytes_);
  }

  static constexpr uint32_t kMaxSpecCache = 9u;

  [[nodiscard]] bool ensure_spec_buffers(std::string& err) {
    if (d_spec_h_in_.valid()) return true;
    if (!flush_burst(true, err)) return false;
    const size_t h_bytes = static_cast<size_t>(kMaxSpecCache) * 3072u * sizeof(float);
    const size_t in_s_bytes = static_cast<size_t>(kMaxSpecCache + 1u) * 6u * kGdpSFloats * sizeof(float);
    const size_t in_c_bytes = static_cast<size_t>(kMaxSpecCache + 1u) * 6u * kGdpConvFloats * sizeof(float);
    // 44 recurrent slots (Loops 0..3) + 6 output slots = 50 slots total.
    const size_t ro_s_bytes = 50u * kGdpSFloats * sizeof(float);
    const size_t ro_c_bytes = 50u * kGdpConvFloats * sizeof(float);
    return alloc_uma_buf(h_bytes, d_spec_h_in_, err, &scratch_vram_bytes_) &&
           alloc_uma_buf(in_s_bytes, d_spec_in_gdp_s_, err, &scratch_vram_bytes_) &&
           alloc_uma_buf(in_c_bytes, d_spec_in_gdp_conv_, err, &scratch_vram_bytes_) &&
           alloc_uma_buf(ro_s_bytes, d_spec_rec_out_gdp_s_, err, &scratch_vram_bytes_) &&
           alloc_uma_buf(ro_c_bytes, d_spec_rec_out_gdp_conv_, err, &scratch_vram_bytes_);
  }

  [[nodiscard]] bool save_spec_input_gdp(SlotState& sl, uint32_t step_idx, std::string& err) {
    const uint32_t n_s = static_cast<uint32_t>(6u * kGdpSFloats);
    const uint32_t n_c = static_cast<uint32_t>(6u * kGdpConvFloats);
    const uint64_t dst_s = d_spec_in_gdp_s_.gpu_addr + static_cast<size_t>(step_idx) * n_s * sizeof(float);
    const uint64_t dst_c = d_spec_in_gdp_conv_.gpu_addr + static_cast<size_t>(step_idx) * n_c * sizeof(float);
    return enqueue_kernel(k_copy_f32_, (n_s + 1023u) / 1024u, 1u, 1u, 256u, 1u, 1u, err,
                          MetalPtr{sl.gdp_s.gpu_addr}, MetalPtr{dst_s}, n_s) &&
           enqueue_kernel(k_copy_f32_, (n_c + 1023u) / 1024u, 1u, 1u, 256u, 1u, 1u, err,
                          MetalPtr{sl.gdp_conv.gpu_addr}, MetalPtr{dst_c}, n_c);
  }

  [[nodiscard]] bool restore_spec_input_gdp(SlotState& sl, uint32_t step_idx, std::string& err) {
    const uint32_t n_s = static_cast<uint32_t>(6u * kGdpSFloats);
    const uint32_t n_c = static_cast<uint32_t>(6u * kGdpConvFloats);
    const uint64_t src_s = d_spec_in_gdp_s_.gpu_addr + static_cast<size_t>(step_idx) * n_s * sizeof(float);
    const uint64_t src_c = d_spec_in_gdp_conv_.gpu_addr + static_cast<size_t>(step_idx) * n_c * sizeof(float);
    spec_in_cursor_ = step_idx;
    return enqueue_kernel(k_copy_f32_, (n_s + 1023u) / 1024u, 1u, 1u, 256u, 1u, 1u, err,
                          MetalPtr{src_s}, MetalPtr{sl.gdp_s.gpu_addr}, n_s) &&
           enqueue_kernel(k_copy_f32_, (n_c + 1023u) / 1024u, 1u, 1u, 256u, 1u, 1u, err,
                          MetalPtr{src_c}, MetalPtr{sl.gdp_conv.gpu_addr}, n_c);
  }

  // Save Loops 1..3 + Output GDP slots right before K=target_loops verify so partial-accept
  // rollback restores all 50 recurrent+output slots on-device without host snapshot copies,
  // AND reuse matching L0..L13 unconditioned h_in prefix tokens!
  [[nodiscard]] bool prepare_spec_verify_chunk(
      SlotState& sl,
      int32_t /*slot_idx*/,
      std::span<const int32_t> chunk_toks,
      int32_t target_loops,
      bool& out_skip_input_block,
      std::string& err) {
    out_skip_input_block = false;
    if (!ensure_spec_buffers(err)) return false;
    const uint32_t T = static_cast<uint32_t>(chunk_toks.size());

    // Snapshot remaining recurrent loops (depth >= spec_draft_loops_) + output slots (at offset 44)
    // so spec_rewind_to_checkpoint(..., /*full_loop_restore=*/true) can roll back a partial verify!
    if (target_loops > spec_draft_loops_) {
      const uint32_t start_slot = static_cast<uint32_t>(6 + 11 * spec_draft_loops_);
      const uint32_t extra_slots = static_cast<uint32_t>(11 * (4 - spec_draft_loops_));
      const uint32_t ex_s_n = extra_slots * static_cast<uint32_t>(kGdpSFloats);
      const uint32_t ex_c_n = extra_slots * static_cast<uint32_t>(kGdpConvFloats);
      const uint64_t src_s = sl.gdp_s.gpu_addr + static_cast<size_t>(start_slot * kGdpSFloats) * sizeof(float);
      const uint64_t src_c = sl.gdp_conv.gpu_addr + static_cast<size_t>(start_slot * kGdpConvFloats) * sizeof(float);
      const uint64_t dst_s = d_spec_rec_out_gdp_s_.gpu_addr +
                             static_cast<size_t>((start_slot - 6u) * kGdpSFloats) * sizeof(float);
      const uint64_t dst_c = d_spec_rec_out_gdp_conv_.gpu_addr +
                             static_cast<size_t>((start_slot - 6u) * kGdpConvFloats) * sizeof(float);
      if (!enqueue_kernel(k_copy_f32_, (ex_s_n + 1023u) / 1024u, 1u, 1u, 256u, 1u, 1u, err,
                          MetalPtr{src_s}, MetalPtr{dst_s}, ex_s_n) ||
          !enqueue_kernel(k_copy_f32_, (ex_c_n + 1023u) / 1024u, 1u, 1u, 256u, 1u, 1u, err,
                          MetalPtr{src_c}, MetalPtr{dst_c}, ex_c_n)) {
        return false;
      }
    }
    {
      const uint32_t out_s_n = static_cast<uint32_t>(kOutGdpCount * kGdpSFloats);
      const uint32_t out_c_n = static_cast<uint32_t>(kOutGdpCount * kGdpConvFloats);
      const uint64_t out_s_va = sl.gdp_s.gpu_addr + static_cast<size_t>(kOutGdpFirstSlot * kGdpSFloats) * sizeof(float);
      const uint64_t out_c_va = sl.gdp_conv.gpu_addr + static_cast<size_t>(kOutGdpFirstSlot * kGdpConvFloats) * sizeof(float);
      const uint64_t dst_out_s = d_spec_rec_out_gdp_s_.gpu_addr + static_cast<size_t>(44u * kGdpSFloats) * sizeof(float);
      const uint64_t dst_out_c = d_spec_rec_out_gdp_conv_.gpu_addr + static_cast<size_t>(44u * kGdpConvFloats) * sizeof(float);
      if (!enqueue_kernel(k_copy_f32_, (out_s_n + 1023u) / 1024u, 1u, 1u, 256u, 1u, 1u, err,
                          MetalPtr{out_s_va}, MetalPtr{dst_out_s}, out_s_n) ||
          !enqueue_kernel(k_copy_f32_, (out_c_n + 1023u) / 1024u, 1u, 1u, 256u, 1u, 1u, err,
                          MetalPtr{out_c_va}, MetalPtr{dst_out_c}, out_c_n)) {
        return false;
      }
    }

    uint32_t P = 0u;
    while (P < T && P < spec_len_ && chunk_toks[P] == spec_tokens_[P]) {
      ++P;
    }
    if (P == 0u) {
      if (spec_in_cursor_ != 0u) {
        if (!restore_spec_input_gdp(sl, 0u, err)) return false;
      }
      spec_len_ = 0u;
      return true;
    }

    if (spec_in_cursor_ != P) {
      if (!restore_spec_input_gdp(sl, P, err)) return false;
    }
    spec_len_ = P;
    const uint32_t tail_n = T - P;
    if (tail_n > 0u) {
      // Flush pending device copies before writing tail embeddings into UMA d_hidden_.host_ptr!
      if (!flush_burst(true, err)) return false;
      float* dst = reinterpret_cast<float*>(d_hidden_.host_ptr);
      for (uint32_t j = 0u; j < tail_n; ++j) {
        gather_embedding_row(chunk_toks[P + j], dst + static_cast<size_t>(j) * 3072u);
      }
      const uint32_t tail_pos = static_cast<uint32_t>(spec_base_pos_) + P;
      for (int32_t l = 0; l < 14; ++l) {
        if (!run_layer_gpu(sl, l, 0, 0, tail_n, tail_pos, d_hidden_.gpu_addr, nullptr, 1.0, err,
                           l > 0, (l < 13) ? (l + 1) : -1, false)) {
          return false;
        }
      }
      const uint32_t tail_floats = tail_n * 3072u;
      const uint64_t dst_h = d_spec_h_in_.gpu_addr + static_cast<size_t>(P) * 3072u * sizeof(float);
      if (!enqueue_kernel(k_copy_f32_, (tail_floats + 1023u) / 1024u, 1u, 1u, 256u, 1u, 1u, err,
                          MetalPtr{d_hidden_.gpu_addr}, MetalPtr{dst_h}, tail_floats)) {
        return false;
      }
      for (uint32_t j = 0u; j < tail_n; ++j) {
        spec_tokens_[P + j] = chunk_toks[P + j];
      }
      spec_len_ = T;
      spec_in_cursor_ = T;
      if (!save_spec_input_gdp(sl, T, err)) return false;
    }

    const uint32_t chunk_floats = T * 3072u;
    if (!enqueue_kernel(k_copy_f32_, (chunk_floats + 1023u) / 1024u, 1u, 1u, 256u, 1u, 1u, err,
                        MetalPtr{d_spec_h_in_.gpu_addr}, MetalPtr{d_h_in_.gpu_addr}, chunk_floats) ||
        !enqueue_kernel(k_copy_f32_, (chunk_floats + 1023u) / 1024u, 1u, 1u, 256u, 1u, 1u, err,
                        MetalPtr{d_spec_h_in_.gpu_addr}, MetalPtr{d_state_.gpu_addr}, chunk_floats)) {
      return false;
    }
    out_skip_input_block = true;
    return true;
  }

  [[nodiscard]] bool ensure_l37_buf(std::string& err) {
    if (d_l37_dev_.valid()) return true;
    if (!flush_burst(true, err)) return false;
    const size_t bytes = static_cast<size_t>(opts_.max_chunk) * 3072u * sizeof(float);
    return alloc_uma_buf(bytes, d_l37_dev_, err, &scratch_vram_bytes_);
  }

  [[nodiscard]] bool ensure_z3_buffers(std::string& err) {
    if (d_z3_hidden_.valid()) return true;
    if (!flush_burst(true, err)) return false;
    const size_t C = static_cast<size_t>(opts_.max_chunk);
    const size_t vocab_bytes = static_cast<size_t>(cfg_.vocab_size) * sizeof(float);
    const size_t z3_gdp_s_bytes = static_cast<size_t>(kOutGdpCount) * kGdpSFloats * sizeof(float);
    const size_t z3_gdp_c_bytes = static_cast<size_t>(kOutGdpCount) * kGdpConvFloats * sizeof(float);
    return alloc_uma_buf(3072u * 4u, d_z3_hidden_, err, &scratch_vram_bytes_) &&
           alloc_uma_buf(z3_gdp_s_bytes, d_z3_gdp_s_, err, &scratch_vram_bytes_) &&
           alloc_uma_buf(z3_gdp_c_bytes, d_z3_gdp_conv_, err, &scratch_vram_bytes_) &&
           alloc_uma_buf(z3_gdp_s_bytes, d_z3_gdp_s_post_, err, &scratch_vram_bytes_) &&
           alloc_uma_buf(z3_gdp_c_bytes, d_z3_gdp_conv_post_, err, &scratch_vram_bytes_) &&
           alloc_uma_buf(C * kv_k_row_bytes(), d_z3_kv_k_post_, err, &scratch_vram_bytes_) &&
           alloc_uma_buf(C * kv_v_row_bytes(), d_z3_kv_v_post_, err, &scratch_vram_bytes_) &&
           alloc_uma_buf(kMaxOptionIds * sizeof(float), d_z3_opt_logits_dev_, err, &scratch_vram_bytes_) &&
           alloc_uma_buf(vocab_bytes, d_z3_full_logits_dev_, err, &scratch_vram_bytes_);
  }

  // Create a non-owning sub-allocation view inside a parent UMA scratch slab (handle == nullptr
  // so free_uma_buf() is a safe no-op and ownership stays solely with the parent slab).
  [[nodiscard]] static catalyst_metal::MetalUmaAlloc alias_uma_view(
      const catalyst_metal::MetalUmaAlloc& base, size_t byte_off, size_t bytes) noexcept {
    catalyst_metal::MetalUmaAlloc v{};
    v.handle = nullptr;
    v.host_ptr = base.host_ptr ? (static_cast<uint8_t*>(base.host_ptr) + byte_off) : nullptr;
    v.dev_ptr = base.dev_ptr ? (static_cast<uint8_t*>(base.dev_ptr) + byte_off) : nullptr;
    v.gpu_addr = base.gpu_addr + byte_off;
    v.size = bytes;
    return v;
  }

  [[nodiscard]] bool ensure_hessian_buffers(std::string& err) {
    if (d_gram_diag_dev_.valid() && d_gram_blk128_dev_.valid()) return true;
    if (!flush_burst(true, err)) return false;
    const size_t diag_bytes = 12288u * sizeof(float);
    const size_t blk_bytes = (12288u / 128u) * 128u * 128u * sizeof(float);
    return alloc_uma_buf(diag_bytes, d_gram_diag_dev_, err, &scratch_vram_bytes_) &&
           alloc_uma_buf(blk_bytes, d_gram_blk128_dev_, err, &scratch_vram_bytes_);
  }

  [[nodiscard]] static int32_t cond_state_index(int32_t loops, int32_t depth) noexcept {
    return (loops * (loops - 1)) / 2 + depth;  // 0..9
  }

  void free_snapshot(SlotSnapshot& snap) noexcept {
    if (snap.on_device && dev_) {
      if (snap.gdp_s_dev.valid()) {
        const size_t sz = snap.gdp_s_dev.size;
        vram_allocated_bytes_ = (vram_allocated_bytes_ >= sz) ? (vram_allocated_bytes_ - sz) : 0u;
        scratch_vram_bytes_ = (scratch_vram_bytes_ >= sz) ? (scratch_vram_bytes_ - sz) : 0u;
        free_uma_buf(snap.gdp_s_dev);
      }
      if (snap.gdp_conv_dev.valid()) {
        const size_t sz = snap.gdp_conv_dev.size;
        vram_allocated_bytes_ = (vram_allocated_bytes_ >= sz) ? (vram_allocated_bytes_ - sz) : 0u;
        scratch_vram_bytes_ = (scratch_vram_bytes_ >= sz) ? (scratch_vram_bytes_ - sz) : 0u;
        free_uma_buf(snap.gdp_conv_dev);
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

  void free_uma_buf(catalyst_metal::MetalUmaAlloc& b) noexcept {
    if (dev_ && b.valid()) {
      dev_->free_shared(b);
    } else {
      b = {};
    }
  }

  void free_matrix(MetalDeviceMatrix& m) noexcept {
    free_uma_buf(m.data);
    free_uma_buf(m.scales);
    free_uma_buf(m.suh);
    free_uma_buf(m.helix_v);
    free_uma_buf(m.helix_u);
    m = {};
  }

  [[nodiscard]] bool alloc_uma_buf(
      size_t bytes, catalyst_metal::MetalUmaAlloc& out, std::string& err,
      size_t* counter = nullptr) {
    const size_t aligned = std::max<size_t>((bytes + 4095u) & ~size_t{4095u}, 4096u);
    const size_t cap_bytes = opts_.max_vram_mib * 1024ull * 1024ull;
    if (cap_bytes > 0u && vram_allocated_bytes_ + aligned > cap_bytes) {
      err = "dory2-metal: UMA cap exceeded (" +
            std::to_string((vram_allocated_bytes_ + aligned) / (1024ull * 1024ull)) +
            " MiB > --max-vram-mib " + std::to_string(opts_.max_vram_mib) + ")";
      return false;
    }
    if (!dev_->alloc_shared(aligned, out, err)) return false;
    vram_allocated_bytes_ += out.size;
    if (counter) *counter += out.size;
    return true;
  }

  [[nodiscard]] bool upload_raw(
      const void* src, size_t bytes, catalyst_metal::MetalUmaAlloc& dst, std::string& err,
      size_t* counter = nullptr) {
    if (!alloc_uma_buf(bytes, dst, err, counter)) return false;
    if (bytes > 0u && src != nullptr) {
      std::memcpy(dst.host_ptr, src, bytes);
    }
    return true;
  }

  [[nodiscard]] bool upload_f32_vec(
      const std::vector<float>& v, catalyst_metal::MetalUmaAlloc& dst, std::string& err,
      size_t* counter = nullptr) {
    return upload_raw(v.data(), v.size() * sizeof(float), dst, err, counter);
  }

  template <typename... Args>
  [[nodiscard]] bool enqueue_kernel(
      const catalyst_metal::MetalKernelInfo* kern,
      uint32_t gx, uint32_t gy, uint32_t gz,
      uint32_t bx, uint32_t by, uint32_t bz,
      std::string& err,
      const Args&... args) {
    return enqueue_kernel_b(true, kern, gx, gy, gz, bx, by, bz, err, args...);
  }

  template <typename... Args>
  [[nodiscard]] bool enqueue_kernel_nb(
      const catalyst_metal::MetalKernelInfo* kern,
      uint32_t gx, uint32_t gy, uint32_t gz,
      uint32_t bx, uint32_t by, uint32_t bz,
      std::string& err,
      const Args&... args) {
    return enqueue_kernel_b(false, kern, gx, gy, gz, bx, by, bz, err, args...);
  }

  template <typename... Args>
  [[nodiscard]] bool enqueue_kernel_b(
      bool barrier,
      const catalyst_metal::MetalKernelInfo* kern,
      uint32_t gx, uint32_t gy, uint32_t gz,
      uint32_t bx, uint32_t by, uint32_t bz,
      std::string& err,
      const Args&... args) {
    if (!kern || !kern->valid()) {
      err = "dory2-metal: null kernel pointer";
      return false;
    }
    if (kprof_enabled_) {
      kprof_packer_.pack_all(args...);
      const uint32_t off = static_cast<uint32_t>(kprof_seq_.arg_blob.size());
      const uint32_t sz = static_cast<uint32_t>(kprof_packer_.size());
      kprof_seq_.arg_blob.insert(
          kprof_seq_.arg_blob.end(), kprof_packer_.data(), kprof_packer_.data() + sz);
      kprof_seq_.dispatches.push_back(
          catalyst_metal::MetalDispatch{kern, gx, gy, gz, bx, by, bz, off, sz, barrier});
      return true;
    }
    return burst_->push_args(*kern, gx, gy, gz, bx, by, bz, barrier, err, args...);
  }

  [[nodiscard]] bool flush_burst(bool wait_completion, std::string& err) {
    if (kprof_enabled_) {
      if (kprof_seq_.dispatches.empty()) {
        return wait_completion ? dev_->synchronize(err) : true;
      }
      const bool ok = dev_->replay_sequence(kprof_seq_, wait_completion, err);
      kprof_seq_.clear();
      return ok;
    }
    if (!burst_) return true;
    return wait_completion ? burst_->submit_and_wait(err) : burst_->submit_async(err);
  }

  [[nodiscard]] bool load_dory2_metal_module(std::string& err) {
    const std::string src_path = find_default_metal_src(opts_.metal_src_path);
    if (!src_path.empty()) {
      const std::filesystem::path p(src_path);
      if (p.extension() == ".metallib") {
        return mod_.load_metallib_file(*dev_, src_path, err);
      }
      std::ifstream ifs(p, std::ios::binary);
      if (!ifs) {
        err = "dory2-metal: failed to open shader source: " + src_path;
        return false;
      }
      std::ostringstream oss;
      oss << ifs.rdbuf();
      return mod_.load_from_source(*dev_, oss.str(), p.filename().string(), err);
    }
    return mod_.load_default_directory(*dev_, err);
  }

  [[nodiscard]] bool resolve_kernels(std::string& err) {
    auto req = [&](const char* name, const catalyst_metal::MetalKernelInfo*& dst) -> bool {
      return mod_.resolve(name, dst, err);
    };
    return req("k_dory2_copy_f32", k_copy_f32_) &&
           req("k_dory2_zero_f32", k_zero_f32_) &&
           req("k_dory2_gather_rows_f32", k_gather_rows_f32_) &&
           req("k_dory2_gemv_bf16", k_gemv_bf16_) &&
           req("k_dory2_gemm_bf16", k_gemm_bf16_) &&
           req("k_dory2_quant_x_q8_1", k_quant_x_q8_1_) &&
           req("k_dory2_gemv_q8_0_soa", k_gemv_q8_0_soa_) &&
           req("k_dory2_gemv_q8_0_soa_multi", k_gemv_q8_0_soa_multi_) &&
           req("k_dory2_gemm_q8_0", k_gemm_q8_0_) &&
           req("k_dory2_fitq2_prep_x", k_fitq2_prep_x_) &&
           req("k_dory2_gemv_fitq2_t5p5", k_gemv_fitq2_t5p5_) &&
           req("k_dory2_gemv_fitq2_t5p5_multi", k_gemv_fitq2_t5p5_multi_) &&
           req("k_dory2_gemm_fitq2_t5p5_m8_amx", k_gemm_fitq2_t5p5_m8_amx_) &&
           req("k_dory2_gemv_fitq2_gen", k_gemv_fitq2_gen_) &&
           req("k_dory2_gemm_fitq2_t5p5", k_gemm_fitq2_t5p5_) &&
           req("k_dory2_gemm_fitq2_t5p5_m32", k_gemm_fitq2_t5p5_m32_) &&
           req("k_dory2_gemm_fitq2_gen", k_gemm_fitq2_gen_) &&
           req("k_dory2_unpack_t5p5_i8", k_unpack_t5p5_i8_) &&
           req("k_dory2_gemv_i8", k_gemv_i8_) &&
           req("k_dory2_gemv_i8_multi", k_gemv_i8_multi_) &&
           req("k_dory2_gemm_i8_amx", k_gemm_i8_amx_) &&
           req("k_dory2_gemm_i8_amx_m32", k_gemm_i8_amx_m32_) &&
           req("k_dory2_lm_head_exact_slice_bf16", k_lm_head_exact_slice_bf16_) &&
           req("k_dory2_lm_head_gather_bf16", k_lm_head_gather_bf16_) &&
           req("k_dory2_lm_head_gather_bf16_packed", k_lm_head_gather_bf16_packed_) &&
           req("k_dory2_lm_head_exact_slice_q8_0", k_lm_head_exact_slice_q8_0_) &&
           req("k_dory2_lm_head_gather_q8_0", k_lm_head_gather_q8_0_) &&
           req("k_dory2_lm_head_gather_q8_0_packed", k_lm_head_gather_q8_0_packed_) &&
           req("k_dory2_rmsnorm", k_rmsnorm_) &&
           req("k_dory2_affine_mod", k_affine_mod_) &&
           req("k_dory2_rmsnorm_affine_mod", k_rmsnorm_affine_mod_) &&
           req("k_dory2_rmsnorm_affine_mod_q8", k_rmsnorm_affine_mod_q8_) &&
           req("k_dory2_add_rmsnorm", k_add_rmsnorm_) &&
           req("k_dory2_gated_residual_rmsnorm_affine", k_gated_residual_rmsnorm_affine_) &&
           req("k_dory2_gated_residual_rmsnorm_affine_q8", k_gated_residual_rmsnorm_affine_q8_) &&
           req("k_dory2_adapter_scale", k_adapter_scale_) &&
           req("k_dory2_adapter_scale_up_bf16", k_adapter_scale_up_bf16_) &&
           req("k_dory2_gated_residual", k_gated_residual_) &&
           req("k_dory2_add", k_add_) &&
           req("k_dory2_relu2", k_relu2_) &&
           req("k_dory2_gdp_conv1d_silu", k_gdp_conv1d_silu_) &&
           req("k_dory2_gdp_conv1d_silu_packed", k_gdp_conv1d_silu_packed_) &&
           req("k_dory2_gdp_qk_norm", k_gdp_qk_norm_) &&
           req("k_dory2_gdp_scalars", k_gdp_scalars_) &&
           req("k_dory2_gdp_scan", k_gdp_scan_) &&
           req("k_dory2_gdp_scan_packed", k_gdp_scan_packed_) &&
           req("k_dory2_gdp_gated_rmsnorm", k_gdp_gated_rmsnorm_) &&
           req("k_dory2_gdp_step_m1_fused", k_gdp_step_m1_fused_) &&
           req("k_dory2_kv_append_fp16", k_kv_append_fp16_) &&
           req("k_dory2_kv_append_fp16_batched", k_kv_append_fp16_batched_) &&
           req("k_dory2_kv_append_fp16_packed", k_kv_append_fp16_packed_) &&
           req("k_dory2_gqa_attn", k_gqa_attn_) &&
           req("k_dory2_gqa_decode_fast", k_gqa_decode_fast_) &&
           req("k_dory2_gqa_prefill_fa2", k_gqa_prefill_fa2_) &&
           req("k_dory2_gqa_attn_batched", k_gqa_attn_batched_) &&
           req("k_dory2_gqa_decode_packed", k_gqa_decode_packed_) &&
           req("k_dory2_gqa_prefill_fa2_packed", k_gqa_prefill_fa2_packed_) &&
           req((opts_.kv_quant == Dory2KvQuant::TQ8) ? "k_dory2_kv_append_tq8"
                                                     : "k_dory2_kv_append_blendq",
               k_kv_append_blendq_) &&
           req((opts_.kv_quant == Dory2KvQuant::TQ8) ? "k_dory2_kv_append_tq8_batched"
                                                     : "k_dory2_kv_append_blendq_batched",
               k_kv_append_blendq_batched_) &&
           req((opts_.kv_quant == Dory2KvQuant::TQ8) ? "k_dory2_kv_append_tq8_packed"
                                                     : "k_dory2_kv_append_blendq_packed",
               k_kv_append_blendq_packed_) &&
           req((opts_.kv_quant == Dory2KvQuant::TQ8) ? "k_dory2_gqa_attn_tq8"
                                                     : "k_dory2_gqa_attn_blendq",
               k_gqa_attn_blendq_) &&
           req((opts_.kv_quant == Dory2KvQuant::TQ8) ? "k_dory2_gqa_decode_fast_tq8"
                                                     : "k_dory2_gqa_decode_fast_blendq",
               k_gqa_decode_fast_blendq_) &&
           req((opts_.kv_quant == Dory2KvQuant::TQ8) ? "k_dory2_gqa_prefill_fa2_tq8"
                                                     : "k_dory2_gqa_prefill_fa2_blendq",
               k_gqa_prefill_fa2_blendq_) &&
           req((opts_.kv_quant == Dory2KvQuant::TQ8) ? "k_dory2_gqa_attn_batched_tq8"
                                                     : "k_dory2_gqa_attn_batched_blendq",
               k_gqa_attn_batched_blendq_) &&
           req((opts_.kv_quant == Dory2KvQuant::TQ8) ? "k_dory2_gqa_decode_packed_tq8"
                                                     : "k_dory2_gqa_decode_packed_blendq",
               k_gqa_decode_packed_blendq_) &&
           req((opts_.kv_quant == Dory2KvQuant::TQ8) ? "k_dory2_gqa_prefill_fa2_packed_tq8"
                                                     : "k_dory2_gqa_prefill_fa2_packed_blendq",
               k_gqa_prefill_fa2_packed_blendq_) &&
           req("k_dory2_seam_entry", k_seam_entry_) &&
           req("k_dory2_state_update_exit", k_state_update_exit_) &&
           req("k_dory2_argmax", k_argmax_) &&
           req("k_dory2_gram_diag", k_gram_diag_) &&
           req("k_dory2_gram_block128", k_gram_blk128_) &&
           req("k_dory2_cond_lora256_mr8", k_cond_lora256_mr8_) &&
           req("k_dory2_cond_lora256_q8_mr8", k_cond_lora256_q8_mr8_) &&
           req("k_dory2_cond_lora_down_scale_q8_m1", k_cond_lora_down_scale_q8_m1_) &&
           req("k_dory2_cond_lora_up_add_q8_m1", k_cond_lora_up_add_q8_m1_) &&
           req("k_dory2_cond_lora_down_scale_q8_mr8", k_cond_lora_down_scale_q8_mr8_) &&
           req("k_dory2_cond_lora_up_add_q8_mr8", k_cond_lora_up_add_q8_mr8_) &&
           req("k_dory2_adapter_scale_quant_q8_1", k_adapter_scale_quant_q8_1_) &&
           req("k_dory2_gemv_i8_quad", k_gemv_i8_quad_) &&
           req("k_dory2_gemv_i8_mr8_quad", k_gemv_i8_mr8_quad_) &&
           req("k_dory2_gemm_i8_m8_amx_quad", k_gemm_i8_m8_amx_quad_) &&
           req("k_dory2_gemv_fitq2_t5p5_quad", k_gemv_fitq2_t5p5_quad_) &&
           req("k_dory2_gemm_fitq2_t5p5_m8_amx_quad", k_gemm_fitq2_t5p5_m8_amx_quad_) &&
           req("k_dory2_gemv_fitq2_t5p5_multi_quad", k_gemv_fitq2_t5p5_multi_quad_) &&
           req("k_dory2_gemv_q8_0_quad", k_gemv_q8_0_quad_) &&
           req("k_dory2_gemv_q8_0_mr8_quad", k_gemv_q8_0_mr8_quad_) &&
           req("k_dory2_gemm_q8_0_m8_amx_quad", k_gemm_q8_0_m8_amx_quad_) &&
           req("k_dory2_gemv_bf16_mr8_pair", k_gemv_bf16_mr8_pair_) &&
           req("k_dory2_gemm_q8_0_bk32", k_gemm_q8_0_bk32_) &&
           req("k_dory2_gemm_q8_0_amx_h8", k_gemm_q8_0_amx_h8_) &&
           req("k_dory2_relu2_fitq2_prep_x", k_relu2_fitq2_prep_x_) &&
           req("k_dory2_relu2_quant_x_q8_1", k_relu2_quant_x_q8_1_) &&
           req("k_dory2_gdp_qk_conv_norm", k_gdp_qk_conv_norm_) &&
           req("k_dory2_gdp_vconv_scan_fused", k_gdp_vconv_scan_fused_) &&
           req("k_dory2_gdp_gated_rmsnorm_q8", k_gdp_gated_rmsnorm_q8_) &&
           req("k_dory2_gdp_wy32_gram_kh8", k_gdp_wy32_gram_kh8_) &&
           req("k_dory2_gdp_wy32_solve", k_gdp_wy32_solve_) &&
           req("k_dory2_gdp_wy32_prop_packed", k_gdp_wy32_prop_packed_);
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
          err = "dory2-metal: invalid f32 file size: " + p;
          return false;
        }
        out.resize(sz / 4u);
        std::ifstream ifs(p, std::ios::binary);
        if (!ifs.read(reinterpret_cast<char*>(out.data()), static_cast<std::streamsize>(sz))) {
          err = "dory2-metal: failed reading: " + p;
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
      err = "dory2-metal: missing tensor in weights-f32-dir: " + name;
      return false;
    }
    const muse_exl3::MixAGgufTensor* tv = find_gguf_tensor(name);
    if (!tv || tv->data == nullptr || tv->n_bytes == 0u) {
      err = "dory2-metal: missing tensor in GGUF: " + name;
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
        err = "dory2-metal: invalid Q6_K tensor size for: " + name;
        return false;
      }
      dory2_fitq2_gems::dequant_q6_k_row(tv->data, count, out.data());
    } else {
      err = "dory2-metal: unsupported host F32 decode format (" + std::to_string(tv->gguf_type) +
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
        err = "dory2-metal: missing BF16 model.embed_tokens.weight";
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
          err = "dory2-metal: embed_tokens.weight.f32 unexpected byte size";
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
      err = "dory2-metal: missing embed_tokens.weight";
      return false;
    }
    const muse_exl3::MixAGgufTensor* tv = find_gguf_tensor(name);
    if (!tv || tv->data == nullptr || tv->n_bytes == 0u) {
      err = "dory2-metal: missing embed_tokens in GGUF";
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
        err = "dory2-metal: unsupported GGUF embed_tokens format type=" + std::to_string(tv->gguf_type);
        return false;
    }
    if (tv->n_bytes != expect_bytes) {
      err = "dory2-metal: GGUF embed_tokens byte size mismatch";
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
      MetalDeviceMatrix& dst, std::string& err) {
    const muse_exl3::MixAGgufTensor* tv_v = find_gguf_tensor(name + ".helix_v");
    const muse_exl3::MixAGgufTensor* tv_u = find_gguf_tensor(name + ".helix_u");
    if (tv_v == nullptr || tv_u == nullptr) return true;
    if (tv_v->data == nullptr || tv_u->data == nullptr ||
        tv_v->gguf_type != muse_exl3::kGgufTypeBF16 ||
        tv_u->gguf_type != muse_exl3::kGgufTypeBF16 ||
        tv_v->n_dims != 2u || tv_u->n_dims != 2u ||
        tv_v->ne[0] != expected_cols || tv_u->ne[1] != expected_rows ||
        tv_v->ne[1] != tv_u->ne[0]) {
      err = "dory2-metal: malformed Helix strand metadata/dims for: " + name;
      return false;
    }
    const uint64_t r64 = tv_v->ne[1];
    if (r64 == 0u || r64 > 64u || (r64 & 7u) != 0u) {
      err = "dory2-metal: unsupported Helix rank (" + std::to_string(r64) + ") for: " + name;
      return false;
    }
    const uint32_t rank = static_cast<uint32_t>(r64);
    const size_t expect_v_bytes = static_cast<size_t>(rank) * expected_cols * 2u;
    const size_t expect_u_bytes = static_cast<size_t>(expected_rows) * rank * 2u;
    if (tv_v->n_bytes != expect_v_bytes || tv_u->n_bytes != expect_u_bytes) {
      err = "dory2-metal: Helix strand byte size mismatch for: " + name;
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
      MetalDeviceMatrix& dst, std::string& err) {
    dst = {};
    dst.rows = expected_rows;
    dst.cols = expected_cols;

    if (source_mode_ == SourceMode::Safetensors) {
      const auto* e = primary_sf_.find(name);
      if (!e || e->dtype != "BF16") {
        err = "dory2-metal: missing BF16 matrix: " + name;
        return false;
      }
      const size_t bytes = static_cast<size_t>(expected_rows) * expected_cols * 2u;
      if (e->byte_len != bytes) {
        err = "dory2-metal: byte size mismatch for " + name;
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
          err = "dory2-metal: unexpected f32 size for: " + name;
          return false;
        }
        std::vector<float> tmp_f32(elems);
        std::ifstream ifs(p, std::ios::binary);
        if (!ifs.read(reinterpret_cast<char*>(tmp_f32.data()),
                      static_cast<std::streamsize>(elems * sizeof(float)))) {
          err = "dory2-metal: failed reading f32 matrix: " + p;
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
          err = "dory2-metal: fallback BF16 mismatch for: " + name;
          return false;
        }
        dst.kind = MatrixKind::BF16;
        return upload_raw(fallback_sf_.raw_ptr(*e), bf16_bytes, dst.data, err, &weights_vram_bytes_);
      }
      err = "dory2-metal: missing matrix in f32 dir: " + name;
      return false;
    }

    // GGUF mode: native FTQ2 (T1p5..T5p5), Q8_0 (unpacked to aligned SOA), BF16, Q6_K, F16, F32.
    const muse_exl3::MixAGgufTensor* tv = find_gguf_tensor(name);
    if (!tv || tv->data == nullptr || tv->n_bytes == 0u) {
      err = "dory2-metal: missing matrix in GGUF: " + name;
      return false;
    }

    if (tv->n_bytes >= 32u && tv->data[0] == 'F' && tv->data[1] == 'T' &&
        tv->data[2] == 'Q' && tv->data[3] == '2') {
      muse_fitq2::Fitq2TensorHeader hdr{};
      muse_fitq2::Fitq2BlobLayout lay{};
      if (!muse_fitq2::parse_fitq2_header(tv->data, tv->n_bytes, hdr, lay)) {
        err = "dory2-metal: malformed FTQ2 header in GGUF for: " + name;
        return false;
      }
      if (hdr.rows != expected_rows || hdr.cols != expected_cols) {
        err = "dory2-metal: FTQ2 shape mismatch for " + name;
        return false;
      }
      dst.kind = MatrixKind::FTQ2;
      dst.fitq2_code_id = hdr.code_id;
      dst.fitq2_centre = hdr.centre_f32;
      dst.fitq2_has_suh = (hdr.flags & muse_fitq2::kFitq2FlagHasSuhHad128) != 0u;
      if (preunpack_i8_ && hdr.code_id == 5u) {
        // Pre-unpack T5P5 tiles ONCE at load into coalesced int8_t[rows, cols] (+0.78 GiB net UMA)
        // so ALL inference GEMMs/GEMVs pay ZERO trellis bit-unpack ALU!
        const size_t i8_bytes = static_cast<size_t>(expected_rows) * expected_cols;
        catalyst_metal::MetalUmaAlloc tmp_tiles{};
        if (!dev_->alloc_shared(std::max<size_t>(lay.tiles_bytes, 4096u), tmp_tiles, err)) {
          return false;
        }
        std::memcpy(tmp_tiles.host_ptr, tv->data + lay.tiles_off, lay.tiles_bytes);
        if (!alloc_uma_buf(i8_bytes, dst.data, err, &weights_vram_bytes_)) {
          dev_->free_shared(tmp_tiles);
          return false;
        }
        const uint32_t n_tc = expected_cols >> 4u;
        const bool uok =
            enqueue_kernel(k_unpack_t5p5_i8_, (n_tc + 15u) / 16u, expected_rows >> 4u, 1u,
                           256u, 1u, 1u, err,
                           MetalPtr{tmp_tiles.gpu_addr}, MetalPtr{dst.data.gpu_addr},
                           expected_rows, expected_cols) &&
            flush_burst(true, err);
        dev_->free_shared(tmp_tiles);
        if (!uok) return false;
        dst.fitq2_unpacked_i8 = true;
      } else {
        if (!upload_raw(tv->data + lay.tiles_off, lay.tiles_bytes, dst.data, err, &weights_vram_bytes_)) {
          return false;
        }
      }
      if (!upload_raw(tv->data + lay.scales_off, lay.scales_bytes, dst.scales, err, &weights_vram_bytes_)) {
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
        err = "dory2-metal: Q8_0 cols must be multiple of 32 for: " + name;
        return false;
      }
      const size_t nblk = static_cast<size_t>(expected_cols) / 32u;
      const size_t expect_bytes = static_cast<size_t>(expected_rows) * nblk * 34u;
      if (tv->n_bytes != expect_bytes) {
        err = "dory2-metal: Q8_0 byte size mismatch for: " + name;
        return false;
      }
      // Unpack packed 34B Q8_0 blocks into 32B-aligned SOA (W_qs + W_d FP16) directly in UMA.
      const size_t qs_bytes = static_cast<size_t>(expected_rows) * expected_cols;
      const size_t d_bytes = static_cast<size_t>(expected_rows) * nblk * sizeof(uint16_t);
      if (!alloc_uma_buf(qs_bytes, dst.data, err, &weights_vram_bytes_) ||
          !alloc_uma_buf(d_bytes, dst.scales, err, &weights_vram_bytes_)) {
        return false;
      }
      auto* w_qs = static_cast<uint8_t*>(dst.data.host_ptr);
      auto* w_d = static_cast<uint16_t*>(dst.scales.host_ptr);
      for (size_t r = 0; r < expected_rows; ++r) {
        const uint8_t* src_row = tv->data + r * nblk * 34u;
        uint8_t* dq = w_qs + r * expected_cols;
        uint16_t* dd = w_d + r * nblk;
        for (size_t b = 0; b < nblk; ++b) {
          const uint8_t* blk = src_row + b * 34u;
          dd[b] = static_cast<uint16_t>(blk[0]) | (static_cast<uint16_t>(blk[1]) << 8u);
          std::memcpy(dq + b * 32u, blk + 2u, 32u);
        }
      }
      dst.kind = MatrixKind::Q8_0;
      return maybe_upload_gguf_helix_strand(name, expected_rows, expected_cols, dst, err);
    }

    if (tv->gguf_type == muse_exl3::kGgufTypeBF16) {
      const size_t expect_bytes = static_cast<size_t>(expected_rows) * expected_cols * 2u;
      if (tv->n_bytes != expect_bytes) {
        err = "dory2-metal: BF16 GGUF size mismatch for: " + name;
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
      err = "dory2-metal: matrix element count mismatch for: " + name;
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
                            catalyst_metal::MetalUmaAlloc& dst) -> bool {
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
                                  catalyst_metal::MetalUmaAlloc& dst) -> bool {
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

  [[nodiscard]] bool is_blendq() const noexcept {
    return dory2_is_tq_kv(opts_.kv_quant);
  }
  [[nodiscard]] bool is_tq8_kv() const noexcept {
    return opts_.kv_quant == Dory2KvQuant::TQ8;
  }

  [[nodiscard]] bool is_elastic_kv() const noexcept {
    return opts_.elastic_kv && kv_pool_.active();
  }

  [[nodiscard]] uint32_t kv_layer_tokens() const noexcept {
    return is_elastic_kv() ? static_cast<uint32_t>(kv_pool_.total_tokens())
                           : static_cast<uint32_t>(opts_.max_ctx);
  }

  [[nodiscard]] uint64_t slot_kv_k_base_va(const SlotState& sl) const noexcept {
    return is_elastic_kv() ? k_pool_.gpu_addr : sl.k_cache.gpu_addr;
  }

  [[nodiscard]] uint64_t slot_kv_v_base_va(const SlotState& sl) const noexcept {
    return is_elastic_kv() ? v_pool_.gpu_addr : sl.v_cache.gpu_addr;
  }

  [[nodiscard]] uint64_t slot_page_table_va(int32_t slot) const noexcept {
    if (!is_elastic_kv()) return 0ull;
    return d_page_table_.gpu_addr +
           static_cast<size_t>(slot) * static_cast<size_t>(kv_pool_.max_pages_per_slot()) *
               sizeof(int32_t);
  }

  [[nodiscard]] int32_t page_table_stride() const noexcept {
    return is_elastic_kv() ? kv_pool_.max_pages_per_slot() : 0;
  }

  void sync_slot_page_table_row(int32_t slot) noexcept {
    if (!is_elastic_kv() || !d_page_table_.valid()) return;
    const size_t stride = static_cast<size_t>(kv_pool_.max_pages_per_slot());
    auto* dst = reinterpret_cast<int32_t*>(d_page_table_.host_ptr) +
                static_cast<size_t>(slot) * stride;
    std::memcpy(dst, kv_pool_.slot_row(slot), stride * sizeof(int32_t));
  }

  [[nodiscard]] bool ensure_slot_kv_pages(
      int32_t slot, int32_t required_seq_len, std::string& err) {
    if (!is_elastic_kv()) return true;
    bool dirty = false;
    if (!kv_pool_.ensure_pages(slot, required_seq_len, dirty, err)) return false;
    if (dirty) sync_slot_page_table_row(slot);
    return true;
  }

  // Save (`save == true`) or restore (`save == false`) vattn=14 KV slice [start_pos, start_pos + len)
  // between the slot's KV storage (contiguous or paged) and d_z3_kv_{k,v}_post_.
  [[nodiscard]] bool copy_z3_vattn14_kv_slice(
      const SlotState& sl, uint32_t start_pos, uint32_t len, bool save, std::string& err) {
    if (len == 0u) return true;
    const size_t k_row = kv_k_row_bytes();
    const size_t v_row = kv_v_row_bytes();
    const uint64_t k_layer_base = slot_kv_k_base_va(sl) + static_cast<size_t>(14) * layer_k_bytes_;
    const uint64_t v_layer_base = slot_kv_v_base_va(sl) + static_cast<size_t>(14) * layer_v_bytes_;
    if (!is_elastic_kv()) {
      const uint64_t k_kv_va = k_layer_base + static_cast<size_t>(start_pos) * k_row;
      const uint64_t v_kv_va = v_layer_base + static_cast<size_t>(start_pos) * v_row;
      const uint32_t k_f32 = len * static_cast<uint32_t>(k_row / 4u);
      const uint32_t v_f32 = len * static_cast<uint32_t>(v_row / 4u);
      return enqueue_kernel(k_copy_f32_, (k_f32 + 1023u) / 1024u, 1u, 1u, 256u, 1u, 1u, err,
                            MetalPtr{save ? k_kv_va : d_z3_kv_k_post_.gpu_addr},
                            MetalPtr{save ? d_z3_kv_k_post_.gpu_addr : k_kv_va}, k_f32) &&
             enqueue_kernel(k_copy_f32_, (v_f32 + 1023u) / 1024u, 1u, 1u, 256u, 1u, 1u, err,
                            MetalPtr{save ? v_kv_va : d_z3_kv_v_post_.gpu_addr},
                            MetalPtr{save ? d_z3_kv_v_post_.gpu_addr : v_kv_va}, v_f32);
    }
    const int32_t* pt = kv_pool_.slot_row(sl.slot_idx);
    uint32_t done = 0u;
    while (done < len) {
      const uint32_t cur_pos = start_pos + done;
      const uint32_t lp = cur_pos >> static_cast<uint32_t>(kDory2KvPageShift);
      const uint32_t in_pg = cur_pos & static_cast<uint32_t>(kDory2KvPageMask);
      const uint32_t take =
          std::min<uint32_t>(len - done, static_cast<uint32_t>(kDory2KvPageTokens) - in_pg);
      const int32_t pp = pt[lp];
      if (pp < 0) {
        err = "dory2-metal: unmapped KV page during z3 save/restore";
        return false;
      }
      const uint32_t phys_tok =
          static_cast<uint32_t>(pp) * static_cast<uint32_t>(kDory2KvPageTokens) + in_pg;
      const uint64_t k_kv_va = k_layer_base + static_cast<size_t>(phys_tok) * k_row;
      const uint64_t v_kv_va = v_layer_base + static_cast<size_t>(phys_tok) * v_row;
      const uint64_t k_buf_va = d_z3_kv_k_post_.gpu_addr + static_cast<size_t>(done) * k_row;
      const uint64_t v_buf_va = d_z3_kv_v_post_.gpu_addr + static_cast<size_t>(done) * v_row;
      const uint32_t k_f32 = take * static_cast<uint32_t>(k_row / 4u);
      const uint32_t v_f32 = take * static_cast<uint32_t>(v_row / 4u);
      if (!enqueue_kernel(k_copy_f32_, (k_f32 + 1023u) / 1024u, 1u, 1u, 256u, 1u, 1u, err,
                          MetalPtr{save ? k_kv_va : k_buf_va},
                          MetalPtr{save ? k_buf_va : k_kv_va}, k_f32) ||
          !enqueue_kernel(k_copy_f32_, (v_f32 + 1023u) / 1024u, 1u, 1u, 256u, 1u, 1u, err,
                          MetalPtr{save ? v_kv_va : v_buf_va},
                          MetalPtr{save ? v_buf_va : v_kv_va}, v_f32)) {
        return false;
      }
      done += take;
    }
    return true;
  }

  [[nodiscard]] size_t kv_k_row_bytes() const noexcept {
    return dory2_kv_k_row_bytes(opts_.kv_quant);
  }

  [[nodiscard]] size_t kv_v_row_bytes() const noexcept {
    return dory2_kv_v_row_bytes(opts_.kv_quant);
  }

  [[nodiscard]] bool allocate_runtime_state(std::string& err) {
    slots_.resize(static_cast<size_t>(opts_.num_slots));
    const size_t gdp_s_bytes = static_cast<size_t>(kNumVirtualGdp) * kGdpSFloats * sizeof(float);
    const size_t gdp_c_bytes = static_cast<size_t>(kNumVirtualGdp) * kGdpConvFloats * sizeof(float);

    if (opts_.elastic_kv) {
      if (!kv_pool_.init(opts_.num_slots, opts_.max_ctx, opts_.kv_pool_tokens, err)) {
        return false;
      }
      layer_k_bytes_ = static_cast<size_t>(kv_pool_.total_tokens()) * kv_k_row_bytes();
      layer_v_bytes_ = static_cast<size_t>(kv_pool_.total_tokens()) * kv_v_row_bytes();
      const size_t k_pool_bytes = static_cast<size_t>(kNumVirtualAttn) * layer_k_bytes_;
      const size_t v_pool_bytes = static_cast<size_t>(kNumVirtualAttn) * layer_v_bytes_;
      if (!alloc_uma_buf(k_pool_bytes, k_pool_, err, &kv_vram_bytes_) ||
          !alloc_uma_buf(v_pool_bytes, v_pool_, err, &kv_vram_bytes_) ||
          !alloc_uma_buf(kv_pool_.host_table_bytes(), d_page_table_, err, &kv_vram_bytes_)) {
        return false;
      }
      std::memcpy(d_page_table_.host_ptr, kv_pool_.host_table_data(), kv_pool_.host_table_bytes());
      for (int32_t s = 0; s < opts_.num_slots; ++s) {
        auto& sl = slots_[static_cast<size_t>(s)];
        sl.slot_idx = s;
        sl.pos = 0;
        if (!alloc_uma_buf(gdp_s_bytes, sl.gdp_s, err, &gdp_vram_bytes_) ||
            !alloc_uma_buf(gdp_c_bytes, sl.gdp_conv, err, &gdp_vram_bytes_)) {
          return false;
        }
        std::memset(sl.gdp_s.host_ptr, 0, gdp_s_bytes);
        std::memset(sl.gdp_conv.host_ptr, 0, gdp_c_bytes);
      }
    } else {
      kv_pool_.reset();
      layer_k_bytes_ = static_cast<size_t>(opts_.max_ctx) * kv_k_row_bytes();
      layer_v_bytes_ = static_cast<size_t>(opts_.max_ctx) * kv_v_row_bytes();
      const size_t k_bytes_per_slot = static_cast<size_t>(kNumVirtualAttn) * layer_k_bytes_;
      const size_t v_bytes_per_slot = static_cast<size_t>(kNumVirtualAttn) * layer_v_bytes_;
      for (int32_t s = 0; s < opts_.num_slots; ++s) {
        auto& sl = slots_[static_cast<size_t>(s)];
        sl.slot_idx = s;
        sl.pos = 0;
        if (!alloc_uma_buf(k_bytes_per_slot, sl.k_cache, err, &kv_vram_bytes_) ||
            !alloc_uma_buf(v_bytes_per_slot, sl.v_cache, err, &kv_vram_bytes_)) {
          return false;
        }
        if (!alloc_uma_buf(gdp_s_bytes, sl.gdp_s, err, &gdp_vram_bytes_) ||
            !alloc_uma_buf(gdp_c_bytes, sl.gdp_conv, err, &gdp_vram_bytes_)) {
          return false;
        }
        std::memset(sl.gdp_s.host_ptr, 0, gdp_s_bytes);
        std::memset(sl.gdp_conv.host_ptr, 0, gdp_c_bytes);
      }
    }

    const size_t C = static_cast<size_t>(opts_.max_chunk);
    const size_t vocab_bytes = static_cast<size_t>(cfg_.vocab_size) * sizeof(float);
    const size_t max_b = static_cast<size_t>(std::max<int32_t>(1, opts_.num_slots));
    max_batch_opts_ = std::max<size_t>(4096u, max_b * 128u);

    auto uma_s = [&](size_t bytes, catalyst_metal::MetalUmaAlloc& b) -> bool {
      return alloc_uma_buf(bytes, b, err, &scratch_vram_bytes_);
    };

    const bool ok =
        uma_s(C * 3072u * 4u, d_hidden_) &&
        uma_s(C * 3072u * 4u, d_h_in_) &&
        uma_s(C * 3072u * 4u, d_state_) &&
        uma_s(C * 3072u * 4u, d_loop_input_) &&
        uma_s(C * 3072u * 4u, d_normed_) &&
        uma_s(C * 256u * 4u, d_adapter_) &&
        uma_s(C * 64u * sizeof(float), d_helix_mid_) &&
        uma_s(C * 3072u * 4u, d_mixer_out_) &&
        uma_s(C * 12288u * 4u, d_mlp_buf_) &&
        uma_s(C * 11264u * 4u, d_conv_out_) &&
        uma_s(C * 96u * 4u, d_a_raw_) &&
        uma_s(C * 288u * 4u, d_b_raw_) &&
        uma_s(C * 3072u * 4u, d_z_buf_) &&
        uma_s(preunpack_i8_ ? 4096u : (12288u * 3072u), d_t5p5_w_i8_) &&
        uma_s(vocab_bytes, d_logits_dev_) &&
        uma_s(4096u, d_argmax_dev_) &&
        uma_s(3072u * 4u, d_s3_dev_) &&
        uma_s(3072u * 4u, d_s4_dev_) &&
        uma_s(max_batch_opts_ * sizeof(int32_t), d_opt_ids_dev_) &&
        uma_s(max_batch_opts_ * sizeof(int32_t), d_opt_row_ids_dev_) &&
        uma_s(max_batch_opts_ * sizeof(float), d_z4_opt_logits_dev_) &&
        uma_s(max_b * sizeof(uint64_t), d_slot_gdp_s_ptrs_dev_) &&
        uma_s(max_b * sizeof(uint64_t), d_slot_gdp_conv_ptrs_dev_) &&
        uma_s(max_b * sizeof(uint64_t), d_slot_kv_k_ptrs_dev_) &&
        uma_s(max_b * sizeof(uint64_t), d_slot_kv_v_ptrs_dev_) &&
        uma_s(max_b * sizeof(int32_t), d_batch_slots_dev_) &&
        uma_s(max_b * sizeof(uint32_t), d_batch_pos_dev_) &&
        uma_s(max_b * sizeof(int32_t), d_batch_row_idx_dev_) &&
        uma_s(max_b * sizeof(PackedSliceMetaDev), d_packed_slices_dev_) &&
        uma_s(max_b * 3072u * sizeof(float), d_batch_s3_dev_) &&
        uma_s(max_b * 3072u * sizeof(float), d_batch_s4_dev_) &&
        uma_s(max_b * 3072u * sizeof(float), d_batch_h_final_dev_) &&
        uma_s(65536u, d_gdp_qk_small_);
    if (!ok) return false;

    // Alias mutually-exclusive per-layer activation scratch onto owned slabs (saves ~570 MiB at C=4096):
    //   - d_x_hat_ (conditioned layers l>=14) aliases d_normed_ (unconditioned layers l<14).
    //   - d_readout_ (GDP scan output -> gated RMSNorm) aliases d_mixer_out_ (o_proj output).
    //   - d_mlp_buf_ (48 KiB*C) backs: (1) MLP activation, (2) GDP d_conv_raw_ (44 KiB*C),
    //     (3) GDP phase-2 d_q_norm_/d_k_norm_/d_decay_/d_beta_ (post-conv1d), and
    //     (4) FullAttn d_q_attn_/d_k_attn_/d_v_attn_ (20 KiB*C).
    //   - d_conv_out_ (44 KiB*C, live only between GDP conv1d and scan) backs non-overlapping
    //     d_fitq2_xq8_/d_fitq2_xds_/d_q8_x_qs_/d_q8_x_d_/d_attn_out_ (39 KiB*C total).
    auto align256 = [](size_t n) noexcept -> size_t { return (n + 255u) & ~size_t{255u}; };
    d_x_hat_ = alias_uma_view(d_normed_, 0u, C * 3072u * 4u);
    d_readout_ = alias_uma_view(d_mixer_out_, 0u, C * 3072u * 4u);

    d_conv_raw_ = alias_uma_view(d_mlp_buf_, 0u, C * 11264u * 4u);
    {
      size_t off = 0u;
      d_q_attn_ = alias_uma_view(d_mlp_buf_, off, C * 3072u * 4u);
      off += align256(C * 3072u * 4u);
      d_k_attn_ = alias_uma_view(d_mlp_buf_, off, C * 1024u * 4u);
      off += align256(C * 1024u * 4u);
      d_v_attn_ = alias_uma_view(d_mlp_buf_, off, C * 1024u * 4u);
    }
    {
      size_t off = 0u;
      d_q_norm_ = alias_uma_view(d_mlp_buf_, off, C * 512u * 4u);
      off += align256(C * 512u * 4u);
      d_k_norm_ = alias_uma_view(d_mlp_buf_, off, C * 1536u * 4u);
      off += align256(C * 1536u * 4u);
      d_decay_ = alias_uma_view(d_mlp_buf_, off, C * 96u * 4u);
      off += align256(C * 96u * 4u);
      d_beta_ = alias_uma_view(d_mlp_buf_, off, C * 288u * 4u);
    }
    {
      size_t off = 0u;
      d_fitq2_xq8_ = alias_uma_view(d_conv_out_, off, C * 12288u);
      off += align256(C * 12288u);
      d_fitq2_xds_ = alias_uma_view(d_conv_out_, off, C * (12288u / 128u) * 8u);
      off += align256(C * (12288u / 128u) * 8u);
      d_q8_x_qs_ = alias_uma_view(d_conv_out_, off, C * 12288u);
      off += align256(C * 12288u);
      d_q8_x_d_ = alias_uma_view(d_conv_out_, off, C * (12288u / 32u) * 4u);
      off += align256(C * (12288u / 32u) * 4u);
      d_attn_out_ = alias_uma_view(d_conv_out_, off, C * 3072u * 4u);
    }

    auto* ps = reinterpret_cast<uint64_t*>(d_slot_gdp_s_ptrs_dev_.host_ptr);
    auto* pc = reinterpret_cast<uint64_t*>(d_slot_gdp_conv_ptrs_dev_.host_ptr);
    auto* pk = reinterpret_cast<uint64_t*>(d_slot_kv_k_ptrs_dev_.host_ptr);
    auto* pv = reinterpret_cast<uint64_t*>(d_slot_kv_v_ptrs_dev_.host_ptr);
    for (size_t s = 0; s < slots_.size(); ++s) {
      ps[s] = slots_[s].gdp_s.gpu_addr;
      pc[s] = slots_[s].gdp_conv.gpu_addr;
      pk[s] = slot_kv_k_base_va(slots_[s]);
      pv[s] = slot_kv_v_base_va(slots_[s]);
    }
    return true;
  }

  [[nodiscard]] static bool same_fitq2_suh(
      const MetalDeviceMatrix& a, const MetalDeviceMatrix& b) noexcept {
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
      uint64_t fallback_full_dev_va,
      std::string& err) {
    const uint32_t cols = 3072u;
    const uint32_t vocab = static_cast<uint32_t>(cfg_.vocab_size);
    if (can_fast_gather_options() && lm_head_.kind == MatrixKind::BF16) {
      return enqueue_kernel(
          k_lm_head_gather_bf16_, (n_opts + 3u) / 4u, 1u, 1u, 128u, 1u, 1u, err,
          MetalPtr{lm_head_.data.gpu_addr}, MetalPtr{d_opt_ids_dev_.gpu_addr}, MetalPtr{h_va},
          MetalPtr{out_opt_dev_va}, n_opts, cols, vocab);
    }
    if (can_fast_gather_options() && lm_head_.kind == MatrixKind::Q8_0) {
      return enqueue_kernel(
                 k_quant_x_q8_1_, ((cols >> 5u) + 7u) / 8u, 1u, 1u, 256u, 1u, 1u, err,
                 MetalPtr{h_va}, MetalPtr{d_q8_x_qs_.gpu_addr}, MetalPtr{d_q8_x_d_.gpu_addr},
                 1u, cols) &&
             enqueue_kernel(
                 k_lm_head_gather_q8_0_, (n_opts + 3u) / 4u, 1u, 1u, 128u, 1u, 1u, err,
                 MetalPtr{lm_head_.data.gpu_addr}, MetalPtr{lm_head_.scales.gpu_addr},
                 MetalPtr{d_opt_ids_dev_.gpu_addr},
                 MetalPtr{d_q8_x_qs_.gpu_addr}, MetalPtr{d_q8_x_d_.gpu_addr},
                 MetalPtr{out_opt_dev_va}, n_opts, cols, vocab);
    }
    return launch_linear(lm_head_, h_va, 0ull, fallback_full_dev_va, 1u, 0u, 0u, 0u, err);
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
    if (can_fast_gather_options() && total_opts <= max_batch_opts_) {
      // Wait for prior burst before CPU writes d_opt_ids_dev_ / d_opt_row_ids_dev_.
      if (!flush_burst(true, err)) return false;
      auto* tok_dst = reinterpret_cast<int32_t*>(d_opt_ids_dev_.host_ptr);
      auto* row_dst = reinterpret_cast<int32_t*>(d_opt_row_ids_dev_.host_ptr);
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
      const uint32_t cols = 3072u;
      const uint32_t vocab = static_cast<uint32_t>(cfg_.vocab_size);
      if (lm_head_.kind == MatrixKind::BF16) {
        if (!enqueue_kernel(k_lm_head_gather_bf16_packed_, (total_opts + 3u) / 4u, 1u, 1u,
                            128u, 1u, 1u, err,
                            MetalPtr{lm_head_.data.gpu_addr}, MetalPtr{d_opt_ids_dev_.gpu_addr},
                            MetalPtr{d_opt_row_ids_dev_.gpu_addr}, MetalPtr{d_hidden_.gpu_addr},
                            MetalPtr{d_z4_opt_logits_dev_.gpu_addr}, total_opts, cols, vocab)) {
          return false;
        }
      } else {
        if (!enqueue_kernel(k_quant_x_q8_1_, ((cols >> 5u) + 7u) / 8u, total_tok, 1u,
                            256u, 1u, 1u, err,
                            MetalPtr{d_hidden_.gpu_addr}, MetalPtr{d_q8_x_qs_.gpu_addr},
                            MetalPtr{d_q8_x_d_.gpu_addr}, total_tok, cols) ||
            !enqueue_kernel(k_lm_head_gather_q8_0_packed_, (total_opts + 3u) / 4u, 1u, 1u,
                            128u, 1u, 1u, err,
                            MetalPtr{lm_head_.data.gpu_addr}, MetalPtr{lm_head_.scales.gpu_addr},
                            MetalPtr{d_opt_ids_dev_.gpu_addr}, MetalPtr{d_opt_row_ids_dev_.gpu_addr},
                            MetalPtr{d_q8_x_qs_.gpu_addr}, MetalPtr{d_q8_x_d_.gpu_addr},
                            MetalPtr{d_z4_opt_logits_dev_.gpu_addr}, total_opts, cols, vocab)) {
          return false;
        }
      }
      if (!flush_burst(true, err)) return false;
      const auto* z4 = reinterpret_cast<const float*>(d_z4_opt_logits_dev_.host_ptr);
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
          d_hidden_.gpu_addr + static_cast<size_t>(ps.tok_off + ps.tok_len - 1u) * 3072u * sizeof(float);
      if (!flush_burst(true, err)) return false;
      std::memcpy(d_opt_ids_dev_.host_ptr, opts.data(), n_opts * sizeof(int32_t));
      if (!launch_option_logits(h_va, n_opts, d_z4_opt_logits_dev_.gpu_addr,
                                d_logits_dev_.gpu_addr, err) ||
          !flush_burst(true, err)) {
        return false;
      }
      auto& dst = out_telemetry[ps.item_idx].z4_options;
      dst.resize(n_opts);
      if (can_fast_gather_options()) {
        const auto* z4 = reinterpret_cast<const float*>(d_z4_opt_logits_dev_.host_ptr);
        for (uint32_t i = 0; i < n_opts; ++i) dst[i] = z4[i];
      } else {
        const auto* full = reinterpret_cast<const float*>(d_logits_dev_.host_ptr);
        for (uint32_t i = 0; i < n_opts; ++i) {
          const int32_t tok = opts[i];
          dst[i] = (tok >= 0 && tok < cfg_.vocab_size) ? full[tok] : -1e30f;
        }
      }
    }
    return true;
  }

  [[nodiscard]] bool launch_fitq2_prepped(
      const MetalDeviceMatrix& mat,
      uint64_t bias_va,
      uint64_t y_va,
      uint32_t M,
      uint32_t out_stride,
      uint32_t col_offset,
      uint32_t add_mode,
      std::string& err,
      bool barrier_before = true) {
    const uint32_t cid = mat.fitq2_code_id;
    const float centre = mat.fitq2_centre;
    if (mat.fitq2_unpacked_i8) {
      if (M == 1u) {
        Dory2I8MultiOutArgsDev args{};
        args.w_i8[0] = mat.data.gpu_addr;
        args.s_eff[0] = mat.scales.gpu_addr;
        args.bias[0] = bias_va;
        args.y[0] = y_va;
        args.rows[0] = mat.rows;
        args.out_stride[0] = out_stride;
        args.col_offset[0] = col_offset;
        args.tg_prefix[0] = 0u;
        args.tg_prefix[1] = (mat.rows + 7u) / 8u;
        args.x_q8 = d_fitq2_xq8_.gpu_addr;
        args.x_ds = d_fitq2_xds_.gpu_addr;
        args.n_mats = 1u;
        args.K_pad = mat.cols;
        args.batch = M;
        args.add_mode = add_mode;
        return enqueue_kernel_b(
            barrier_before, k_gemv_i8_quad_, args.tg_prefix[1], 1u, 1u,
            128u, 1u, 1u, err, args);
      }
      if (M <= 8u) {
        const bool use_amx = m8_amx_;
        const uint32_t tile_r = use_amx ? 32u : 8u;
        Dory2I8MultiOutArgsDev args{};
        args.w_i8[0] = mat.data.gpu_addr;
        args.s_eff[0] = mat.scales.gpu_addr;
        args.bias[0] = bias_va;
        args.y[0] = y_va;
        args.rows[0] = mat.rows;
        args.out_stride[0] = out_stride;
        args.col_offset[0] = col_offset;
        args.tg_prefix[0] = 0u;
        args.tg_prefix[1] = (mat.rows + tile_r - 1u) / tile_r;
        args.x_q8 = d_fitq2_xq8_.gpu_addr;
        args.x_ds = d_fitq2_xds_.gpu_addr;
        args.n_mats = 1u;
        args.K_pad = mat.cols;
        args.batch = M;
        args.add_mode = add_mode;
        const auto* i8_k = use_amx ? k_gemm_i8_m8_amx_quad_ : k_gemv_i8_mr8_quad_;
        return enqueue_kernel_b(
            barrier_before, i8_k, args.tg_prefix[1], (M + 7u) / 8u, 1u,
            128u, 1u, 1u, err, args);
      }
      if (M <= 64u) {
        return enqueue_kernel_b(
            barrier_before, k_gemm_i8_amx_m32_, (mat.rows + 63u) / 64u, (M + 31u) / 32u, 1u,
            128u, 1u, 1u, err,
            MetalPtr{mat.data.gpu_addr}, MetalPtr{mat.scales.gpu_addr},
            MetalPtr{d_fitq2_xq8_.gpu_addr}, MetalPtr{d_fitq2_xds_.gpu_addr},
            MetalPtr{bias_va}, MetalPtr{y_va},
            mat.rows, mat.cols, M, out_stride, col_offset, add_mode);
      }
      return enqueue_kernel_b(
          barrier_before, k_gemm_i8_amx_, (mat.rows + 63u) / 64u, (M + 63u) / 64u, 1u,
          256u, 1u, 1u, err,
          MetalPtr{mat.data.gpu_addr}, MetalPtr{mat.scales.gpu_addr},
          MetalPtr{d_fitq2_xq8_.gpu_addr}, MetalPtr{d_fitq2_xds_.gpu_addr},
          MetalPtr{bias_va}, MetalPtr{y_va},
          mat.rows, mat.cols, M, out_stride, col_offset, add_mode);
    }
    if (M >= 2u) {
      if (cid == 5u) {
        // Scratchpad unpack-once path on < 64 GiB Macs (M >= 128 -> amortizes unpack across M-tiles!)
        if (M >= 128u && d_t5p5_w_i8_.size >= static_cast<size_t>(mat.rows) * mat.cols) {
          const uint32_t n_tc = mat.cols >> 4u;
          if (!enqueue_kernel_b(
                  barrier_before, k_unpack_t5p5_i8_, (n_tc + 15u) / 16u, mat.rows >> 4u, 1u,
                  256u, 1u, 1u, err,
                  MetalPtr{mat.data.gpu_addr}, MetalPtr{d_t5p5_w_i8_.gpu_addr},
                  mat.rows, mat.cols)) {
            return false;
          }
          return enqueue_kernel(
              k_gemm_i8_amx_, (mat.rows + 63u) / 64u, (M + 63u) / 64u, 1u,
              256u, 1u, 1u, err,
              MetalPtr{d_t5p5_w_i8_.gpu_addr}, MetalPtr{mat.scales.gpu_addr},
              MetalPtr{d_fitq2_xq8_.gpu_addr}, MetalPtr{d_fitq2_xds_.gpu_addr},
              MetalPtr{bias_va}, MetalPtr{y_va},
              mat.rows, mat.cols, M, out_stride, col_offset, add_mode);
        }
        if (M <= 8u) {
          return enqueue_kernel_b(
              barrier_before, k_gemm_fitq2_t5p5_m8_amx_, ((mat.rows >> 4u) + 1u) / 2u, (M + 7u) / 8u, 1u,
              128u, 1u, 1u, err,
              MetalPtr{mat.data.gpu_addr}, MetalPtr{mat.scales.gpu_addr},
              MetalPtr{d_fitq2_xq8_.gpu_addr}, MetalPtr{d_fitq2_xds_.gpu_addr},
              MetalPtr{bias_va}, MetalPtr{y_va},
              mat.rows, mat.cols, M, out_stride, col_offset, add_mode);
        }
        if (M <= 64u) {
          return enqueue_kernel_b(
              barrier_before, k_gemm_fitq2_t5p5_m32_, (mat.rows + 63u) / 64u, (M + 31u) / 32u, 1u,
              128u, 1u, 1u, err,
              MetalPtr{mat.data.gpu_addr}, MetalPtr{mat.scales.gpu_addr},
              MetalPtr{d_fitq2_xq8_.gpu_addr}, MetalPtr{d_fitq2_xds_.gpu_addr},
              MetalPtr{bias_va}, MetalPtr{y_va},
              mat.rows, mat.cols, M, out_stride, col_offset, add_mode);
        }
        return enqueue_kernel_b(
            barrier_before, k_gemm_fitq2_t5p5_, (mat.rows + 63u) / 64u, (M + 63u) / 64u, 1u,
            256u, 1u, 1u, err,
            MetalPtr{mat.data.gpu_addr}, MetalPtr{mat.scales.gpu_addr},
            MetalPtr{d_fitq2_xq8_.gpu_addr}, MetalPtr{d_fitq2_xds_.gpu_addr},
            MetalPtr{bias_va}, MetalPtr{y_va},
            mat.rows, mat.cols, M, out_stride, col_offset, add_mode);
      }
      return enqueue_kernel_b(
          barrier_before, k_gemm_fitq2_gen_, (mat.rows + 63u) / 64u, (M + 63u) / 64u, 1u,
          256u, 1u, 1u, err,
          MetalPtr{mat.data.gpu_addr}, MetalPtr{mat.scales.gpu_addr},
          MetalPtr{d_fitq2_xq8_.gpu_addr}, MetalPtr{d_fitq2_xds_.gpu_addr},
          MetalPtr{bias_va}, MetalPtr{y_va},
          mat.rows, mat.cols, M, out_stride, col_offset, cid, centre, add_mode);
    }
    if (cid == 5u) {
      return enqueue_kernel_b(
          barrier_before, k_gemv_fitq2_t5p5_, ((mat.rows >> 4u) + 1u) / 2u, M, 1u,
          128u, 1u, 1u, err,
          MetalPtr{mat.data.gpu_addr}, MetalPtr{mat.scales.gpu_addr},
          MetalPtr{d_fitq2_xq8_.gpu_addr}, MetalPtr{d_fitq2_xds_.gpu_addr},
          MetalPtr{bias_va}, MetalPtr{y_va},
          mat.rows, mat.cols, M, out_stride, col_offset, add_mode);
    }
    return enqueue_kernel_b(
        barrier_before, k_gemv_fitq2_gen_, mat.rows >> 4u, M, 1u,
        128u, 1u, 1u, err,
        MetalPtr{mat.data.gpu_addr}, MetalPtr{mat.scales.gpu_addr},
        MetalPtr{d_fitq2_xq8_.gpu_addr}, MetalPtr{d_fitq2_xds_.gpu_addr},
        MetalPtr{bias_va}, MetalPtr{y_va},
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
      std::string& err,
      bool barrier_before = true) {
    if (M <= 8u) {
      return enqueue_kernel_b(
          barrier_before, k_gemv_bf16_, (rows + 7u) / 8u, M, 1u, 128u, 1u, 1u, err,
          MetalPtr{w_va}, MetalPtr{x_va}, MetalPtr{bias_va}, MetalPtr{y_va},
          rows, cols, M, out_stride, col_offset, add_mode);
    }
    return enqueue_kernel_b(
        barrier_before, k_gemm_bf16_, (rows + 63u) / 64u, (M + 63u) / 64u, 1u,
        256u, 1u, 1u, err,
        MetalPtr{w_va}, MetalPtr{x_va}, MetalPtr{bias_va}, MetalPtr{y_va},
        M, rows, cols, out_stride, col_offset, add_mode);
  }

  [[nodiscard]] bool launch_linear(
      const MetalDeviceMatrix& mat,
      uint64_t x_va,
      uint64_t bias_va,
      uint64_t y_va,
      uint32_t M,
      uint32_t out_stride,
      uint32_t col_offset,
      uint32_t add_mode,
      std::string& err,
      bool skip_prep_x = false,
      bool barrier_before = true) {
    if (mat.kind == MatrixKind::BF16) {
      if (!launch_bf16_linear(mat.data.gpu_addr, mat.rows, mat.cols, x_va, bias_va, y_va,
                              M, out_stride, col_offset, add_mode, err, barrier_before)) {
        return false;
      }
    } else if (mat.kind == MatrixKind::Q8_0) {
      if (!skip_prep_x) {
        if (!enqueue_kernel(k_quant_x_q8_1_, ((mat.cols >> 5u) + 7u) / 8u, M, 1u,
                            256u, 1u, 1u, err,
                            MetalPtr{x_va}, MetalPtr{d_q8_x_qs_.gpu_addr},
                            MetalPtr{d_q8_x_d_.gpu_addr}, M, mat.cols)) {
          return false;
        }
      }
      const bool mat_bar = skip_prep_x ? barrier_before : true;
      if (M <= 8u) {
        const bool use_amx = (M > 1u) && m8_amx_;
        const uint32_t tile_r = use_amx ? 32u : 8u;
        Dory2Q8MultiOutArgsDev args{};
        args.w_qs[0] = mat.data.gpu_addr;
        args.w_d[0] = mat.scales.gpu_addr;
        args.bias[0] = bias_va;
        args.y[0] = y_va;
        args.rows[0] = mat.rows;
        args.out_stride[0] = out_stride;
        args.col_offset[0] = col_offset;
        args.tg_prefix[0] = 0u;
        args.tg_prefix[1] = (mat.rows + tile_r - 1u) / tile_r;
        args.x_qs = d_q8_x_qs_.gpu_addr;
        args.x_d = d_q8_x_d_.gpu_addr;
        args.n_mats = 1u;
        args.cols = mat.cols;
        args.batch = M;
        args.add_mode = add_mode;
        const auto* q8_k = (M == 1u) ? k_gemv_q8_0_quad_
                                     : (use_amx ? k_gemm_q8_0_m8_amx_quad_ : k_gemv_q8_0_mr8_quad_);
        if (!enqueue_kernel_b(
                mat_bar, q8_k, args.tg_prefix[1], (M + 7u) / 8u, 1u,
                128u, 1u, 1u, err, args)) {
          return false;
        }
      } else {
        const auto* q8_pref_k = q8_exact_gemm_ ? k_gemm_q8_0_bk32_ : k_gemm_q8_0_amx_h8_;
        if (!enqueue_kernel_b(
                mat_bar, q8_pref_k, (mat.rows + 63u) / 64u, (M + 63u) / 64u, 1u,
                256u, 1u, 1u, err,
                MetalPtr{mat.data.gpu_addr}, MetalPtr{mat.scales.gpu_addr},
                MetalPtr{d_q8_x_qs_.gpu_addr}, MetalPtr{d_q8_x_d_.gpu_addr},
                MetalPtr{bias_va}, MetalPtr{y_va},
                M, mat.rows, mat.cols, out_stride, col_offset, add_mode)) {
          return false;
        }
      }
    } else {
      if (!skip_prep_x) {
        const uint64_t suh_va = mat.fitq2_has_suh ? mat.suh.gpu_addr : 0ull;
        if (!enqueue_kernel(k_fitq2_prep_x_, ((mat.cols >> 7u) + 7u) / 8u, M, 1u,
                            256u, 1u, 1u, err,
                            MetalPtr{x_va}, MetalPtr{suh_va},
                            MetalPtr{d_fitq2_xq8_.gpu_addr}, MetalPtr{d_fitq2_xds_.gpu_addr},
                            M, mat.cols, mat.cols)) {
          return false;
        }
      }
      const bool mat_bar = skip_prep_x ? barrier_before : true;
      if (!launch_fitq2_prepped(mat, bias_va, y_va, M, out_stride, col_offset, add_mode, err, mat_bar)) {
        return false;
      }
    }

    if (mat.helix_rank > 0u) {
      if (!launch_bf16_linear(mat.helix_v.gpu_addr, mat.helix_rank, mat.cols,
                              x_va, 0ull, d_helix_mid_.gpu_addr,
                              M, /*out_stride=*/0u, /*col_offset=*/0u, /*add_mode=*/0u, err, true)) {
        return false;
      }
      if (!launch_bf16_linear(mat.helix_u.gpu_addr, mat.rows, mat.helix_rank,
                              d_helix_mid_.gpu_addr, 0ull, y_va,
                              M, out_stride, col_offset, /*add_mode=*/1u, err, true)) {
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
    if (!enqueue_kernel(k_gram_diag_, (K + 255u) / 256u, 1u, 1u, 256u, 1u, 1u, err,
                        MetalPtr{x_va}, MetalPtr{d_gram_diag_dev_.gpu_addr}, M, K) ||
        !enqueue_kernel(k_gram_blk128_, K / 128u, 128u, 1u, 128u, 1u, 1u, err,
                        MetalPtr{x_va}, MetalPtr{d_gram_blk128_dev_.gpu_addr}, M, K) ||
        !flush_burst(true, err)) {
      return false;
    }
    const auto* tmp_d = reinterpret_cast<const float*>(d_gram_diag_dev_.host_ptr);
    const auto* tmp_b = reinterpret_cast<const float*>(d_gram_blk128_dev_.host_ptr);
    for (uint32_t i = 0; i < K; ++i) sp.diag[i] += weight * static_cast<double>(tmp_d[i]);
    for (size_t i = 0; i < sp.blk128.size(); ++i) sp.blk128[i] += weight * static_cast<double>(tmp_b[i]);
    sp.n_samples += M;
    sp.weighted_samples += weight * static_cast<double>(M);
    return true;
  }

  [[nodiscard]] bool launch_gqa_single_slot(
      uint64_t q_va, uint64_t kc_va, uint64_t vc_va, uint64_t ao_va,
      uint32_t T, uint32_t pos, uint32_t vattn, uint64_t pt_va, std::string& err) {
    if (is_blendq()) {
      if (T >= 16u) {
        return enqueue_kernel(k_gqa_prefill_fa2_blendq_, 8u, (T + 15u) / 16u, 1u, 192u, 1u, 1u, err,
                              MetalPtr{q_va}, MetalPtr{kc_va}, MetalPtr{vc_va}, MetalPtr{ao_va},
                              T, pos, vattn, MetalPtr{pt_va});
      }
      return enqueue_kernel(k_gqa_decode_fast_blendq_, 24u, T, 1u, 128u, 1u, 1u, err,
                            MetalPtr{q_va}, MetalPtr{kc_va}, MetalPtr{vc_va}, MetalPtr{ao_va},
                            T, pos, vattn, MetalPtr{pt_va});
    }
    if (T >= 16u) {
      return enqueue_kernel(k_gqa_prefill_fa2_, 8u, (T + 15u) / 16u, 1u, 192u, 1u, 1u, err,
                            MetalPtr{q_va}, MetalPtr{kc_va}, MetalPtr{vc_va}, MetalPtr{ao_va},
                            T, pos);
    }
    return enqueue_kernel(k_gqa_decode_fast_, 24u, T, 1u, 128u, 1u, 1u, err,
                          MetalPtr{q_va}, MetalPtr{kc_va}, MetalPtr{vc_va}, MetalPtr{ao_va},
                          T, pos);
  }

  // Shared Track 1 helper: fused Loop-Conditioner LoRA-256 (Q8_0 & BF16, M=1..8 and M>8).
  [[nodiscard]] bool launch_cond_lora(
      const LayerDeviceWeights& lw,
      uint64_t ag_va,
      uint32_t T,
      int32_t layer_idx,
      std::map<std::string, HessianSpace>* hessians,
      double hessian_weight,
      bool x_hat_q8_ready,
      std::string& err) {
    const uint32_t D = 3072u;
    const uint32_t rank = 256u;
    if (hessians == nullptr && T <= 8u &&
        lw.cond_down_proj.helix_rank == 0u && lw.cond_up_proj.helix_rank == 0u) {
      if (lw.cond_down_proj.kind == MatrixKind::Q8_0 && lw.cond_up_proj.kind == MatrixKind::Q8_0) {
        if (lora_1tg_) {
          return enqueue_kernel(
              k_cond_lora256_q8_mr8_, (T + 7u) / 8u, 1u, 1u, 256u, 1u, 1u, err,
              MetalPtr{lw.cond_down_proj.data.gpu_addr}, MetalPtr{lw.cond_down_proj.scales.gpu_addr},
              MetalPtr{lw.cond_up_proj.data.gpu_addr}, MetalPtr{lw.cond_up_proj.scales.gpu_addr},
              MetalPtr{ag_va}, MetalPtr{d_x_hat_.gpu_addr}, MetalPtr{d_x_hat_.gpu_addr},
              D, rank, T);
        }
        if (!x_hat_q8_ready) {
          if (!enqueue_kernel(k_quant_x_q8_1_, ((D >> 5u) + 7u) / 8u, T, 1u,
                              256u, 1u, 1u, err,
                              MetalPtr{d_x_hat_.gpu_addr}, MetalPtr{d_q8_x_qs_.gpu_addr},
                              MetalPtr{d_q8_x_d_.gpu_addr}, T, D)) {
            return false;
          }
        }
        const auto* kd = (T == 1u) ? k_cond_lora_down_scale_q8_m1_ : k_cond_lora_down_scale_q8_mr8_;
        const auto* ku = (T == 1u) ? k_cond_lora_up_add_q8_m1_ : k_cond_lora_up_add_q8_mr8_;
        return enqueue_kernel(
                   kd, (rank + 3u) / 4u, (T + 7u) / 8u, 1u,
                   128u, 1u, 1u, err,
                   MetalPtr{lw.cond_down_proj.data.gpu_addr},
                   MetalPtr{lw.cond_down_proj.scales.gpu_addr},
                   MetalPtr{ag_va}, MetalPtr{d_q8_x_qs_.gpu_addr},
                   MetalPtr{d_q8_x_d_.gpu_addr}, MetalPtr{d_adapter_.gpu_addr},
                   D, rank, T) &&
               enqueue_kernel(
                   ku, (D + 15u) / 16u, (T + 7u) / 8u, 1u,
                   128u, 1u, 1u, err,
                   MetalPtr{lw.cond_up_proj.data.gpu_addr},
                   MetalPtr{lw.cond_up_proj.scales.gpu_addr},
                   MetalPtr{d_adapter_.gpu_addr}, MetalPtr{d_x_hat_.gpu_addr},
                   D, rank, T);
      }
      if (lw.cond_down_proj.kind == MatrixKind::BF16 && lw.cond_up_proj.kind == MatrixKind::BF16) {
        return enqueue_kernel(
            k_cond_lora256_mr8_, (T + 7u) / 8u, 1u, 1u, 256u, 1u, 1u, err,
            MetalPtr{lw.cond_down_proj.data.gpu_addr}, MetalPtr{lw.cond_up_proj.data.gpu_addr},
            MetalPtr{ag_va}, MetalPtr{d_x_hat_.gpu_addr}, MetalPtr{d_x_hat_.gpu_addr},
            D, rank, T);
      }
    }
    if (!launch_linear(lw.cond_down_proj, d_x_hat_.gpu_addr, 0ull, d_adapter_.gpu_addr,
                       T, 0u, 0u, 0u, err)) {
      return false;
    }
    if (hessians == nullptr && T > 8u &&
        lw.cond_up_proj.kind == MatrixKind::Q8_0 && lw.cond_up_proj.helix_rank == 0u) {
      return enqueue_kernel(k_adapter_scale_quant_q8_1_, ((rank >> 5u) + 7u) / 8u, T, 1u,
                            256u, 1u, 1u, err,
                            MetalPtr{d_adapter_.gpu_addr}, MetalPtr{ag_va},
                            MetalPtr{d_q8_x_qs_.gpu_addr}, MetalPtr{d_q8_x_d_.gpu_addr},
                            T, rank) &&
             launch_linear(lw.cond_up_proj, d_adapter_.gpu_addr, 0ull, d_x_hat_.gpu_addr,
                           T, 0u, 0u, /*add_mode=*/1u, err, /*skip_prep_x=*/true);
    }
    if (hessians == nullptr && T == 1u &&
        lw.cond_up_proj.kind == MatrixKind::BF16 && lw.cond_up_proj.helix_rank == 0u) {
      return enqueue_kernel(k_adapter_scale_up_bf16_, (D + 7u) / 8u, 1u, 1u, 128u, 1u, 1u, err,
                            MetalPtr{lw.cond_up_proj.data.gpu_addr}, MetalPtr{d_adapter_.gpu_addr},
                            MetalPtr{ag_va}, MetalPtr{d_x_hat_.gpu_addr}, D, rank, 1u);
    }
    if (!enqueue_kernel(k_adapter_scale_, (T * rank + 255u) / 256u, 1u, 1u, 256u, 1u, 1u, err,
                        MetalPtr{d_adapter_.gpu_addr}, MetalPtr{ag_va}, T, rank)) {
      return false;
    }
    if (hessians) {
      const std::string key = "model.layers." + std::to_string(layer_idx) + ".cond_mid";
      if (!record_hessian(*hessians, key, d_adapter_.gpu_addr, T, rank, err, hessian_weight)) {
        return false;
      }
    }
    return launch_linear(lw.cond_up_proj, d_adapter_.gpu_addr, 0ull, d_x_hat_.gpu_addr,
                         T, 0u, 0u, /*add_mode=*/1u, err);
  }

  // Shared Track 1 helper: batch shared-input projections (M<=8: multi-out I8/Q8/BF16-pair).
  [[nodiscard]] bool launch_shared_projections(
      std::span<const SharedProjSpec> specs,
      uint64_t mixer_in_va,
      uint32_t T,
      std::string& err) {
    std::array<bool, 8> done{};
    const size_t n = specs.size();
    const MetalDeviceMatrix* prepped_ftq2 = nullptr;
    bool prepped_q8 = false;
    bool launched_any = false;

    if (T <= 8u && n <= 8u) {
      // 1A. Wave-2: Batch up to 4 native 6.00-bpw T5P5 matrices sharing the same SUH into ONE launch!
      for (size_t i = 0; i < n; ++i) {
        if (done[i]) continue;
        const auto& m0 = *specs[i].mat;
        if (m0.kind != MatrixKind::FTQ2 || m0.fitq2_unpacked_i8 || m0.fitq2_code_id != 5u ||
            m0.helix_rank > 0u) {
          continue;
        }
        std::array<size_t, 4> grp{};
        uint32_t gcnt = 0u;
        for (size_t j = i; j < n && gcnt < 4u; ++j) {
          if (done[j]) continue;
          const auto& mj = *specs[j].mat;
          if (mj.kind == MatrixKind::FTQ2 && !mj.fitq2_unpacked_i8 && mj.fitq2_code_id == 5u &&
              mj.helix_rank == 0u && same_fitq2_suh(m0, mj)) {
            grp[gcnt++] = j;
          }
        }
        if (gcnt >= 2u) {
          const bool reuse = (prepped_ftq2 != nullptr && same_fitq2_suh(*prepped_ftq2, m0));
          if (!reuse) {
            const uint64_t suh_va = m0.fitq2_has_suh ? m0.suh.gpu_addr : 0ull;
            if (!enqueue_kernel(k_fitq2_prep_x_, ((m0.cols >> 7u) + 7u) / 8u, T, 1u,
                                256u, 1u, 1u, err,
                                MetalPtr{mixer_in_va}, MetalPtr{suh_va},
                                MetalPtr{d_fitq2_xq8_.gpu_addr}, MetalPtr{d_fitq2_xds_.gpu_addr},
                                T, m0.cols, m0.cols)) {
              return false;
            }
            prepped_ftq2 = &m0;
          }
          const bool use_amx = (T > 1u) && m8_amx_;
          Dory2Fitq2T5p5MultiOutArgsDev args{};
          constexpr uint32_t tile_r = 32u;
          uint32_t pref = 0u;
          args.tg_prefix[0] = 0u;
          for (uint32_t k = 0u; k < gcnt; ++k) {
            const auto& sp = specs[grp[k]];
            args.tiles[k] = sp.mat->data.gpu_addr;
            args.s_eff[k] = sp.mat->scales.gpu_addr;
            args.bias[k] = 0ull;
            args.y[k] = sp.y_va;
            args.rows[k] = sp.mat->rows;
            args.out_stride[k] = sp.out_stride;
            args.col_offset[k] = sp.col_offset;
            pref += (sp.mat->rows + tile_r - 1u) / tile_r;
            args.tg_prefix[k + 1u] = pref;
            done[grp[k]] = true;
          }
          args.x_q8 = d_fitq2_xq8_.gpu_addr;
          args.x_ds = d_fitq2_xds_.gpu_addr;
          args.n_mats = gcnt;
          args.K_pad = m0.cols;
          args.batch = T;
          args.add_mode = 0u;
          const auto* t5_k = (T == 1u) ? k_gemv_fitq2_t5p5_quad_
                                       : (use_amx ? k_gemm_fitq2_t5p5_m8_amx_quad_
                                                  : k_gemv_fitq2_t5p5_multi_quad_);
          const uint32_t gy = (T == 1u) ? 1u : (use_amx ? ((T + 7u) / 8u) : ((T + 3u) / 4u));
          if (!enqueue_kernel_b(!reuse || !launched_any, t5_k, pref, gy, 1u,
                                128u, 1u, 1u, err, args)) {
            return false;
          }
          launched_any = true;
        }
      }

      // 1B. Batch up to 4 unpacked-I8 matrices sharing the same SUH into ONE launch!
      for (size_t i = 0; i < n; ++i) {
        if (done[i]) continue;
        const auto& m0 = *specs[i].mat;
        if (m0.kind != MatrixKind::FTQ2 || !m0.fitq2_unpacked_i8 || m0.helix_rank > 0u) continue;
        std::array<size_t, 4> grp{};
        uint32_t gcnt = 0u;
        for (size_t j = i; j < n && gcnt < 4u; ++j) {
          if (done[j]) continue;
          const auto& mj = *specs[j].mat;
          if (mj.kind == MatrixKind::FTQ2 && mj.fitq2_unpacked_i8 && mj.helix_rank == 0u &&
              same_fitq2_suh(m0, mj)) {
            grp[gcnt++] = j;
          }
        }
        if (gcnt >= 2u) {
          const bool reuse = (prepped_ftq2 != nullptr && same_fitq2_suh(*prepped_ftq2, m0));
          if (!reuse) {
            const uint64_t suh_va = m0.fitq2_has_suh ? m0.suh.gpu_addr : 0ull;
            if (!enqueue_kernel(k_fitq2_prep_x_, ((m0.cols >> 7u) + 7u) / 8u, T, 1u,
                                256u, 1u, 1u, err,
                                MetalPtr{mixer_in_va}, MetalPtr{suh_va},
                                MetalPtr{d_fitq2_xq8_.gpu_addr}, MetalPtr{d_fitq2_xds_.gpu_addr},
                                T, m0.cols, m0.cols)) {
              return false;
            }
            prepped_ftq2 = &m0;
          }
          const bool use_amx = (T > 1u) && m8_amx_;
          Dory2I8MultiOutArgsDev args{};
          const uint32_t tile_r = use_amx ? 32u : 8u;
          uint32_t pref = 0u;
          args.tg_prefix[0] = 0u;
          for (uint32_t k = 0u; k < gcnt; ++k) {
            const auto& sp = specs[grp[k]];
            args.w_i8[k] = sp.mat->data.gpu_addr;
            args.s_eff[k] = sp.mat->scales.gpu_addr;
            args.bias[k] = 0ull;
            args.y[k] = sp.y_va;
            args.rows[k] = sp.mat->rows;
            args.out_stride[k] = sp.out_stride;
            args.col_offset[k] = sp.col_offset;
            pref += (sp.mat->rows + tile_r - 1u) / tile_r;
            args.tg_prefix[k + 1u] = pref;
            done[grp[k]] = true;
          }
          args.x_q8 = d_fitq2_xq8_.gpu_addr;
          args.x_ds = d_fitq2_xds_.gpu_addr;
          args.n_mats = gcnt;
          args.K_pad = m0.cols;
          args.batch = T;
          args.add_mode = 0u;
          const auto* i8_k = (T == 1u) ? k_gemv_i8_quad_
                                       : (use_amx ? k_gemm_i8_m8_amx_quad_ : k_gemv_i8_mr8_quad_);
          if (!enqueue_kernel_b(!reuse || !launched_any, i8_k, pref, (T + 7u) / 8u, 1u,
                                128u, 1u, 1u, err, args)) {
            return false;
          }
          launched_any = true;
        }
      }

      // 2. Batch up to 4 Q8_0 matrices sharing input into ONE launch (e.g. FullAttn q+k+v)!
      {
        std::array<size_t, 4> grp{};
        uint32_t gcnt = 0u;
        uint32_t q8_cols = 0u;
        for (size_t j = 0; j < n && gcnt < 4u; ++j) {
          if (done[j]) continue;
          const auto& mj = *specs[j].mat;
          if (mj.kind == MatrixKind::Q8_0 && mj.helix_rank == 0u &&
              (gcnt == 0u || mj.cols == q8_cols)) {
            q8_cols = mj.cols;
            grp[gcnt++] = j;
          }
        }
        if (gcnt >= 2u) {
          const bool reuse = prepped_q8;
          if (!reuse) {
            if (!enqueue_kernel(k_quant_x_q8_1_, ((q8_cols >> 5u) + 7u) / 8u, T, 1u,
                                256u, 1u, 1u, err,
                                MetalPtr{mixer_in_va}, MetalPtr{d_q8_x_qs_.gpu_addr},
                                MetalPtr{d_q8_x_d_.gpu_addr}, T, q8_cols)) {
              return false;
            }
            prepped_q8 = true;
          }
          const bool use_amx = (T > 1u) && m8_amx_;
          Dory2Q8MultiOutArgsDev args{};
          const uint32_t tile_r = use_amx ? 32u : 8u;
          uint32_t pref = 0u;
          args.tg_prefix[0] = 0u;
          for (uint32_t k = 0u; k < gcnt; ++k) {
            const auto& sp = specs[grp[k]];
            args.w_qs[k] = sp.mat->data.gpu_addr;
            args.w_d[k] = sp.mat->scales.gpu_addr;
            args.bias[k] = 0ull;
            args.y[k] = sp.y_va;
            args.rows[k] = sp.mat->rows;
            args.out_stride[k] = sp.out_stride;
            args.col_offset[k] = sp.col_offset;
            pref += (sp.mat->rows + tile_r - 1u) / tile_r;
            args.tg_prefix[k + 1u] = pref;
            done[grp[k]] = true;
          }
          args.x_qs = d_q8_x_qs_.gpu_addr;
          args.x_d = d_q8_x_d_.gpu_addr;
          args.n_mats = gcnt;
          args.cols = q8_cols;
          args.batch = T;
          args.add_mode = 0u;
          const auto* q8_k = (T == 1u) ? k_gemv_q8_0_quad_
                                       : (use_amx ? k_gemm_q8_0_m8_amx_quad_ : k_gemv_q8_0_mr8_quad_);
          if (!enqueue_kernel_b(!reuse || !launched_any, q8_k, pref, (T + 7u) / 8u, 1u,
                                128u, 1u, 1u, err, args)) {
            return false;
          }
          launched_any = true;
        }
      }

    }

    // 3. Wave-2: Batch BF16 pair (e.g. GDP a_proj[96] + b_proj[288] = 384 rows -> 96 * ceil(T/8) TGs)!
    // Enabled for T <= 8 AND for T <= 256 when tot_rows <= 512 (eliminates the 26.17 ms / 18.2%
    // prefill occupancy stall where k_dory2_gemm_bf16 only launched 2 + 5 = 7 TGs across M3 Ultra!).
    if (n <= 8u && T <= 256u) {
      int32_t b0 = -1, b1 = -1;
      for (size_t j = 0; j < n; ++j) {
        if (done[j]) continue;
        const auto& mj = *specs[j].mat;
        if (mj.kind == MatrixKind::BF16 && mj.helix_rank == 0u &&
            specs[j].out_stride == 0u && specs[j].col_offset == 0u &&
            (mj.cols & 7u) == 0u) {
          if (b0 < 0) b0 = static_cast<int32_t>(j);
          else if (b1 < 0 && mj.cols == specs[static_cast<size_t>(b0)].mat->cols) {
            b1 = static_cast<int32_t>(j);
            break;
          }
        }
      }
      if (b0 >= 0 && b1 >= 0) {
        const auto& s0 = specs[static_cast<size_t>(b0)];
        const auto& s1 = specs[static_cast<size_t>(b1)];
        const uint32_t tot_rows = s0.mat->rows + s1.mat->rows;
        if (T <= 8u || tot_rows <= 512u) {
          if (!enqueue_kernel_b(
                  !launched_any, k_gemv_bf16_mr8_pair_,
                  (tot_rows + 3u) / 4u, (T + 7u) / 8u, 1u, 128u, 1u, 1u, err,
                  MetalPtr{s0.mat->data.gpu_addr}, MetalPtr{s1.mat->data.gpu_addr},
                  MetalPtr{s0.y_va}, MetalPtr{s1.y_va}, MetalPtr{mixer_in_va},
                  s0.mat->rows, s1.mat->rows, s0.mat->cols, T)) {
            return false;
          }
          done[static_cast<size_t>(b0)] = true;
          done[static_cast<size_t>(b1)] = true;
          launched_any = true;
        }
      }
    }

    // 4. Dispatch any remaining projections using standard shared-prep path.
    for (size_t i = 0; i < n; ++i) {
      if (done[i]) continue;
      const auto& sp = specs[i];
      const auto& mat = *sp.mat;
      bool reuse = false;
      if (mat.kind == MatrixKind::FTQ2) {
        reuse = (prepped_ftq2 != nullptr && same_fitq2_suh(*prepped_ftq2, mat));
      } else if (mat.kind == MatrixKind::Q8_0) {
        reuse = prepped_q8;
      }
      const bool uses_scratch_i8 =
          (mat.kind == MatrixKind::FTQ2 && !mat.fitq2_unpacked_i8 && mat.fitq2_code_id == 5u &&
           T >= 128u && d_t5p5_w_i8_.size >= static_cast<size_t>(mat.rows) * mat.cols);
      const bool bar = !launched_any || (mat.helix_rank > 0u) || uses_scratch_i8;
      if (!launch_linear(mat, mixer_in_va, 0ull, sp.y_va, T, sp.out_stride, sp.col_offset, 0u, err,
                         reuse, bar)) {
        return false;
      }
      if (mat.kind == MatrixKind::FTQ2 && !reuse) prepped_ftq2 = &mat;
      if (mat.kind == MatrixKind::Q8_0) prepped_q8 = true;
      launched_any = true;
    }
    return true;
  }

  // Shared Track 1 helper: MLP block with fused ReLU^2 + FTQ2 prep / Q8_1 quant.
  [[nodiscard]] bool launch_mlp_block(
      const LayerDeviceWeights& lw,
      uint64_t mixer_in_va,
      uint32_t T,
      int32_t layer_idx,
      std::map<std::string, HessianSpace>* hessians,
      double hessian_weight,
      std::string& err) {
    if (!launch_linear(lw.up_proj, mixer_in_va, 0ull, d_mlp_buf_.gpu_addr, T, 0u, 0u, 0u, err)) {
      return false;
    }
    if (hessians == nullptr && lw.down_proj.helix_rank == 0u) {
      if (lw.down_proj.kind == MatrixKind::FTQ2) {
        const uint64_t suh_va = lw.down_proj.fitq2_has_suh ? lw.down_proj.suh.gpu_addr : 0ull;
        return enqueue_kernel(k_relu2_fitq2_prep_x_, ((lw.down_proj.cols >> 7u) + 7u) / 8u, T, 1u,
                              256u, 1u, 1u, err,
                              MetalPtr{d_mlp_buf_.gpu_addr}, MetalPtr{suh_va},
                              MetalPtr{d_fitq2_xq8_.gpu_addr}, MetalPtr{d_fitq2_xds_.gpu_addr},
                              T, lw.down_proj.cols, lw.down_proj.cols) &&
               launch_linear(lw.down_proj, d_mlp_buf_.gpu_addr, 0ull, d_mixer_out_.gpu_addr,
                             T, 0u, 0u, 0u, err, /*skip_prep_x=*/true);
      }
      if (lw.down_proj.kind == MatrixKind::Q8_0) {
        return enqueue_kernel(k_relu2_quant_x_q8_1_, ((lw.down_proj.cols >> 5u) + 7u) / 8u, T, 1u,
                              256u, 1u, 1u, err,
                              MetalPtr{d_mlp_buf_.gpu_addr}, MetalPtr{d_q8_x_qs_.gpu_addr},
                              MetalPtr{d_q8_x_d_.gpu_addr}, T, lw.down_proj.cols) &&
               launch_linear(lw.down_proj, d_mlp_buf_.gpu_addr, 0ull, d_mixer_out_.gpu_addr,
                             T, 0u, 0u, 0u, err, /*skip_prep_x=*/true);
      }
    }
    const uint32_t n_mlp = T * 12288u;
    if (!enqueue_kernel(k_relu2_, (n_mlp + 255u) / 256u, 1u, 1u, 256u, 1u, 1u, err,
                        MetalPtr{d_mlp_buf_.gpu_addr}, n_mlp)) {
      return false;
    }
    if (hessians) {
      const std::string key = "model.layers." + std::to_string(layer_idx) + ".mlp_act";
      if (!record_hessian(*hessians, key, d_mlp_buf_.gpu_addr, T, 12288u, err, hessian_weight)) {
        return false;
      }
    }
    return launch_linear(lw.down_proj, d_mlp_buf_.gpu_addr, 0ull, d_mixer_out_.gpu_addr,
                         T, 0u, 0u, 0u, err);
  }

  // Lazy Pillar 2 Compact-WY32 scratch allocation & task table preparation (called ONCE per chunk).
  [[nodiscard]] bool prepare_wy32_tasks(
      std::span<const PackedSliceMetaDev> metas,
      std::string& err) {
    wy32_total_chunks_ = 0u;
    if (!wy32_enabled_ || metas.empty()) return true;

    uint32_t total_chunks = 0u;
    uint32_t max_len = 0u;
    for (const auto& m : metas) {
      max_len = std::max(max_len, m.tok_len);
      if (m.tok_len > 0u) total_chunks += (m.tok_len + 31u) / 32u;
    }
    if (max_len < wy32_min_len_ || total_chunks == 0u) return true;

    const uint32_t n_slices = static_cast<uint32_t>(metas.size());
    if (total_chunks > wy32_cap_chunks_ || n_slices > wy32_cap_slices_) {
      if (!flush_burst(true, err)) return false;
      const uint32_t new_c = std::max(total_chunks, wy32_cap_chunks_);
      const uint32_t new_s = std::max(n_slices, std::max<uint32_t>(wy32_cap_slices_, 64u));
      const size_t tasks_b = static_cast<size_t>(new_c) * sizeof(Wy32ChunkTaskDev);
      const size_t sbase_b = static_cast<size_t>(new_s) * sizeof(uint32_t);
      const size_t kk_b = static_cast<size_t>(new_c) * 8u * 9216u * sizeof(float);
      const size_t qk_b = static_cast<size_t>(new_c) * 8u * 3072u * sizeof(float);
      const size_t u_b = static_cast<size_t>(new_c) * 96u * 3072u * sizeof(float);
      const size_t w_b = static_cast<size_t>(new_c) * 96u * 6144u * sizeof(float);

      auto release_wy = [&]() noexcept {
        auto drop = [&](catalyst_metal::MetalUmaAlloc& b) noexcept {
          if (b.valid()) {
            const size_t sz = b.size;
            vram_allocated_bytes_ = (vram_allocated_bytes_ >= sz) ? (vram_allocated_bytes_ - sz) : 0u;
            scratch_vram_bytes_ = (scratch_vram_bytes_ >= sz) ? (scratch_vram_bytes_ - sz) : 0u;
            free_uma_buf(b);
          }
        };
        drop(d_wy32_tasks_);
        drop(d_wy32_slice_base_);
        drop(d_wy32_kk_);
        drop(d_wy32_qk_);
        drop(d_wy32_u_);
        drop(d_wy32_w_);
        wy32_cap_chunks_ = 0u;
        wy32_cap_slices_ = 0u;
      };
      release_wy();

      std::string aerr;
      if (!alloc_uma_buf(tasks_b, d_wy32_tasks_, aerr, &scratch_vram_bytes_) ||
          !alloc_uma_buf(sbase_b, d_wy32_slice_base_, aerr, &scratch_vram_bytes_) ||
          !alloc_uma_buf(kk_b, d_wy32_kk_, aerr, &scratch_vram_bytes_) ||
          !alloc_uma_buf(qk_b, d_wy32_qk_, aerr, &scratch_vram_bytes_) ||
          !alloc_uma_buf(u_b, d_wy32_u_, aerr, &scratch_vram_bytes_) ||
          !alloc_uma_buf(w_b, d_wy32_w_, aerr, &scratch_vram_bytes_)) {
        release_wy();
        // Gracefully fall back to serial GDP scan if UMA budget is tight.
        return true;
      }
      wy32_cap_chunks_ = new_c;
      wy32_cap_slices_ = new_s;
    }

    auto* tasks_dst = reinterpret_cast<Wy32ChunkTaskDev*>(d_wy32_tasks_.host_ptr);
    auto* sbase_dst = reinterpret_cast<uint32_t*>(d_wy32_slice_base_.host_ptr);
    uint32_t c_idx = 0u;
    for (uint32_t si = 0u; si < n_slices; ++si) {
      sbase_dst[si] = c_idx;
      const auto& m = metas[si];
      for (uint32_t off = 0u; off < m.tok_len; off += 32u) {
        tasks_dst[c_idx].slice_idx = si;
        tasks_dst[c_idx].tok_off = m.tok_off + off;
        tasks_dst[c_idx].chunk_len = std::min<uint32_t>(32u, m.tok_len - off);
        tasks_dst[c_idx].pad0 = 0u;
        ++c_idx;
      }
    }
    wy32_total_chunks_ = c_idx;
    return true;
  }

  [[nodiscard]] bool launch_wy32_gdp_scan(
      uint32_t vgdp,
      uint32_t n_slices,
      uint32_t v_stride,
      std::string& err) {
    return enqueue_kernel(k_gdp_wy32_gram_kh8_, 8u, wy32_total_chunks_, 1u, 128u, 1u, 1u, err,
                          MetalPtr{d_q_norm_.gpu_addr}, MetalPtr{d_k_norm_.gpu_addr},
                          MetalPtr{d_wy32_tasks_.gpu_addr},
                          MetalPtr{d_wy32_kk_.gpu_addr}, MetalPtr{d_wy32_qk_.gpu_addr},
                          wy32_total_chunks_) &&
           enqueue_kernel(k_gdp_wy32_solve_, 96u, wy32_total_chunks_, 3u, 128u, 1u, 1u, err,
                          MetalPtr{d_k_norm_.gpu_addr}, MetalPtr{d_conv_out_.gpu_addr},
                          MetalPtr{d_decay_.gpu_addr}, MetalPtr{d_beta_.gpu_addr},
                          MetalPtr{d_wy32_kk_.gpu_addr}, MetalPtr{d_wy32_tasks_.gpu_addr},
                          MetalPtr{d_wy32_u_.gpu_addr}, MetalPtr{d_wy32_w_.gpu_addr},
                          wy32_total_chunks_, v_stride) &&
           enqueue_kernel(k_gdp_wy32_prop_packed_, 96u, n_slices, 1u, 128u, 1u, 1u, err,
                          MetalPtr{d_q_norm_.gpu_addr}, MetalPtr{d_k_norm_.gpu_addr},
                          MetalPtr{d_decay_.gpu_addr}, MetalPtr{d_wy32_qk_.gpu_addr},
                          MetalPtr{d_wy32_u_.gpu_addr}, MetalPtr{d_wy32_w_.gpu_addr},
                          MetalPtr{d_slot_gdp_s_ptrs_dev_.gpu_addr},
                          MetalPtr{d_packed_slices_dev_.gpu_addr},
                          MetalPtr{d_wy32_slice_base_.gpu_addr},
                          MetalPtr{d_readout_.gpu_addr},
                          wy32_total_chunks_, n_slices, vgdp);
  }

  [[nodiscard]] bool run_layer_gpu(
      SlotState& sl,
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
      bool use_batched_m1_state = false,
      bool allow_wy32 = true) {
    const auto& lw = layers_[static_cast<size_t>(layer_idx)];
    const uint32_t D = 3072u;
    const float eps = static_cast<float>(cfg_.rms_norm_eps);

    uint64_t mixer_in_va = d_normed_.gpu_addr;
    uint64_t gate_va = 0ull;
    if (lw.conditioned) {
      const size_t off_d = static_cast<size_t>(cond_slot_idx) * D * sizeof(float);
      const size_t off_r = static_cast<size_t>(cond_slot_idx) * 256u * sizeof(float);
      const uint64_t gamma_va = lw.cond_gamma.gpu_addr + off_d;
      const uint64_t beta_va = lw.cond_beta.gpu_addr + off_d;
      gate_va = lw.cond_gate.gpu_addr + off_d;
      const uint64_t ag_va = lw.cond_adapter_gate.gpu_addr + off_r;

      const bool want_q8_fuse =
          (hessians == nullptr && T <= 8u && !lora_1tg_ &&
           lw.cond_down_proj.kind == MatrixKind::Q8_0 && lw.cond_up_proj.kind == MatrixKind::Q8_0 &&
           lw.cond_down_proj.helix_rank == 0u && lw.cond_up_proj.helix_rank == 0u);
      bool x_hat_q8_ready = (skip_pre_norm && want_q8_fuse);
      if (!skip_pre_norm) {
        if (want_q8_fuse) {
          if (!enqueue_kernel(k_rmsnorm_affine_mod_q8_, T, 1u, 1u, 256u, 1u, 1u, err,
                              MetalPtr{x_io_va}, MetalPtr{lw.norm_w.gpu_addr},
                              MetalPtr{gamma_va}, MetalPtr{beta_va},
                              MetalPtr{d_x_hat_.gpu_addr}, MetalPtr{d_q8_x_qs_.gpu_addr},
                              MetalPtr{d_q8_x_d_.gpu_addr}, T, D, eps)) {
            return false;
          }
          x_hat_q8_ready = true;
        } else {
          if (!enqueue_kernel(k_rmsnorm_affine_mod_, T, 1u, 1u, 256u, 1u, 1u, err,
                              MetalPtr{x_io_va}, MetalPtr{lw.norm_w.gpu_addr},
                              MetalPtr{gamma_va}, MetalPtr{beta_va},
                              MetalPtr{d_x_hat_.gpu_addr}, T, D, eps)) {
            return false;
          }
        }
      }
      if (hessians) {
        const std::string key = "model.layers." + std::to_string(layer_idx) + ".cond_in";
        if (!record_hessian(*hessians, key, d_x_hat_.gpu_addr, T, D, err, hessian_weight)) return false;
      }
      if (!launch_cond_lora(lw, ag_va, T, layer_idx, hessians, hessian_weight, x_hat_q8_ready, err)) {
        return false;
      }
      mixer_in_va = d_x_hat_.gpu_addr;
    } else if (!skip_pre_norm) {
      if (!enqueue_kernel(k_rmsnorm_, T, 1u, 1u, 256u, 1u, 1u, err,
                          MetalPtr{x_io_va}, MetalPtr{lw.norm_w.gpu_addr},
                          MetalPtr{d_normed_.gpu_addr}, T, D, eps)) {
        return false;
      }
    }

    if (hessians) {
      const std::string key = "model.layers." + std::to_string(layer_idx) + ".in_x";
      if (!record_hessian(*hessians, key, mixer_in_va, T, D, err, hessian_weight)) return false;
    }

    if (lw.kind == LayerKind::Gdp) {
      const std::array<SharedProjSpec, 6> gdp_projs = {{
          {&lw.v_proj, d_conv_raw_.gpu_addr, 11264u, 0u},
          {&lw.k_proj, d_conv_raw_.gpu_addr, 11264u, 9216u},
          {&lw.q_proj, d_conv_raw_.gpu_addr, 11264u, 10752u},
          {&lw.z_proj, d_z_buf_.gpu_addr, 0u, 0u},
          {&lw.a_proj, d_a_raw_.gpu_addr, 0u, 0u},
          {&lw.b_proj, d_b_raw_.gpu_addr, 0u, 0u},
      }};
      if (!launch_shared_projections(gdp_projs, mixer_in_va, T, err)) {
        return false;
      }

      const int32_t vgdp = virtual_gdp_slot(layer_idx, depth);
      const uint64_t s_va = sl.gdp_s.gpu_addr + static_cast<size_t>(vgdp) * kGdpSFloats * sizeof(float);
      const uint64_t c_va = sl.gdp_conv.gpu_addr + static_cast<size_t>(vgdp) * kGdpConvFloats * sizeof(float);
      const uint32_t ch = 11264u, koff = 9216u, qoff = 10752u;
      bool skip_o_prep = false;

      if (T == 1u && use_batched_m1_state) {
        if (!enqueue_kernel(k_gdp_step_m1_fused_, 8u, 1u, 1u, 256u, 1u, 1u, err,
                            MetalPtr{d_conv_raw_.gpu_addr}, MetalPtr{lw.conv_w.gpu_addr},
                            MetalPtr{d_a_raw_.gpu_addr}, MetalPtr{d_b_raw_.gpu_addr},
                            MetalPtr{lw.a_log.gpu_addr}, MetalPtr{lw.dt_bias.gpu_addr},
                            MetalPtr{d_z_buf_.gpu_addr}, MetalPtr{lw.gdp_norm_w.gpu_addr},
                            MetalPtr{d_slot_gdp_s_ptrs_dev_.gpu_addr},
                            MetalPtr{d_slot_gdp_conv_ptrs_dev_.gpu_addr},
                            MetalPtr{d_batch_slots_dev_.gpu_addr},
                            MetalPtr{d_attn_out_.gpu_addr}, static_cast<uint32_t>(vgdp), 1u, eps)) {
          return false;
        }
      } else if (T <= 8u && hessians == nullptr) {
        // Race-free 96-TG fused GDP path for T=1..8 (saturates 60 M3 Ultra cores, 0 d_conv_out_ V-traffic!).
        const uint64_t q_sm_va = d_gdp_qk_small_.gpu_addr;
        const uint64_t k_sm_va = d_gdp_qk_small_.gpu_addr + 16384u;
        if (!enqueue_kernel(k_gdp_qk_conv_norm_, 32u, 1u, 1u, 64u, 1u, 1u, err,
                            MetalPtr{d_conv_raw_.gpu_addr}, MetalPtr{lw.conv_w.gpu_addr},
                            MetalPtr{c_va}, MetalPtr{q_sm_va}, MetalPtr{k_sm_va},
                            T, ch, koff, qoff) ||
            !enqueue_kernel(k_gdp_vconv_scan_fused_, 96u, 1u, 1u, 128u, 1u, 1u, err,
                            MetalPtr{d_conv_raw_.gpu_addr}, MetalPtr{lw.conv_w.gpu_addr},
                            MetalPtr{c_va}, MetalPtr{q_sm_va}, MetalPtr{k_sm_va},
                            MetalPtr{d_a_raw_.gpu_addr}, MetalPtr{d_b_raw_.gpu_addr},
                            MetalPtr{lw.a_log.gpu_addr}, MetalPtr{lw.dt_bias.gpu_addr},
                            MetalPtr{s_va}, MetalPtr{d_readout_.gpu_addr}, T, ch)) {
          return false;
        }
        if (lw.o_proj.kind == MatrixKind::Q8_0 && lw.o_proj.helix_rank == 0u) {
          if (!enqueue_kernel(k_gdp_gated_rmsnorm_q8_, 8u, T, 1u, 256u, 1u, 1u, err,
                              MetalPtr{d_readout_.gpu_addr}, MetalPtr{d_z_buf_.gpu_addr},
                              MetalPtr{lw.gdp_norm_w.gpu_addr},
                              MetalPtr{d_q8_x_qs_.gpu_addr}, MetalPtr{d_q8_x_d_.gpu_addr},
                              T, eps)) {
            return false;
          }
          skip_o_prep = true;
        } else {
          if (!enqueue_kernel(k_gdp_gated_rmsnorm_, 8u, T, 1u, 256u, 1u, 1u, err,
                              MetalPtr{d_readout_.gpu_addr}, MetalPtr{d_z_buf_.gpu_addr},
                              MetalPtr{lw.gdp_norm_w.gpu_addr}, MetalPtr{d_attn_out_.gpu_addr},
                              T, eps)) {
            return false;
          }
        }
      } else {
        if (!enqueue_kernel(k_gdp_conv1d_silu_, (ch + 255u) / 256u, 1u, 1u, 256u, 1u, 1u, err,
                            MetalPtr{d_conv_raw_.gpu_addr}, MetalPtr{lw.conv_w.gpu_addr},
                            MetalPtr{c_va}, MetalPtr{d_conv_out_.gpu_addr}, T, ch) ||
            !enqueue_kernel(k_gdp_qk_norm_, 32u, T, 1u, 64u, 1u, 1u, err,
                            MetalPtr{d_conv_out_.gpu_addr}, MetalPtr{d_q_norm_.gpu_addr},
                            MetalPtr{d_k_norm_.gpu_addr}, T, ch, koff, qoff) ||
            !enqueue_kernel_nb(k_gdp_scalars_, (T * 288u + 255u) / 256u, 1u, 1u, 256u, 1u, 1u, err,
                               MetalPtr{d_a_raw_.gpu_addr}, MetalPtr{d_b_raw_.gpu_addr},
                               MetalPtr{lw.a_log.gpu_addr}, MetalPtr{lw.dt_bias.gpu_addr},
                               MetalPtr{d_decay_.gpu_addr}, MetalPtr{d_beta_.gpu_addr}, T)) {
          return false;
        }
        if (allow_wy32 && T >= 16u && wy32_total_chunks_ > 0u) {
          if (!launch_wy32_gdp_scan(static_cast<uint32_t>(vgdp), 1u, ch, err)) return false;
        } else {
          if (!enqueue_kernel(k_gdp_scan_, 96u, 1u, 1u, 128u, 1u, 1u, err,
                              MetalPtr{d_q_norm_.gpu_addr}, MetalPtr{d_k_norm_.gpu_addr},
                              MetalPtr{d_conv_out_.gpu_addr},
                              MetalPtr{d_decay_.gpu_addr}, MetalPtr{d_beta_.gpu_addr},
                              MetalPtr{s_va}, MetalPtr{d_readout_.gpu_addr}, T, ch)) {
            return false;
          }
        }
        if (hessians == nullptr && lw.o_proj.kind == MatrixKind::Q8_0 && lw.o_proj.helix_rank == 0u) {
          if (!enqueue_kernel(k_gdp_gated_rmsnorm_q8_, 8u, T, 1u, 256u, 1u, 1u, err,
                              MetalPtr{d_readout_.gpu_addr}, MetalPtr{d_z_buf_.gpu_addr},
                              MetalPtr{lw.gdp_norm_w.gpu_addr},
                              MetalPtr{d_q8_x_qs_.gpu_addr}, MetalPtr{d_q8_x_d_.gpu_addr},
                              T, eps)) {
            return false;
          }
          skip_o_prep = true;
        } else {
          if (!enqueue_kernel(k_gdp_gated_rmsnorm_, 8u, T, 1u, 256u, 1u, 1u, err,
                              MetalPtr{d_readout_.gpu_addr}, MetalPtr{d_z_buf_.gpu_addr},
                              MetalPtr{lw.gdp_norm_w.gpu_addr}, MetalPtr{d_attn_out_.gpu_addr},
                              T, eps)) {
            return false;
          }
        }
      }
      if (hessians) {
        const std::string key = "model.layers." + std::to_string(layer_idx) + ".gdp_out";
        if (!record_hessian(*hessians, key, d_attn_out_.gpu_addr, T, D, err, hessian_weight)) return false;
      }
      if (!launch_linear(lw.o_proj, d_attn_out_.gpu_addr, 0ull, d_mixer_out_.gpu_addr,
                         T, 0u, 0u, 0u, err, skip_o_prep)) {
        return false;
      }
    } else if (lw.kind == LayerKind::FullAttn) {
      const std::array<SharedProjSpec, 3> attn_projs = {{
          {&lw.q_proj, d_q_attn_.gpu_addr, 0u, 0u},
          {&lw.k_proj, d_k_attn_.gpu_addr, 0u, 0u},
          {&lw.v_proj, d_v_attn_.gpu_addr, 0u, 0u},
      }};
      if (!launch_shared_projections(attn_projs, mixer_in_va, T, err)) {
        return false;
      }
      const int32_t vattn = virtual_attn_slot(layer_idx, depth);
      const uint64_t kc_va = slot_kv_k_base_va(sl) + static_cast<size_t>(vattn) * layer_k_bytes_;
      const uint64_t vc_va = slot_kv_v_base_va(sl) + static_cast<size_t>(vattn) * layer_v_bytes_;
      const uint64_t pt_va = slot_page_table_va(sl.slot_idx);
      if (is_blendq()) {
        if (!enqueue_kernel(k_kv_append_blendq_, 8u, T, 1u, 32u, 1u, 1u, err,
                            MetalPtr{d_k_attn_.gpu_addr}, MetalPtr{d_v_attn_.gpu_addr},
                            MetalPtr{kc_va}, MetalPtr{vc_va},
                            T, pos, static_cast<uint32_t>(vattn), MetalPtr{pt_va})) {
          return false;
        }
      } else {
        const uint32_t kvd = 1024u;
        if (!enqueue_kernel(k_kv_append_fp16_, (T * kvd + 255u) / 256u, 1u, 1u, 256u, 1u, 1u, err,
                            MetalPtr{d_k_attn_.gpu_addr}, MetalPtr{d_v_attn_.gpu_addr},
                            MetalPtr{kc_va}, MetalPtr{vc_va}, T, pos, kvd)) {
          return false;
        }
      }
      if (!launch_gqa_single_slot(d_q_attn_.gpu_addr, kc_va, vc_va, d_attn_out_.gpu_addr,
                                  T, pos, static_cast<uint32_t>(vattn), pt_va, err)) {
        return false;
      }
      if (hessians) {
        const std::string key = "model.layers." + std::to_string(layer_idx) + ".attn_out";
        if (!record_hessian(*hessians, key, d_attn_out_.gpu_addr, T, D, err, hessian_weight)) return false;
      }
      if (!launch_linear(lw.o_proj, d_attn_out_.gpu_addr, 0ull, d_mixer_out_.gpu_addr,
                         T, 0u, 0u, 0u, err)) {
        return false;
      }
    } else {
      if (!launch_mlp_block(lw, mixer_in_va, T, layer_idx, hessians, hessian_weight, err)) {
        return false;
      }
    }

    if (lw.conditioned) {
      if (fuse_next_layer_idx >= 0) {
        const auto& nlw = layers_[static_cast<size_t>(fuse_next_layer_idx)];
        const size_t off_d = static_cast<size_t>(cond_slot_idx) * D * sizeof(float);
        const bool next_q8_fuse =
            (hessians == nullptr && T <= 8u && !lora_1tg_ &&
             nlw.cond_down_proj.kind == MatrixKind::Q8_0 && nlw.cond_up_proj.kind == MatrixKind::Q8_0 &&
             nlw.cond_down_proj.helix_rank == 0u && nlw.cond_up_proj.helix_rank == 0u);
        if (next_q8_fuse) {
          return enqueue_kernel(k_gated_residual_rmsnorm_affine_q8_, T, 1u, 1u, 256u, 1u, 1u, err,
                                MetalPtr{x_io_va}, MetalPtr{d_mixer_out_.gpu_addr}, MetalPtr{gate_va},
                                MetalPtr{nlw.norm_w.gpu_addr}, MetalPtr{nlw.cond_gamma.gpu_addr + off_d},
                                MetalPtr{nlw.cond_beta.gpu_addr + off_d}, MetalPtr{d_x_hat_.gpu_addr},
                                MetalPtr{d_q8_x_qs_.gpu_addr}, MetalPtr{d_q8_x_d_.gpu_addr},
                                T, D, eps);
        }
        return enqueue_kernel(k_gated_residual_rmsnorm_affine_, T, 1u, 1u, 256u, 1u, 1u, err,
                              MetalPtr{x_io_va}, MetalPtr{d_mixer_out_.gpu_addr}, MetalPtr{gate_va},
                              MetalPtr{nlw.norm_w.gpu_addr}, MetalPtr{nlw.cond_gamma.gpu_addr + off_d},
                              MetalPtr{nlw.cond_beta.gpu_addr + off_d}, MetalPtr{d_x_hat_.gpu_addr},
                              T, D, eps);
      }
      return enqueue_kernel(k_gated_residual_, (T * D + 255u) / 256u, 1u, 1u, 256u, 1u, 1u, err,
                            MetalPtr{x_io_va}, MetalPtr{d_mixer_out_.gpu_addr}, MetalPtr{gate_va},
                            MetalPtr{x_io_va}, T, D);
    }
    if (fuse_next_layer_idx >= 0) {
      const auto& nlw = layers_[static_cast<size_t>(fuse_next_layer_idx)];
      return enqueue_kernel(k_add_rmsnorm_, T, 1u, 1u, 256u, 1u, 1u, err,
                            MetalPtr{x_io_va}, MetalPtr{d_mixer_out_.gpu_addr},
                            MetalPtr{nlw.norm_w.gpu_addr}, MetalPtr{d_normed_.gpu_addr}, T, D, eps);
    }
    const uint32_t n = T * D;
    return enqueue_kernel(k_add_, (n + 255u) / 256u, 1u, 1u, 256u, 1u, 1u, err,
                          MetalPtr{x_io_va}, MetalPtr{d_mixer_out_.gpu_addr}, MetalPtr{x_io_va}, n);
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
      uint32_t l37_local_count = 0u,
      bool skip_input_block = false,
      int32_t cache_spec_idx = -1) {
    const uint32_t T = static_cast<uint32_t>(chunk);
    const uint32_t u_pos = static_cast<uint32_t>(pos);
    const uint32_t D = 3072u;
    const float eps = static_cast<float>(cfg_.rms_norm_eps);
    const uint32_t chunk_floats = T * D;
    const bool allow_fuse = (hessians == nullptr);
    const bool m1_fused = false;

    wy32_total_chunks_ = 0u;
    if (wy32_enabled_ && T >= 16u) {
      PackedSliceMetaDev m{};
      m.slot = slot_idx;
      m.tok_off = 0u;
      m.tok_len = T;
      m.start_pos = u_pos;
      *reinterpret_cast<PackedSliceMetaDev*>(d_packed_slices_dev_.host_ptr) = m;
      if (!prepare_wy32_tasks(std::span<const PackedSliceMetaDev>(&m, 1u), err)) return false;
    }

    if (!skip_input_block) {
      for (int32_t l = 0; l < 14; ++l) {
        if (!run_layer_gpu(sl, l, 0, 0, T, u_pos, d_hidden_.gpu_addr, hessians, 1.0, err,
                           allow_fuse && (l > 0), (allow_fuse && l < 13) ? (l + 1) : -1, m1_fused)) {
          return false;
        }
      }

      if (cache_spec_idx >= 0 && T == 1u) {
        const uint64_t dst_h =
            d_spec_h_in_.gpu_addr + static_cast<size_t>(cache_spec_idx) * D * sizeof(float);
        if (!enqueue_kernel(k_copy_f32_, (D + 1023u) / 1024u, 1u, 1u, 256u, 1u, 1u, err,
                            MetalPtr{d_hidden_.gpu_addr}, MetalPtr{dst_h}, D) ||
            !save_spec_input_gdp(sl, static_cast<uint32_t>(cache_spec_idx + 1), err)) {
          return false;
        }
      }

      if (!enqueue_kernel(k_copy_f32_, (chunk_floats + 1023u) / 1024u, 1u, 1u, 256u, 1u, 1u, err,
                          MetalPtr{d_hidden_.gpu_addr}, MetalPtr{d_h_in_.gpu_addr}, chunk_floats) ||
          !enqueue_kernel(k_copy_f32_, (chunk_floats + 1023u) / 1024u, 1u, 1u, 256u, 1u, 1u, err,
                          MetalPtr{d_hidden_.gpu_addr}, MetalPtr{d_state_.gpu_addr}, chunk_floats)) {
        return false;
      }
    }

    const uint64_t last_row_off = static_cast<size_t>(chunk - 1) * D * sizeof(float);
    for (int32_t depth = 0; depth < loops; ++depth) {
      const int32_t cidx = cond_state_index(loops, depth);
      const size_t seam_off = static_cast<size_t>(cidx) * D * sizeof(float);
      const double depth_w = linear_depth_weighting ? static_cast<double>(depth + 1) : 1.0;

      if (!enqueue_kernel(k_seam_entry_, T, 1u, 1u, 256u, 1u, 1u, err,
                          MetalPtr{d_state_.gpu_addr}, MetalPtr{d_h_in_.gpu_addr},
                          MetalPtr{seam_entry_norm_.gpu_addr},
                          MetalPtr{seam_entry_gamma_.gpu_addr + seam_off},
                          MetalPtr{seam_entry_beta_.gpu_addr + seam_off},
                          MetalPtr{seam_input_mix_.gpu_addr + seam_off},
                          MetalPtr{d_loop_input_.gpu_addr}, MetalPtr{d_hidden_.gpu_addr},
                          T, D, static_cast<uint32_t>(depth), eps)) {
        return false;
      }

      for (int32_t l = 14; l < 38; ++l) {
        if (!run_layer_gpu(sl, l, depth, cidx, T, u_pos, d_hidden_.gpu_addr, hessians, depth_w, err,
                           allow_fuse && (l > 14), (allow_fuse && l < 37) ? (l + 1) : -1, m1_fused)) {
          return false;
        }
      }

      if (hessians) {
        if (!record_hessian(*hessians, "state_update.in_x", d_loop_input_.gpu_addr, T, D, err, depth_w)) {
          return false;
        }
      }
      if (!launch_linear(state_update_proj_w_, d_loop_input_.gpu_addr, state_update_proj_b_.gpu_addr,
                         d_mixer_out_.gpu_addr, T, 0u, 0u, 0u, err)) {
        return false;
      }

      if (!enqueue_kernel(k_state_update_exit_, (T * D + 255u) / 256u, 1u, 1u, 256u, 1u, 1u, err,
                          MetalPtr{d_state_.gpu_addr}, MetalPtr{d_hidden_.gpu_addr},
                          MetalPtr{d_mixer_out_.gpu_addr},
                          MetalPtr{state_update_base_alpha_.gpu_addr},
                          MetalPtr{seam_exit_gate_.gpu_addr + seam_off},
                          T, D, static_cast<uint32_t>(depth))) {
        return false;
      }

      if (capture_s3_s4 && depth == loops - 2) {
        if (!enqueue_kernel(k_copy_f32_, (D + 1023u) / 1024u, 1u, 1u, 256u, 1u, 1u, err,
                            MetalPtr{d_state_.gpu_addr + last_row_off},
                            MetalPtr{d_s3_dev_.gpu_addr}, D)) {
          return false;
        }
      }
      if (capture_s3_s4 && depth == loops - 1) {
        if (!enqueue_kernel(k_copy_f32_, (D + 1023u) / 1024u, 1u, 1u, 256u, 1u, 1u, err,
                            MetalPtr{d_state_.gpu_addr + last_row_off},
                            MetalPtr{d_s4_dev_.gpu_addr}, D)) {
          return false;
        }
      }
    }

    if (l37_local_count > 0u) {
      const uint32_t n_f = l37_local_count * D;
      const uint64_t l37_src_va =
          d_state_.gpu_addr + static_cast<size_t>(l37_local_start) * D * sizeof(float);
      if (!enqueue_kernel(k_copy_f32_, (n_f + 1023u) / 1024u, 1u, 1u, 256u, 1u, 1u, err,
                          MetalPtr{l37_src_va}, MetalPtr{d_l37_dev_.gpu_addr}, n_f)) {
        return false;
      }
    }

    const int32_t out_cidx = loops - 1;
    if (!enqueue_kernel(k_copy_f32_, (chunk_floats + 1023u) / 1024u, 1u, 1u, 256u, 1u, 1u, err,
                        MetalPtr{d_state_.gpu_addr}, MetalPtr{d_hidden_.gpu_addr}, chunk_floats)) {
      return false;
    }

    if (compute_z3_full && loops >= 2 && n_opts > 0u) {
      const uint64_t out_s_va =
          sl.gdp_s.gpu_addr + static_cast<size_t>(kOutGdpFirstSlot) * kGdpSFloats * sizeof(float);
      const uint64_t out_c_va =
          sl.gdp_conv.gpu_addr + static_cast<size_t>(kOutGdpFirstSlot) * kGdpConvFloats * sizeof(float);
      const uint32_t out_s_n = static_cast<uint32_t>(kOutGdpCount * kGdpSFloats);
      const uint32_t out_c_n = static_cast<uint32_t>(kOutGdpCount * kGdpConvFloats);
      if (!enqueue_kernel(k_copy_f32_, (out_s_n + 1023u) / 1024u, 1u, 1u, 256u, 1u, 1u, err,
                          MetalPtr{out_s_va}, MetalPtr{d_z3_gdp_s_.gpu_addr}, out_s_n) ||
          !enqueue_kernel(k_copy_f32_, (out_c_n + 1023u) / 1024u, 1u, 1u, 256u, 1u, 1u, err,
                          MetalPtr{out_c_va}, MetalPtr{d_z3_gdp_conv_.gpu_addr}, out_c_n)) {
        return false;
      }

      if (chunk == 1) {
        if (!enqueue_kernel(k_copy_f32_, (D + 1023u) / 1024u, 1u, 1u, 256u, 1u, 1u, err,
                            MetalPtr{d_s3_dev_.gpu_addr}, MetalPtr{d_z3_hidden_.gpu_addr}, D)) {
          return false;
        }
        for (int32_t l = 38; l < 52; ++l) {
          if (!run_layer_gpu(sl, l, 0, out_cidx, 1u, u_pos, d_z3_hidden_.gpu_addr, nullptr, 1.0, err,
                             l > 38, (l < 51) ? (l + 1) : -1, true)) {
            return false;
          }
        }
        if (!enqueue_kernel(k_rmsnorm_, 1u, 1u, 1u, 256u, 1u, 1u, err,
                            MetalPtr{d_z3_hidden_.gpu_addr}, MetalPtr{norm_f_.gpu_addr},
                            MetalPtr{d_z3_hidden_.gpu_addr}, 1u, D, eps)) {
          return false;
        }
        if (!launch_option_logits(d_z3_hidden_.gpu_addr, n_opts,
                                  d_z3_opt_logits_dev_.gpu_addr,
                                  d_z3_full_logits_dev_.gpu_addr, err)) {
          return false;
        }
        if (!enqueue_kernel(k_copy_f32_, (out_s_n + 1023u) / 1024u, 1u, 1u, 256u, 1u, 1u, err,
                            MetalPtr{d_z3_gdp_s_.gpu_addr}, MetalPtr{out_s_va}, out_s_n) ||
            !enqueue_kernel(k_copy_f32_, (out_c_n + 1023u) / 1024u, 1u, 1u, 256u, 1u, 1u, err,
                            MetalPtr{d_z3_gdp_conv_.gpu_addr}, MetalPtr{out_c_va}, out_c_n)) {
          return false;
        }
        for (int32_t l = 38; l < 52; ++l) {
          if (!run_layer_gpu(sl, l, 0, out_cidx, 1u, u_pos, d_hidden_.gpu_addr, hessians, 1.0, err,
                             allow_fuse && (l > 38), (allow_fuse && l < 51) ? (l + 1) : -1, true)) {
            return false;
          }
        }
        return enqueue_kernel(k_rmsnorm_, 1u, 1u, 1u, 256u, 1u, 1u, err,
                              MetalPtr{d_hidden_.gpu_addr}, MetalPtr{norm_f_.gpu_addr},
                              MetalPtr{d_hidden_.gpu_addr}, 1u, D, eps);
      }

      for (int32_t l = 38; l < 52; ++l) {
        if (!run_layer_gpu(sl, l, 0, out_cidx, T, u_pos, d_hidden_.gpu_addr, hessians, 1.0, err,
                           allow_fuse && (l > 38), (allow_fuse && l < 51) ? (l + 1) : -1, false)) {
          return false;
        }
      }
      if (!enqueue_kernel(k_rmsnorm_, T, 1u, 1u, 256u, 1u, 1u, err,
                          MetalPtr{d_hidden_.gpu_addr}, MetalPtr{norm_f_.gpu_addr},
                          MetalPtr{d_hidden_.gpu_addr}, T, D, eps)) {
        return false;
      }

      if (!enqueue_kernel(k_copy_f32_, (out_s_n + 1023u) / 1024u, 1u, 1u, 256u, 1u, 1u, err,
                          MetalPtr{out_s_va}, MetalPtr{d_z3_gdp_s_post_.gpu_addr}, out_s_n) ||
          !enqueue_kernel(k_copy_f32_, (out_c_n + 1023u) / 1024u, 1u, 1u, 256u, 1u, 1u, err,
                          MetalPtr{out_c_va}, MetalPtr{d_z3_gdp_conv_post_.gpu_addr}, out_c_n) ||
          !copy_z3_vattn14_kv_slice(sl, u_pos, T, /*save=*/true, err)) {
        return false;
      }

      if (!enqueue_kernel(k_copy_f32_, (out_s_n + 1023u) / 1024u, 1u, 1u, 256u, 1u, 1u, err,
                          MetalPtr{d_z3_gdp_s_.gpu_addr}, MetalPtr{out_s_va}, out_s_n) ||
          !enqueue_kernel(k_copy_f32_, (out_c_n + 1023u) / 1024u, 1u, 1u, 256u, 1u, 1u, err,
                          MetalPtr{d_z3_gdp_conv_.gpu_addr}, MetalPtr{out_c_va}, out_c_n)) {
        return false;
      }
      const uint32_t T_prev = T - 1u;
      for (int32_t l = 38; l < 52; ++l) {
        if (!run_layer_gpu(sl, l, 0, out_cidx, T_prev, u_pos, d_state_.gpu_addr, nullptr, 1.0, err,
                           l > 38, (l < 51) ? (l + 1) : -1, false, /*allow_wy32=*/false)) {
          return false;
        }
      }
      const uint32_t last_pos = u_pos + T - 1u;
      if (!enqueue_kernel(k_copy_f32_, (D + 1023u) / 1024u, 1u, 1u, 256u, 1u, 1u, err,
                          MetalPtr{d_s3_dev_.gpu_addr}, MetalPtr{d_z3_hidden_.gpu_addr}, D)) {
        return false;
      }
      for (int32_t l = 38; l < 52; ++l) {
        if (!run_layer_gpu(sl, l, 0, out_cidx, 1u, last_pos, d_z3_hidden_.gpu_addr, nullptr, 1.0, err,
                           l > 38, (l < 51) ? (l + 1) : -1, false)) {
          return false;
        }
      }
      if (!enqueue_kernel(k_rmsnorm_, 1u, 1u, 1u, 256u, 1u, 1u, err,
                          MetalPtr{d_z3_hidden_.gpu_addr}, MetalPtr{norm_f_.gpu_addr},
                          MetalPtr{d_z3_hidden_.gpu_addr}, 1u, D, eps)) {
        return false;
      }
      if (!launch_option_logits(d_z3_hidden_.gpu_addr, n_opts,
                                d_z3_opt_logits_dev_.gpu_addr,
                                d_z3_full_logits_dev_.gpu_addr, err)) {
        return false;
      }

      return enqueue_kernel(k_copy_f32_, (out_s_n + 1023u) / 1024u, 1u, 1u, 256u, 1u, 1u, err,
                            MetalPtr{d_z3_gdp_s_post_.gpu_addr}, MetalPtr{out_s_va}, out_s_n) &&
             enqueue_kernel(k_copy_f32_, (out_c_n + 1023u) / 1024u, 1u, 1u, 256u, 1u, 1u, err,
                            MetalPtr{d_z3_gdp_conv_post_.gpu_addr}, MetalPtr{out_c_va}, out_c_n) &&
             copy_z3_vattn14_kv_slice(sl, u_pos, T, /*save=*/false, err);
    }

    for (int32_t l = 38; l < 52; ++l) {
      if (!run_layer_gpu(sl, l, 0, out_cidx, T, u_pos, d_hidden_.gpu_addr, hessians, 1.0, err,
                         allow_fuse && (l > 38), (allow_fuse && l < 51) ? (l + 1) : -1, m1_fused)) {
        return false;
      }
    }
    return enqueue_kernel(k_rmsnorm_, T, 1u, 1u, 256u, 1u, 1u, err,
                          MetalPtr{d_hidden_.gpu_addr}, MetalPtr{norm_f_.gpu_addr},
                          MetalPtr{d_hidden_.gpu_addr}, T, D, eps);
  }

  // Packed multi-slot layer execution: ONE AMX GEMM across all `total_tok` tokens of all B slots!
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

    uint64_t mixer_in_va = d_normed_.gpu_addr;
    uint64_t gate_va = 0ull;
    if (lw.conditioned) {
      const size_t off_d = static_cast<size_t>(cond_slot_idx) * D * sizeof(float);
      const size_t off_r = static_cast<size_t>(cond_slot_idx) * 256u * sizeof(float);
      const uint64_t gamma_va = lw.cond_gamma.gpu_addr + off_d;
      const uint64_t beta_va = lw.cond_beta.gpu_addr + off_d;
      gate_va = lw.cond_gate.gpu_addr + off_d;
      const uint64_t ag_va = lw.cond_adapter_gate.gpu_addr + off_r;

      const bool want_q8_fuse =
          (total_tok <= 8u && !lora_1tg_ &&
           lw.cond_down_proj.kind == MatrixKind::Q8_0 && lw.cond_up_proj.kind == MatrixKind::Q8_0 &&
           lw.cond_down_proj.helix_rank == 0u && lw.cond_up_proj.helix_rank == 0u);
      bool x_hat_q8_ready = (skip_pre_norm && want_q8_fuse);
      if (!skip_pre_norm) {
        if (want_q8_fuse) {
          if (!enqueue_kernel(k_rmsnorm_affine_mod_q8_, total_tok, 1u, 1u, 256u, 1u, 1u, err,
                              MetalPtr{x_io_va}, MetalPtr{lw.norm_w.gpu_addr},
                              MetalPtr{gamma_va}, MetalPtr{beta_va},
                              MetalPtr{d_x_hat_.gpu_addr}, MetalPtr{d_q8_x_qs_.gpu_addr},
                              MetalPtr{d_q8_x_d_.gpu_addr}, total_tok, D, eps)) {
            return false;
          }
          x_hat_q8_ready = true;
        } else {
          if (!enqueue_kernel(k_rmsnorm_affine_mod_, total_tok, 1u, 1u, 256u, 1u, 1u, err,
                              MetalPtr{x_io_va}, MetalPtr{lw.norm_w.gpu_addr},
                              MetalPtr{gamma_va}, MetalPtr{beta_va},
                              MetalPtr{d_x_hat_.gpu_addr}, total_tok, D, eps)) {
            return false;
          }
        }
      }
      if (!launch_cond_lora(lw, ag_va, total_tok, layer_idx, nullptr, 1.0, x_hat_q8_ready, err)) {
        return false;
      }
      mixer_in_va = d_x_hat_.gpu_addr;
    } else if (!skip_pre_norm) {
      if (!enqueue_kernel(k_rmsnorm_, total_tok, 1u, 1u, 256u, 1u, 1u, err,
                          MetalPtr{x_io_va}, MetalPtr{lw.norm_w.gpu_addr},
                          MetalPtr{d_normed_.gpu_addr}, total_tok, D, eps)) {
        return false;
      }
    }

    const uint32_t n_slices = static_cast<uint32_t>(slices.size());
    uint32_t max_slice_len = 0u;
    for (const auto& ps : slices) max_slice_len = std::max(max_slice_len, ps.tok_len);

    if (lw.kind == LayerKind::Gdp) {
      const std::array<SharedProjSpec, 6> gdp_projs = {{
          {&lw.v_proj, d_conv_raw_.gpu_addr, 11264u, 0u},
          {&lw.k_proj, d_conv_raw_.gpu_addr, 11264u, 9216u},
          {&lw.q_proj, d_conv_raw_.gpu_addr, 11264u, 10752u},
          {&lw.z_proj, d_z_buf_.gpu_addr, 0u, 0u},
          {&lw.a_proj, d_a_raw_.gpu_addr, 0u, 0u},
          {&lw.b_proj, d_b_raw_.gpu_addr, 0u, 0u},
      }};
      if (!launch_shared_projections(gdp_projs, mixer_in_va, total_tok, err)) {
        return false;
      }
      const int32_t vgdp = virtual_gdp_slot(layer_idx, depth);
      bool skip_o_prep = false;
      if (all_len1) {
        if (!enqueue_kernel(k_gdp_step_m1_fused_, 8u, n_slices, 1u, 256u, 1u, 1u, err,
                            MetalPtr{d_conv_raw_.gpu_addr}, MetalPtr{lw.conv_w.gpu_addr},
                            MetalPtr{d_a_raw_.gpu_addr}, MetalPtr{d_b_raw_.gpu_addr},
                            MetalPtr{lw.a_log.gpu_addr}, MetalPtr{lw.dt_bias.gpu_addr},
                            MetalPtr{d_z_buf_.gpu_addr}, MetalPtr{lw.gdp_norm_w.gpu_addr},
                            MetalPtr{d_slot_gdp_s_ptrs_dev_.gpu_addr},
                            MetalPtr{d_slot_gdp_conv_ptrs_dev_.gpu_addr},
                            MetalPtr{d_batch_slots_dev_.gpu_addr},
                            MetalPtr{d_attn_out_.gpu_addr}, static_cast<uint32_t>(vgdp), n_slices, eps)) {
          return false;
        }
      } else {
        const uint32_t ch = 11264u, koff = 9216u, qoff = 10752u;
        // Single-dispatch multi-slot conv1d_silu + Compact-WY32 (or serial) scan across all B packed slices!
        if (!enqueue_kernel(k_gdp_conv1d_silu_packed_, (ch + 255u) / 256u, n_slices, 1u,
                            256u, 1u, 1u, err,
                            MetalPtr{d_conv_raw_.gpu_addr}, MetalPtr{lw.conv_w.gpu_addr},
                            MetalPtr{d_slot_gdp_conv_ptrs_dev_.gpu_addr},
                            MetalPtr{d_packed_slices_dev_.gpu_addr},
                            MetalPtr{d_conv_out_.gpu_addr},
                            static_cast<uint32_t>(vgdp), n_slices, ch) ||
            !enqueue_kernel(k_gdp_qk_norm_, 32u, total_tok, 1u, 64u, 1u, 1u, err,
                            MetalPtr{d_conv_out_.gpu_addr}, MetalPtr{d_q_norm_.gpu_addr},
                            MetalPtr{d_k_norm_.gpu_addr}, total_tok, ch, koff, qoff) ||
            !enqueue_kernel_nb(k_gdp_scalars_, (total_tok * 288u + 255u) / 256u, 1u, 1u,
                               256u, 1u, 1u, err,
                               MetalPtr{d_a_raw_.gpu_addr}, MetalPtr{d_b_raw_.gpu_addr},
                               MetalPtr{lw.a_log.gpu_addr}, MetalPtr{lw.dt_bias.gpu_addr},
                               MetalPtr{d_decay_.gpu_addr}, MetalPtr{d_beta_.gpu_addr}, total_tok)) {
          return false;
        }
        if (max_slice_len >= 16u && wy32_total_chunks_ > 0u) {
          if (!launch_wy32_gdp_scan(static_cast<uint32_t>(vgdp), n_slices, ch, err)) return false;
        } else {
          if (!enqueue_kernel(k_gdp_scan_packed_, 96u, n_slices, 1u, 128u, 1u, 1u, err,
                              MetalPtr{d_q_norm_.gpu_addr}, MetalPtr{d_k_norm_.gpu_addr},
                              MetalPtr{d_conv_out_.gpu_addr},
                              MetalPtr{d_decay_.gpu_addr}, MetalPtr{d_beta_.gpu_addr},
                              MetalPtr{d_slot_gdp_s_ptrs_dev_.gpu_addr},
                              MetalPtr{d_packed_slices_dev_.gpu_addr},
                              MetalPtr{d_readout_.gpu_addr},
                              static_cast<uint32_t>(vgdp), n_slices, ch)) {
            return false;
          }
        }
        if (lw.o_proj.kind == MatrixKind::Q8_0 && lw.o_proj.helix_rank == 0u) {
          if (!enqueue_kernel(k_gdp_gated_rmsnorm_q8_, 8u, total_tok, 1u, 256u, 1u, 1u, err,
                              MetalPtr{d_readout_.gpu_addr}, MetalPtr{d_z_buf_.gpu_addr},
                              MetalPtr{lw.gdp_norm_w.gpu_addr},
                              MetalPtr{d_q8_x_qs_.gpu_addr}, MetalPtr{d_q8_x_d_.gpu_addr},
                              total_tok, eps)) {
            return false;
          }
          skip_o_prep = true;
        } else {
          if (!enqueue_kernel(k_gdp_gated_rmsnorm_, 8u, total_tok, 1u, 256u, 1u, 1u, err,
                              MetalPtr{d_readout_.gpu_addr}, MetalPtr{d_z_buf_.gpu_addr},
                              MetalPtr{lw.gdp_norm_w.gpu_addr}, MetalPtr{d_attn_out_.gpu_addr},
                              total_tok, eps)) {
            return false;
          }
        }
      }
      if (!launch_linear(lw.o_proj, d_attn_out_.gpu_addr, 0ull, d_mixer_out_.gpu_addr,
                         total_tok, 0u, 0u, 0u, err, skip_o_prep)) {
        return false;
      }
    } else if (lw.kind == LayerKind::FullAttn) {
      const std::array<SharedProjSpec, 3> attn_projs = {{
          {&lw.q_proj, d_q_attn_.gpu_addr, 0u, 0u},
          {&lw.k_proj, d_k_attn_.gpu_addr, 0u, 0u},
          {&lw.v_proj, d_v_attn_.gpu_addr, 0u, 0u},
      }};
      if (!launch_shared_projections(attn_projs, mixer_in_va, total_tok, err)) {
        return false;
      }
      const int32_t vattn = virtual_attn_slot(layer_idx, depth);
      if (is_blendq()) {
        const uint32_t kv_stride = kv_layer_tokens();
        const uint64_t pt_va = is_elastic_kv() ? d_page_table_.gpu_addr : 0ull;
        const int32_t pt_stride = page_table_stride();
        if (all_len1) {
          if (!enqueue_kernel(k_kv_append_blendq_batched_, 8u, n_slices, 1u,
                              32u, 1u, 1u, err,
                              MetalPtr{d_k_attn_.gpu_addr}, MetalPtr{d_v_attn_.gpu_addr},
                              MetalPtr{d_slot_kv_k_ptrs_dev_.gpu_addr},
                              MetalPtr{d_slot_kv_v_ptrs_dev_.gpu_addr},
                              MetalPtr{d_batch_slots_dev_.gpu_addr},
                              MetalPtr{d_batch_pos_dev_.gpu_addr},
                              static_cast<uint32_t>(vattn), kv_stride,
                              n_slices, MetalPtr{pt_va}, pt_stride) ||
              !enqueue_kernel(k_gqa_attn_batched_blendq_, 24u, n_slices, 1u, 128u, 1u, 1u, err,
                              MetalPtr{d_q_attn_.gpu_addr},
                              MetalPtr{d_slot_kv_k_ptrs_dev_.gpu_addr},
                              MetalPtr{d_slot_kv_v_ptrs_dev_.gpu_addr},
                              MetalPtr{d_batch_slots_dev_.gpu_addr},
                              MetalPtr{d_batch_pos_dev_.gpu_addr},
                              MetalPtr{d_attn_out_.gpu_addr},
                              static_cast<uint32_t>(vattn), kv_stride,
                              n_slices, MetalPtr{pt_va}, pt_stride)) {
            return false;
          }
        } else {
          if (!enqueue_kernel(k_kv_append_blendq_packed_,
                              8u, max_slice_len, n_slices, 32u, 1u, 1u, err,
                              MetalPtr{d_k_attn_.gpu_addr}, MetalPtr{d_v_attn_.gpu_addr},
                              MetalPtr{d_slot_kv_k_ptrs_dev_.gpu_addr},
                              MetalPtr{d_slot_kv_v_ptrs_dev_.gpu_addr},
                              MetalPtr{d_packed_slices_dev_.gpu_addr},
                              static_cast<uint32_t>(vattn), kv_stride,
                              n_slices, MetalPtr{pt_va}, pt_stride)) {
            return false;
          }
          if (max_slice_len >= 16u) {
            if (!enqueue_kernel(k_gqa_prefill_fa2_packed_blendq_,
                                8u, (max_slice_len + 15u) / 16u, n_slices, 192u, 1u, 1u, err,
                                MetalPtr{d_q_attn_.gpu_addr},
                                MetalPtr{d_slot_kv_k_ptrs_dev_.gpu_addr},
                                MetalPtr{d_slot_kv_v_ptrs_dev_.gpu_addr},
                                MetalPtr{d_packed_slices_dev_.gpu_addr},
                                MetalPtr{d_attn_out_.gpu_addr},
                                static_cast<uint32_t>(vattn), kv_stride,
                                n_slices, MetalPtr{pt_va}, pt_stride)) {
              return false;
            }
          } else {
            if (!enqueue_kernel(k_gqa_decode_packed_blendq_,
                                24u, max_slice_len, n_slices, 128u, 1u, 1u, err,
                                MetalPtr{d_q_attn_.gpu_addr},
                                MetalPtr{d_slot_kv_k_ptrs_dev_.gpu_addr},
                                MetalPtr{d_slot_kv_v_ptrs_dev_.gpu_addr},
                                MetalPtr{d_packed_slices_dev_.gpu_addr},
                                MetalPtr{d_attn_out_.gpu_addr},
                                static_cast<uint32_t>(vattn), kv_stride,
                                n_slices, MetalPtr{pt_va}, pt_stride)) {
              return false;
            }
          }
        }
      } else if (all_len1) {
        const uint32_t kvd = 1024u;
        if (!enqueue_kernel(k_kv_append_fp16_batched_, (kvd + 255u) / 256u, n_slices, 1u,
                            256u, 1u, 1u, err,
                            MetalPtr{d_k_attn_.gpu_addr}, MetalPtr{d_v_attn_.gpu_addr},
                            MetalPtr{d_slot_kv_k_ptrs_dev_.gpu_addr},
                            MetalPtr{d_slot_kv_v_ptrs_dev_.gpu_addr},
                            MetalPtr{d_batch_slots_dev_.gpu_addr},
                            MetalPtr{d_batch_pos_dev_.gpu_addr},
                            static_cast<uint32_t>(vattn), static_cast<uint32_t>(opts_.max_ctx),
                            n_slices, kvd) ||
            !enqueue_kernel(k_gqa_attn_batched_, 24u, n_slices, 1u, 128u, 1u, 1u, err,
                            MetalPtr{d_q_attn_.gpu_addr},
                            MetalPtr{d_slot_kv_k_ptrs_dev_.gpu_addr},
                            MetalPtr{d_slot_kv_v_ptrs_dev_.gpu_addr},
                            MetalPtr{d_batch_slots_dev_.gpu_addr},
                            MetalPtr{d_batch_pos_dev_.gpu_addr},
                            MetalPtr{d_attn_out_.gpu_addr},
                            static_cast<uint32_t>(vattn), static_cast<uint32_t>(opts_.max_ctx),
                            n_slices)) {
          return false;
        }
      } else {
        const uint32_t kvd = 1024u;
        // Single-dispatch multi-slot KV append + FA2/Decode across all B packed slices!
        if (!enqueue_kernel(k_kv_append_fp16_packed_,
                            (max_slice_len * kvd + 255u) / 256u, n_slices, 1u, 256u, 1u, 1u, err,
                            MetalPtr{d_k_attn_.gpu_addr}, MetalPtr{d_v_attn_.gpu_addr},
                            MetalPtr{d_slot_kv_k_ptrs_dev_.gpu_addr},
                            MetalPtr{d_slot_kv_v_ptrs_dev_.gpu_addr},
                            MetalPtr{d_packed_slices_dev_.gpu_addr},
                            static_cast<uint32_t>(vattn), static_cast<uint32_t>(opts_.max_ctx),
                            n_slices, kvd)) {
          return false;
        }
        if (max_slice_len >= 16u) {
          if (!enqueue_kernel(k_gqa_prefill_fa2_packed_,
                              8u, (max_slice_len + 15u) / 16u, n_slices, 192u, 1u, 1u, err,
                              MetalPtr{d_q_attn_.gpu_addr},
                              MetalPtr{d_slot_kv_k_ptrs_dev_.gpu_addr},
                              MetalPtr{d_slot_kv_v_ptrs_dev_.gpu_addr},
                              MetalPtr{d_packed_slices_dev_.gpu_addr},
                              MetalPtr{d_attn_out_.gpu_addr},
                              static_cast<uint32_t>(vattn), static_cast<uint32_t>(opts_.max_ctx),
                              n_slices)) {
            return false;
          }
        } else {
          if (!enqueue_kernel(k_gqa_decode_packed_,
                              24u, max_slice_len, n_slices, 128u, 1u, 1u, err,
                              MetalPtr{d_q_attn_.gpu_addr},
                              MetalPtr{d_slot_kv_k_ptrs_dev_.gpu_addr},
                              MetalPtr{d_slot_kv_v_ptrs_dev_.gpu_addr},
                              MetalPtr{d_packed_slices_dev_.gpu_addr},
                              MetalPtr{d_attn_out_.gpu_addr},
                              static_cast<uint32_t>(vattn), static_cast<uint32_t>(opts_.max_ctx),
                              n_slices)) {
            return false;
          }
        }
      }
      if (!launch_linear(lw.o_proj, d_attn_out_.gpu_addr, 0ull, d_mixer_out_.gpu_addr,
                         total_tok, 0u, 0u, 0u, err)) {
        return false;
      }
    } else {
      if (!launch_mlp_block(lw, mixer_in_va, total_tok, layer_idx, nullptr, 1.0, err)) {
        return false;
      }
    }

    if (lw.conditioned) {
      if (fuse_next_layer_idx >= 0) {
        const auto& nlw = layers_[static_cast<size_t>(fuse_next_layer_idx)];
        const size_t off_d = static_cast<size_t>(cond_slot_idx) * D * sizeof(float);
        const bool next_q8_fuse =
            (total_tok <= 8u && !lora_1tg_ &&
             nlw.cond_down_proj.kind == MatrixKind::Q8_0 && nlw.cond_up_proj.kind == MatrixKind::Q8_0 &&
             nlw.cond_down_proj.helix_rank == 0u && nlw.cond_up_proj.helix_rank == 0u);
        if (next_q8_fuse) {
          return enqueue_kernel(k_gated_residual_rmsnorm_affine_q8_, total_tok, 1u, 1u, 256u, 1u, 1u, err,
                                MetalPtr{x_io_va}, MetalPtr{d_mixer_out_.gpu_addr}, MetalPtr{gate_va},
                                MetalPtr{nlw.norm_w.gpu_addr}, MetalPtr{nlw.cond_gamma.gpu_addr + off_d},
                                MetalPtr{nlw.cond_beta.gpu_addr + off_d}, MetalPtr{d_x_hat_.gpu_addr},
                                MetalPtr{d_q8_x_qs_.gpu_addr}, MetalPtr{d_q8_x_d_.gpu_addr},
                                total_tok, D, eps);
        }
        return enqueue_kernel(k_gated_residual_rmsnorm_affine_, total_tok, 1u, 1u, 256u, 1u, 1u, err,
                              MetalPtr{x_io_va}, MetalPtr{d_mixer_out_.gpu_addr}, MetalPtr{gate_va},
                              MetalPtr{nlw.norm_w.gpu_addr}, MetalPtr{nlw.cond_gamma.gpu_addr + off_d},
                              MetalPtr{nlw.cond_beta.gpu_addr + off_d}, MetalPtr{d_x_hat_.gpu_addr},
                              total_tok, D, eps);
      }
      return enqueue_kernel(k_gated_residual_, (total_tok * D + 255u) / 256u, 1u, 1u,
                            256u, 1u, 1u, err, MetalPtr{x_io_va}, MetalPtr{d_mixer_out_.gpu_addr},
                            MetalPtr{gate_va}, MetalPtr{x_io_va}, total_tok, D);
    }
    if (fuse_next_layer_idx >= 0) {
      const auto& nlw = layers_[static_cast<size_t>(fuse_next_layer_idx)];
      return enqueue_kernel(k_add_rmsnorm_, total_tok, 1u, 1u, 256u, 1u, 1u, err,
                            MetalPtr{x_io_va}, MetalPtr{d_mixer_out_.gpu_addr},
                            MetalPtr{nlw.norm_w.gpu_addr}, MetalPtr{d_normed_.gpu_addr},
                            total_tok, D, eps);
    }
    const uint32_t n = total_tok * D;
    return enqueue_kernel(k_add_, (n + 255u) / 256u, 1u, 1u, 256u, 1u, 1u, err,
                          MetalPtr{x_io_va}, MetalPtr{d_mixer_out_.gpu_addr}, MetalPtr{x_io_va}, n);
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

    auto* meta_dst = reinterpret_cast<PackedSliceMetaDev*>(d_packed_slices_dev_.host_ptr);
    uint32_t n_finals = 0u;
    bool any_s3_s4 = false;
    std::vector<size_t> z3_slice_indices;
    for (size_t i = 0; i < slices.size(); ++i) {
      meta_dst[i].slot = slices[i].slot;
      meta_dst[i].tok_off = slices[i].tok_off;
      meta_dst[i].tok_len = slices[i].tok_len;
      meta_dst[i].start_pos = slices[i].start_pos;
      if (slices[i].is_final) ++n_finals;
      if (slices[i].capture_s3_s4) any_s3_s4 = true;
      if (slices[i].compute_z3_full) z3_slice_indices.push_back(i);
    }

    wy32_total_chunks_ = 0u;
    if (wy32_enabled_ && !all_len1) {
      if (!prepare_wy32_tasks(
              std::span<const PackedSliceMetaDev>(meta_dst, slices.size()), err)) {
        return false;
      }
    }

    for (int32_t l = 0; l < 14; ++l) {
      if (!run_packed_layer_gpu(slices, total_tok, all_len1, l, 0, 0, d_hidden_.gpu_addr,
                                l > 0, (l < 13) ? (l + 1) : -1, err)) {
        return false;
      }
    }

    if (!enqueue_kernel(k_copy_f32_, (chunk_floats + 1023u) / 1024u, 1u, 1u, 256u, 1u, 1u, err,
                        MetalPtr{d_hidden_.gpu_addr}, MetalPtr{d_h_in_.gpu_addr}, chunk_floats) ||
        !enqueue_kernel(k_copy_f32_, (chunk_floats + 1023u) / 1024u, 1u, 1u, 256u, 1u, 1u, err,
                        MetalPtr{d_hidden_.gpu_addr}, MetalPtr{d_state_.gpu_addr}, chunk_floats)) {
      return false;
    }

    for (int32_t depth = 0; depth < loops; ++depth) {
      const int32_t cidx = cond_state_index(loops, depth);
      const size_t seam_off = static_cast<size_t>(cidx) * D * sizeof(float);

      if (!enqueue_kernel(k_seam_entry_, total_tok, 1u, 1u, 256u, 1u, 1u, err,
                          MetalPtr{d_state_.gpu_addr}, MetalPtr{d_h_in_.gpu_addr},
                          MetalPtr{seam_entry_norm_.gpu_addr},
                          MetalPtr{seam_entry_gamma_.gpu_addr + seam_off},
                          MetalPtr{seam_entry_beta_.gpu_addr + seam_off},
                          MetalPtr{seam_input_mix_.gpu_addr + seam_off},
                          MetalPtr{d_loop_input_.gpu_addr}, MetalPtr{d_hidden_.gpu_addr},
                          total_tok, D, static_cast<uint32_t>(depth), eps)) {
        return false;
      }

      for (int32_t l = 14; l < 38; ++l) {
        if (!run_packed_layer_gpu(slices, total_tok, all_len1, l, depth, cidx, d_hidden_.gpu_addr,
                                  l > 14, (l < 37) ? (l + 1) : -1, err)) {
          return false;
        }
      }

      if (!launch_linear(state_update_proj_w_, d_loop_input_.gpu_addr, state_update_proj_b_.gpu_addr,
                         d_mixer_out_.gpu_addr, total_tok, 0u, 0u, 0u, err) ||
          !enqueue_kernel(k_state_update_exit_, (total_tok * D + 255u) / 256u, 1u, 1u,
                          256u, 1u, 1u, err,
                          MetalPtr{d_state_.gpu_addr}, MetalPtr{d_hidden_.gpu_addr},
                          MetalPtr{d_mixer_out_.gpu_addr},
                          MetalPtr{state_update_base_alpha_.gpu_addr},
                          MetalPtr{seam_exit_gate_.gpu_addr + seam_off},
                          total_tok, D, static_cast<uint32_t>(depth))) {
        return false;
      }

      if (any_s3_s4 && n_finals > 0u && depth == loops - 2) {
        if (!enqueue_kernel(k_gather_rows_f32_, n_finals, 1u, 1u, 256u, 1u, 1u, err,
                            MetalPtr{d_state_.gpu_addr}, MetalPtr{d_batch_row_idx_dev_.gpu_addr},
                            MetalPtr{d_batch_s3_dev_.gpu_addr}, n_finals, D)) {
          return false;
        }
      }
      if (any_s3_s4 && n_finals > 0u && depth == loops - 1) {
        if (!enqueue_kernel(k_gather_rows_f32_, n_finals, 1u, 1u, 256u, 1u, 1u, err,
                            MetalPtr{d_state_.gpu_addr}, MetalPtr{d_batch_row_idx_dev_.gpu_addr},
                            MetalPtr{d_batch_s4_dev_.gpu_addr}, n_finals, D)) {
          return false;
        }
      }
    }

    if (capture_l37_chunk) {
      if (!enqueue_kernel(k_copy_f32_, (chunk_floats + 1023u) / 1024u, 1u, 1u, 256u, 1u, 1u, err,
                          MetalPtr{d_state_.gpu_addr}, MetalPtr{d_l37_dev_.gpu_addr}, chunk_floats)) {
        return false;
      }
    }

    const int32_t out_cidx = loops - 1;
    if (!enqueue_kernel(k_copy_f32_, (chunk_floats + 1023u) / 1024u, 1u, 1u, 256u, 1u, 1u, err,
                        MetalPtr{d_state_.gpu_addr}, MetalPtr{d_hidden_.gpu_addr}, chunk_floats)) {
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
      if (!flush_burst(true, err)) return false;
      pre_z3_gdp.resize(z3_slice_indices.size());
      for (size_t zi = 0; zi < z3_slice_indices.size(); ++zi) {
        const auto& ps = slices[z3_slice_indices[zi]];
        const auto& sl = slots_[static_cast<size_t>(ps.slot)];
        const auto* out_s_ptr =
            reinterpret_cast<const float*>(sl.gdp_s.host_ptr) +
            static_cast<size_t>(kOutGdpFirstSlot) * kGdpSFloats;
        const auto* out_c_ptr =
            reinterpret_cast<const float*>(sl.gdp_conv.host_ptr) +
            static_cast<size_t>(kOutGdpFirstSlot) * kGdpConvFloats;
        pre_z3_gdp[zi].s.assign(out_s_ptr, out_s_ptr + out_s_n);
        pre_z3_gdp[zi].c.assign(out_c_ptr, out_c_ptr + out_c_n);
      }
    }

    for (int32_t l = 38; l < 52; ++l) {
      if (!run_packed_layer_gpu(slices, total_tok, all_len1, l, 0, out_cidx, d_hidden_.gpu_addr,
                                l > 38, (l < 51) ? (l + 1) : -1, err)) {
        return false;
      }
    }
    if (!enqueue_kernel(k_rmsnorm_, total_tok, 1u, 1u, 256u, 1u, 1u, err,
                        MetalPtr{d_hidden_.gpu_addr}, MetalPtr{norm_f_.gpu_addr},
                        MetalPtr{d_hidden_.gpu_addr}, total_tok, D, eps)) {
      return false;
    }

    for (size_t zi = 0; zi < z3_slice_indices.size(); ++zi) {
      const auto& ps = slices[z3_slice_indices[zi]];
      auto& sl = slots_[static_cast<size_t>(ps.slot)];
      const auto opts = get_opts(ps.item_idx);
      const uint32_t n_opts = static_cast<uint32_t>(opts.size());
      const uint64_t out_s_va =
          sl.gdp_s.gpu_addr + static_cast<size_t>(kOutGdpFirstSlot) * kGdpSFloats * sizeof(float);
      const uint64_t out_c_va =
          sl.gdp_conv.gpu_addr + static_cast<size_t>(kOutGdpFirstSlot) * kGdpConvFloats * sizeof(float);

      if (!enqueue_kernel(k_copy_f32_, (out_s_n + 1023u) / 1024u, 1u, 1u, 256u, 1u, 1u, err,
                          MetalPtr{out_s_va}, MetalPtr{d_z3_gdp_s_post_.gpu_addr}, out_s_n) ||
          !enqueue_kernel(k_copy_f32_, (out_c_n + 1023u) / 1024u, 1u, 1u, 256u, 1u, 1u, err,
                          MetalPtr{out_c_va}, MetalPtr{d_z3_gdp_conv_post_.gpu_addr}, out_c_n) ||
          !copy_z3_vattn14_kv_slice(sl, ps.start_pos, ps.tok_len, /*save=*/true, err) ||
          !flush_burst(true, err)) {
        return false;
      }

      auto* out_s_ptr = reinterpret_cast<float*>(sl.gdp_s.host_ptr) +
                        static_cast<size_t>(kOutGdpFirstSlot) * kGdpSFloats;
      auto* out_c_ptr = reinterpret_cast<float*>(sl.gdp_conv.host_ptr) +
                        static_cast<size_t>(kOutGdpFirstSlot) * kGdpConvFloats;
      std::memcpy(out_s_ptr, pre_z3_gdp[zi].s.data(), out_s_n * sizeof(float));
      std::memcpy(out_c_ptr, pre_z3_gdp[zi].c.data(), out_c_n * sizeof(float));
      std::memcpy(d_opt_ids_dev_.host_ptr, opts.data(), n_opts * sizeof(int32_t));

      if (ps.tok_len > 1u) {
        const uint64_t prefix_va =
            d_state_.gpu_addr + static_cast<size_t>(ps.tok_off) * D * sizeof(float);
        for (int32_t l = 38; l < 52; ++l) {
          if (!run_layer_gpu(sl, l, 0, out_cidx, ps.tok_len - 1u, ps.start_pos, prefix_va,
                             nullptr, 1.0, err, l > 38, (l < 51) ? (l + 1) : -1, false,
                             /*allow_wy32=*/false)) {
            return false;
          }
        }
      }
      const uint32_t last_pos = ps.start_pos + ps.tok_len - 1u;
      const uint64_t s3_va =
          d_batch_s3_dev_.gpu_addr + static_cast<size_t>(ps.final_rank) * D * sizeof(float);
      if (!enqueue_kernel(k_copy_f32_, (D + 1023u) / 1024u, 1u, 1u, 256u, 1u, 1u, err,
                          MetalPtr{s3_va}, MetalPtr{d_z3_hidden_.gpu_addr}, D)) {
        return false;
      }
      for (int32_t l = 38; l < 52; ++l) {
        if (!run_layer_gpu(sl, l, 0, out_cidx, 1u, last_pos, d_z3_hidden_.gpu_addr,
                           nullptr, 1.0, err, l > 38, (l < 51) ? (l + 1) : -1, false)) {
          return false;
        }
      }
      if (!enqueue_kernel(k_rmsnorm_, 1u, 1u, 1u, 256u, 1u, 1u, err,
                          MetalPtr{d_z3_hidden_.gpu_addr}, MetalPtr{norm_f_.gpu_addr},
                          MetalPtr{d_z3_hidden_.gpu_addr}, 1u, D, eps) ||
          !launch_option_logits(d_z3_hidden_.gpu_addr, n_opts,
                                d_z3_opt_logits_dev_.gpu_addr,
                                d_z3_full_logits_dev_.gpu_addr, err)) {
        return false;
      }
      if (!enqueue_kernel(k_copy_f32_, (out_s_n + 1023u) / 1024u, 1u, 1u, 256u, 1u, 1u, err,
                          MetalPtr{d_z3_gdp_s_post_.gpu_addr}, MetalPtr{out_s_va}, out_s_n) ||
          !enqueue_kernel(k_copy_f32_, (out_c_n + 1023u) / 1024u, 1u, 1u, 256u, 1u, 1u, err,
                          MetalPtr{d_z3_gdp_conv_post_.gpu_addr}, MetalPtr{out_c_va}, out_c_n) ||
          !copy_z3_vattn14_kv_slice(sl, ps.start_pos, ps.tok_len, /*save=*/false, err) ||
          !flush_burst(true, err)) {
        return false;
      }
      auto& dst = z3_opts_out[ps.item_idx];
      dst.resize(n_opts);
      if (can_fast_gather_options()) {
        const auto* z3 = reinterpret_cast<const float*>(d_z3_opt_logits_dev_.host_ptr);
        for (uint32_t i = 0; i < n_opts; ++i) dst[i] = z3[i];
      } else {
        const auto* full = reinterpret_cast<const float*>(d_z3_full_logits_dev_.host_ptr);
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
  bool preunpack_i8_ = false;
  bool kprof_enabled_ = false;
  bool lora_1tg_ = false;
  bool m8_amx_ = true;
  bool q8_exact_gemm_ = true;
  bool wy32_enabled_ = true;
  uint32_t wy32_min_len_ = 2048u;
  uint32_t wy32_cap_chunks_ = 0u;
  uint32_t wy32_cap_slices_ = 0u;
  uint32_t wy32_total_chunks_ = 0u;
  catalyst_metal::PrebakedMetalSequence kprof_seq_{};
  catalyst_metal::MetalArgPacker kprof_packer_{};
  size_t max_batch_opts_ = 4096u;

  MmapSafetensorsDir primary_sf_;
  MmapSafetensorsDir fallback_sf_;
  std::unique_ptr<muse_exl3::MixAGgufFile> gguf_file_;

  enum class EmbedKind : uint8_t { None = 0, MmapBF16 = 1, MmapF32 = 2, GgufView = 3 };
  EmbedKind embed_kind_ = EmbedKind::None;
  const uint16_t* embed_bf16_ptr_ = nullptr;
  const float* embed_f32_ptr_ = nullptr;
  MmapRegion embed_f32_mmap_;
  muse_exl3::MixAGgufTensor embed_gguf_tv_{};

  std::unique_ptr<catalyst_metal::MetalDevice> dev_;
  catalyst_metal::MetalModule mod_{};
  std::unique_ptr<catalyst_metal::MetalBurstBuilder> burst_;

  // Kernel handles (all 46 Apple Silicon Metal 3.1 kernels from metal_dory2.metal)
  const catalyst_metal::MetalKernelInfo* k_copy_f32_ = nullptr;
  const catalyst_metal::MetalKernelInfo* k_zero_f32_ = nullptr;
  const catalyst_metal::MetalKernelInfo* k_gather_rows_f32_ = nullptr;
  const catalyst_metal::MetalKernelInfo* k_gemv_bf16_ = nullptr;
  const catalyst_metal::MetalKernelInfo* k_gemm_bf16_ = nullptr;
  const catalyst_metal::MetalKernelInfo* k_quant_x_q8_1_ = nullptr;
  const catalyst_metal::MetalKernelInfo* k_gemv_q8_0_soa_ = nullptr;
  const catalyst_metal::MetalKernelInfo* k_gemv_q8_0_soa_multi_ = nullptr;
  const catalyst_metal::MetalKernelInfo* k_gemm_q8_0_ = nullptr;
  const catalyst_metal::MetalKernelInfo* k_fitq2_prep_x_ = nullptr;
  const catalyst_metal::MetalKernelInfo* k_gemv_fitq2_t5p5_ = nullptr;
  const catalyst_metal::MetalKernelInfo* k_gemv_fitq2_t5p5_multi_ = nullptr;
  const catalyst_metal::MetalKernelInfo* k_gemm_fitq2_t5p5_m8_amx_ = nullptr;
  const catalyst_metal::MetalKernelInfo* k_gemv_fitq2_gen_ = nullptr;
  const catalyst_metal::MetalKernelInfo* k_gemm_fitq2_t5p5_ = nullptr;
  const catalyst_metal::MetalKernelInfo* k_gemm_fitq2_t5p5_m32_ = nullptr;
  const catalyst_metal::MetalKernelInfo* k_gemm_fitq2_gen_ = nullptr;
  const catalyst_metal::MetalKernelInfo* k_unpack_t5p5_i8_ = nullptr;
  const catalyst_metal::MetalKernelInfo* k_gemv_i8_ = nullptr;
  const catalyst_metal::MetalKernelInfo* k_gemv_i8_multi_ = nullptr;
  const catalyst_metal::MetalKernelInfo* k_gemm_i8_amx_ = nullptr;
  const catalyst_metal::MetalKernelInfo* k_gemm_i8_amx_m32_ = nullptr;
  const catalyst_metal::MetalKernelInfo* k_lm_head_exact_slice_bf16_ = nullptr;
  const catalyst_metal::MetalKernelInfo* k_lm_head_gather_bf16_ = nullptr;
  const catalyst_metal::MetalKernelInfo* k_lm_head_gather_bf16_packed_ = nullptr;
  const catalyst_metal::MetalKernelInfo* k_lm_head_exact_slice_q8_0_ = nullptr;
  const catalyst_metal::MetalKernelInfo* k_lm_head_gather_q8_0_ = nullptr;
  const catalyst_metal::MetalKernelInfo* k_lm_head_gather_q8_0_packed_ = nullptr;
  const catalyst_metal::MetalKernelInfo* k_rmsnorm_ = nullptr;
  const catalyst_metal::MetalKernelInfo* k_affine_mod_ = nullptr;
  const catalyst_metal::MetalKernelInfo* k_rmsnorm_affine_mod_ = nullptr;
  const catalyst_metal::MetalKernelInfo* k_rmsnorm_affine_mod_q8_ = nullptr;
  const catalyst_metal::MetalKernelInfo* k_add_rmsnorm_ = nullptr;
  const catalyst_metal::MetalKernelInfo* k_gated_residual_rmsnorm_affine_ = nullptr;
  const catalyst_metal::MetalKernelInfo* k_gated_residual_rmsnorm_affine_q8_ = nullptr;
  const catalyst_metal::MetalKernelInfo* k_adapter_scale_ = nullptr;
  const catalyst_metal::MetalKernelInfo* k_adapter_scale_up_bf16_ = nullptr;
  const catalyst_metal::MetalKernelInfo* k_gated_residual_ = nullptr;
  const catalyst_metal::MetalKernelInfo* k_add_ = nullptr;
  const catalyst_metal::MetalKernelInfo* k_relu2_ = nullptr;
  const catalyst_metal::MetalKernelInfo* k_gdp_conv1d_silu_ = nullptr;
  const catalyst_metal::MetalKernelInfo* k_gdp_conv1d_silu_packed_ = nullptr;
  const catalyst_metal::MetalKernelInfo* k_gdp_qk_norm_ = nullptr;
  const catalyst_metal::MetalKernelInfo* k_gdp_scalars_ = nullptr;
  const catalyst_metal::MetalKernelInfo* k_gdp_scan_ = nullptr;
  const catalyst_metal::MetalKernelInfo* k_gdp_scan_packed_ = nullptr;
  const catalyst_metal::MetalKernelInfo* k_gdp_gated_rmsnorm_ = nullptr;
  const catalyst_metal::MetalKernelInfo* k_gdp_step_m1_fused_ = nullptr;
  const catalyst_metal::MetalKernelInfo* k_kv_append_fp16_ = nullptr;
  const catalyst_metal::MetalKernelInfo* k_kv_append_fp16_batched_ = nullptr;
  const catalyst_metal::MetalKernelInfo* k_kv_append_fp16_packed_ = nullptr;
  const catalyst_metal::MetalKernelInfo* k_gqa_attn_ = nullptr;
  const catalyst_metal::MetalKernelInfo* k_gqa_decode_fast_ = nullptr;
  const catalyst_metal::MetalKernelInfo* k_gqa_prefill_fa2_ = nullptr;
  const catalyst_metal::MetalKernelInfo* k_gqa_attn_batched_ = nullptr;
  const catalyst_metal::MetalKernelInfo* k_gqa_decode_packed_ = nullptr;
  const catalyst_metal::MetalKernelInfo* k_gqa_prefill_fa2_packed_ = nullptr;
  const catalyst_metal::MetalKernelInfo* k_kv_append_blendq_ = nullptr;
  const catalyst_metal::MetalKernelInfo* k_kv_append_blendq_batched_ = nullptr;
  const catalyst_metal::MetalKernelInfo* k_kv_append_blendq_packed_ = nullptr;
  const catalyst_metal::MetalKernelInfo* k_gqa_attn_blendq_ = nullptr;
  const catalyst_metal::MetalKernelInfo* k_gqa_decode_fast_blendq_ = nullptr;
  const catalyst_metal::MetalKernelInfo* k_gqa_prefill_fa2_blendq_ = nullptr;
  const catalyst_metal::MetalKernelInfo* k_gqa_attn_batched_blendq_ = nullptr;
  const catalyst_metal::MetalKernelInfo* k_gqa_decode_packed_blendq_ = nullptr;
  const catalyst_metal::MetalKernelInfo* k_gqa_prefill_fa2_packed_blendq_ = nullptr;
  const catalyst_metal::MetalKernelInfo* k_seam_entry_ = nullptr;
  const catalyst_metal::MetalKernelInfo* k_state_update_exit_ = nullptr;
  const catalyst_metal::MetalKernelInfo* k_argmax_ = nullptr;
  const catalyst_metal::MetalKernelInfo* k_gram_diag_ = nullptr;
  const catalyst_metal::MetalKernelInfo* k_gram_blk128_ = nullptr;
  const catalyst_metal::MetalKernelInfo* k_cond_lora256_mr8_ = nullptr;
  const catalyst_metal::MetalKernelInfo* k_cond_lora256_q8_mr8_ = nullptr;
  const catalyst_metal::MetalKernelInfo* k_cond_lora_down_scale_q8_m1_ = nullptr;
  const catalyst_metal::MetalKernelInfo* k_cond_lora_up_add_q8_m1_ = nullptr;
  const catalyst_metal::MetalKernelInfo* k_cond_lora_down_scale_q8_mr8_ = nullptr;
  const catalyst_metal::MetalKernelInfo* k_cond_lora_up_add_q8_mr8_ = nullptr;
  const catalyst_metal::MetalKernelInfo* k_adapter_scale_quant_q8_1_ = nullptr;
  const catalyst_metal::MetalKernelInfo* k_gemv_i8_quad_ = nullptr;
  const catalyst_metal::MetalKernelInfo* k_gemv_i8_mr8_quad_ = nullptr;
  const catalyst_metal::MetalKernelInfo* k_gemm_i8_m8_amx_quad_ = nullptr;
  const catalyst_metal::MetalKernelInfo* k_gemv_fitq2_t5p5_quad_ = nullptr;
  const catalyst_metal::MetalKernelInfo* k_gemm_fitq2_t5p5_m8_amx_quad_ = nullptr;
  const catalyst_metal::MetalKernelInfo* k_gemv_fitq2_t5p5_multi_quad_ = nullptr;
  const catalyst_metal::MetalKernelInfo* k_gemv_q8_0_quad_ = nullptr;
  const catalyst_metal::MetalKernelInfo* k_gemv_q8_0_mr8_quad_ = nullptr;
  const catalyst_metal::MetalKernelInfo* k_gemm_q8_0_m8_amx_quad_ = nullptr;
  const catalyst_metal::MetalKernelInfo* k_gemv_bf16_mr8_pair_ = nullptr;
  const catalyst_metal::MetalKernelInfo* k_gemm_q8_0_bk32_ = nullptr;
  const catalyst_metal::MetalKernelInfo* k_gemm_q8_0_amx_h8_ = nullptr;
  const catalyst_metal::MetalKernelInfo* k_relu2_fitq2_prep_x_ = nullptr;
  const catalyst_metal::MetalKernelInfo* k_relu2_quant_x_q8_1_ = nullptr;
  const catalyst_metal::MetalKernelInfo* k_gdp_qk_conv_norm_ = nullptr;
  const catalyst_metal::MetalKernelInfo* k_gdp_vconv_scan_fused_ = nullptr;
  const catalyst_metal::MetalKernelInfo* k_gdp_gated_rmsnorm_q8_ = nullptr;
  const catalyst_metal::MetalKernelInfo* k_gdp_wy32_gram_kh8_ = nullptr;
  const catalyst_metal::MetalKernelInfo* k_gdp_wy32_solve_ = nullptr;
  const catalyst_metal::MetalKernelInfo* k_gdp_wy32_prop_packed_ = nullptr;

  std::vector<int32_t> local_gdp_idx_;
  std::vector<int32_t> local_attn_idx_;
  std::vector<std::vector<float>> cond_vecs_;

  // Device weights (zero-copy UMA)
  std::vector<LayerDeviceWeights> layers_;
  MetalDeviceMatrix lm_head_;
  MetalDeviceMatrix state_update_proj_w_;
  catalyst_metal::MetalUmaAlloc state_update_proj_b_{};
  catalyst_metal::MetalUmaAlloc state_update_base_alpha_{};
  catalyst_metal::MetalUmaAlloc seam_entry_norm_{};
  catalyst_metal::MetalUmaAlloc seam_entry_gamma_{};
  catalyst_metal::MetalUmaAlloc seam_entry_beta_{};
  catalyst_metal::MetalUmaAlloc seam_input_mix_{};
  catalyst_metal::MetalUmaAlloc seam_exit_gate_{};
  catalyst_metal::MetalUmaAlloc norm_f_{};

  // Per-slot state, elastic paged KV pool & causal snapshots
  std::vector<SlotState> slots_;
  Dory2KvPagePool kv_pool_{};
  catalyst_metal::MetalUmaAlloc k_pool_{};
  catalyst_metal::MetalUmaAlloc v_pool_{};
  catalyst_metal::MetalUmaAlloc d_page_table_{};
  std::unordered_map<std::string, SlotSnapshot> snapshots_;

  // Shared zero-copy UMA execution scratch
  catalyst_metal::MetalUmaAlloc d_hidden_{};
  catalyst_metal::MetalUmaAlloc d_h_in_{};
  catalyst_metal::MetalUmaAlloc d_state_{};
  catalyst_metal::MetalUmaAlloc d_loop_input_{};
  catalyst_metal::MetalUmaAlloc d_normed_{};
  catalyst_metal::MetalUmaAlloc d_x_hat_{};
  catalyst_metal::MetalUmaAlloc d_adapter_{};
  catalyst_metal::MetalUmaAlloc d_helix_mid_{};
  catalyst_metal::MetalUmaAlloc d_mixer_out_{};
  catalyst_metal::MetalUmaAlloc d_mlp_buf_{};
  catalyst_metal::MetalUmaAlloc d_conv_raw_{};
  catalyst_metal::MetalUmaAlloc d_conv_out_{};
  catalyst_metal::MetalUmaAlloc d_q_norm_{};
  catalyst_metal::MetalUmaAlloc d_k_norm_{};
  catalyst_metal::MetalUmaAlloc d_a_raw_{};
  catalyst_metal::MetalUmaAlloc d_b_raw_{};
  catalyst_metal::MetalUmaAlloc d_decay_{};
  catalyst_metal::MetalUmaAlloc d_beta_{};
  catalyst_metal::MetalUmaAlloc d_z_buf_{};
  catalyst_metal::MetalUmaAlloc d_readout_{};
  catalyst_metal::MetalUmaAlloc d_q_attn_{};
  catalyst_metal::MetalUmaAlloc d_k_attn_{};
  catalyst_metal::MetalUmaAlloc d_v_attn_{};
  catalyst_metal::MetalUmaAlloc d_attn_out_{};
  catalyst_metal::MetalUmaAlloc d_q8_x_qs_{};
  catalyst_metal::MetalUmaAlloc d_q8_x_d_{};
  catalyst_metal::MetalUmaAlloc d_fitq2_xq8_{};
  catalyst_metal::MetalUmaAlloc d_fitq2_xds_{};
  catalyst_metal::MetalUmaAlloc d_t5p5_w_i8_{};
  catalyst_metal::MetalUmaAlloc d_logits_dev_{};
  catalyst_metal::MetalUmaAlloc d_argmax_dev_{};
  catalyst_metal::MetalUmaAlloc d_gram_diag_dev_{};
  catalyst_metal::MetalUmaAlloc d_gram_blk128_dev_{};
  catalyst_metal::MetalUmaAlloc d_s3_dev_{};
  catalyst_metal::MetalUmaAlloc d_s4_dev_{};
  catalyst_metal::MetalUmaAlloc d_l37_dev_{};
  catalyst_metal::MetalUmaAlloc d_z3_hidden_{};
  catalyst_metal::MetalUmaAlloc d_z3_gdp_s_{};
  catalyst_metal::MetalUmaAlloc d_z3_gdp_conv_{};
  catalyst_metal::MetalUmaAlloc d_z3_gdp_s_post_{};
  catalyst_metal::MetalUmaAlloc d_z3_gdp_conv_post_{};
  catalyst_metal::MetalUmaAlloc d_z3_kv_k_post_{};
  catalyst_metal::MetalUmaAlloc d_z3_kv_v_post_{};
  catalyst_metal::MetalUmaAlloc d_opt_ids_dev_{};
  catalyst_metal::MetalUmaAlloc d_opt_row_ids_dev_{};
  catalyst_metal::MetalUmaAlloc d_z4_opt_logits_dev_{};
  catalyst_metal::MetalUmaAlloc d_z3_opt_logits_dev_{};
  catalyst_metal::MetalUmaAlloc d_z3_full_logits_dev_{};
  catalyst_metal::MetalUmaAlloc d_slot_gdp_s_ptrs_dev_{};
  catalyst_metal::MetalUmaAlloc d_slot_gdp_conv_ptrs_dev_{};
  catalyst_metal::MetalUmaAlloc d_slot_kv_k_ptrs_dev_{};
  catalyst_metal::MetalUmaAlloc d_slot_kv_v_ptrs_dev_{};
  catalyst_metal::MetalUmaAlloc d_batch_slots_dev_{};
  catalyst_metal::MetalUmaAlloc d_batch_pos_dev_{};
  catalyst_metal::MetalUmaAlloc d_batch_row_idx_dev_{};
  catalyst_metal::MetalUmaAlloc d_packed_slices_dev_{};
  catalyst_metal::MetalUmaAlloc d_batch_s3_dev_{};
  catalyst_metal::MetalUmaAlloc d_batch_s4_dev_{};
  catalyst_metal::MetalUmaAlloc d_batch_h_final_dev_{};
  catalyst_metal::MetalUmaAlloc d_batch_logits_dev_{};
  catalyst_metal::MetalUmaAlloc d_gdp_qk_small_{};
  catalyst_metal::MetalUmaAlloc d_wy32_tasks_{};
  catalyst_metal::MetalUmaAlloc d_wy32_slice_base_{};
  catalyst_metal::MetalUmaAlloc d_wy32_kk_{};
  catalyst_metal::MetalUmaAlloc d_wy32_qk_{};
  catalyst_metal::MetalUmaAlloc d_wy32_u_{};
  catalyst_metal::MetalUmaAlloc d_wy32_w_{};
  catalyst_metal::MetalUmaAlloc d_spec_h_in_{};
  catalyst_metal::MetalUmaAlloc d_spec_in_gdp_s_{};
  catalyst_metal::MetalUmaAlloc d_spec_in_gdp_conv_{};
  catalyst_metal::MetalUmaAlloc d_spec_rec_out_gdp_s_{};
  catalyst_metal::MetalUmaAlloc d_spec_rec_out_gdp_conv_{};
  bool elr_reuse_enabled_ = true;
  bool spec_active_ = false;
  int32_t spec_slot_ = -1;
  int32_t spec_base_pos_ = 0;
  int32_t spec_draft_loops_ = 1;
  uint32_t spec_len_ = 0u;
  uint32_t spec_in_cursor_ = 0u;
  std::array<int32_t, 16> spec_tokens_{};

  size_t vram_allocated_bytes_ = 0;
  size_t weights_vram_bytes_ = 0;
  size_t kv_vram_bytes_ = 0;
  size_t gdp_vram_bytes_ = 0;
  size_t scratch_vram_bytes_ = 0;
  size_t layer_k_bytes_ = 0;
  size_t layer_v_bytes_ = 0;
  Dory2BiweaveMultimodal biweave_mm_{};
};

}  // namespace kps::keel::dory2
