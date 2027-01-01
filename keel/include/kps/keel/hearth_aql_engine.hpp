// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// KPS Keel — Clean-Room Catalyst-AQL Hearth (`gpt-oss-120b`) Engine.
//
// Concrete implementation of `kps::keel::HearthAqlBackend`:
//   - Direct /dev/kfd user-mode AQL execution (`ANNUL_HAS_CATALYST_AQL=1`) with
//     offline-compiled zero-spill `gfx1151` HSACO, single-doorbell bursts,
//     pre-baked AQL ring cache for decode/verify shapes, 2 MiB-aligned weight slabs,
//     and huge shared paged Global KV pool (FP16 / TQ8 / TQ4) + wrap-safe SWA-128 ring.
//   - Full C++20 host reference path when `ANNUL_HAS_CATALYST_AQL` is not enabled
//     (enables bit-exact ASan+UBSan unit testing on macOS/Linux without GPU).
//
// Zero borrowed runtime, zero llama.cpp, zero ggml, zero Vulkan, zero ROCm/HIP/HSA.

#pragma once

#include "kps/keel/biweave_audio_adapter.hpp"
#include "kps/keel/biweave_modality_bank.hpp"
#include "kps/keel/biweave_vision_adapter.hpp"
#include "kps/keel/e8_lattice_quant.hpp"
#include "kps/keel/hearth_aql_backend.hpp"
#include "kps/keel/hearth_aql_kernels.hpp"
#include "kps/keel/hearth_gguf_loader.hpp"
#include "kps/keel/turboquant_kv.hpp"

#if defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL
#include "kps/keel/catalyst_aql_runtime.hpp"
#include "kps/keel/catalyst_kv_bands.hpp"
#if defined(__linux__)
#include <sys/mman.h>
#endif
#define KPS_HEARTH_HAS_GPU 1
#elif defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL
#include "kps/keel/catalyst_metal_kv.hpp"
#include "kps/keel/catalyst_metal_runtime.hpp"
#define KPS_HEARTH_HAS_GPU 1
#else
#define KPS_HEARTH_HAS_GPU 0
#endif

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <functional>
#include <memory>
#include <numeric>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

namespace kps::keel {

namespace hearth_detail {

inline constexpr double kTwoPi = 6.283185307179586476925286766559;

// Compute exact gpt-oss YaRN inverse frequencies (32 pairs for head_dim=64) and mscale.
inline void compute_hearth_yarn_table(
    const HearthArchConfig& arch,
    std::array<float, 32>& inv_freq_out,
    float& mscale_out) noexcept {
  const double hd = static_cast<double>(arch.head_dim);
  const double base = static_cast<double>(arch.rope_freq_base);
  const double log_base = std::log(base);
  const double s = static_cast<double>(arch.yarn_scale_factor);
  const double orig = static_cast<double>(arch.yarn_orig_ctx);

  auto corr_dim = [&](double beta) -> double {
    return hd * std::log(orig / (beta * kTwoPi)) / (2.0 * log_base);
  };
  const double low = std::max(0.0, std::floor(corr_dim(static_cast<double>(arch.yarn_beta_fast))));
  const double high = std::min(hd / 2.0 - 1.0, std::ceil(corr_dim(static_cast<double>(arch.yarn_beta_slow))));
  const double span = std::max(high - low, 1e-3);

  for (int32_t i = 0; i < 32; ++i) {
    const double theta_extrap = std::exp(-2.0 * static_cast<double>(i) * log_base / hd);
    const double theta_interp = theta_extrap / s;
    const double r = std::clamp((static_cast<double>(i) - low) / span, 0.0, 1.0);
    const double extrap_w = 1.0 - r;
    const double theta = theta_interp + (theta_extrap - theta_interp) * extrap_w;
    inv_freq_out[static_cast<size_t>(i)] = static_cast<float>(theta);
  }
  mscale_out = arch.yarn_apply_mscale
                   ? static_cast<float>(1.0 + 0.1 * std::log(std::max(1.0, s)))
                   : 1.0f;
}

inline size_t align_up(size_t v, size_t a) noexcept {
  return (v + (a - 1u)) & ~(a - 1u);
}

inline float host_mxfp4_half_scale(uint8_t e) noexcept {
  const uint32_t bits = (e < 2u) ? (0x00200000u << e) : (static_cast<uint32_t>(e - 1u) << 23u);
  float r = 0.0f;
  std::memcpy(&r, &bits, 4);
  return r;
}

inline float host_mxfp4_val(uint8_t nib) noexcept {
  static constexpr int8_t kLut[16] = {
      0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};
  return static_cast<float>(kLut[nib & 0x0fu]);
}

inline float host_swiglu(float g, float u, float alpha, float limit) noexcept {
  g = std::min(g, limit);
  u = std::clamp(u, -limit, limit);
  return (g / (1.0f + std::exp(-alpha * g))) * (u + 1.0f);
}

}  // namespace hearth_detail

class HearthAqlEngine final : public HearthAqlBackend {
 public:
  HearthAqlEngine() = default;
  ~HearthAqlEngine() override { shutdown(); }

  HearthAqlEngine(const HearthAqlEngine&) = delete;
  HearthAqlEngine& operator=(const HearthAqlEngine&) = delete;

  // Toggle YaRN mscale at runtime (e.g., for parity verification against live oracle).
  void set_yarn_apply_mscale(bool enable) {
    arch_.yarn_apply_mscale = enable;
    hearth_detail::compute_hearth_yarn_table(arch_, yarn_inv_freq_, yarn_mscale_);
#if KPS_HEARTH_HAS_GPU
    if (buf_cpu(yarn_freq_buf_)) {
      std::memcpy(buf_cpu(yarn_freq_buf_), yarn_inv_freq_.data(), sizeof(yarn_inv_freq_));
    }
    invalidate_rings();
#endif
  }

  bool init(const HearthInitOptions& options, std::string& err) override {
    shutdown();
    if (options.max_slots <= 0 || options.max_slots > kHearthMaxSlots) {
      err = "HearthInitOptions::max_slots must be in 1..64";
      return false;
    }
    if (options.max_ctx_per_slot <= 0 || options.kv_page_tokens <= 0 ||
        (options.kv_page_tokens % 16) != 0) {
      err = "HearthInitOptions invalid max_ctx_per_slot or kv_page_tokens";
      return false;
    }
    opts_ = options;
#if !KPS_HEARTH_HAS_GPU
    if (opts_.elastic_global_kv) {
      err = "elastic global KV requires Catalyst AQL or Catalyst Metal";
      return false;
    }
#endif
    max_pages_per_slot_ = (opts_.max_ctx_per_slot + opts_.kv_page_tokens - 1) / opts_.kv_page_tokens;

#if defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL
    catalyst::KfdRuntimeConfig rcfg{};
    if (opts_.elastic_global_kv) rcfg.host_reserve_bytes = 8ull << 30;
    rcfg.device_ordinal = static_cast<uint32_t>(std::max(0, opts_.device_ordinal));
    rcfg.queue_ring_packets = 2048u;
    rcfg.max_wait_total_ms = 60000u;
    rcfg.prefer_noncoherent_apu = true;  // Verified bit-exact on gfx1151 (+6.5% C=1, +26% C=8, +41% 4k prefill, +18.5% C=28)
    kfd_ = std::make_unique<catalyst::KfdRuntime>(rcfg);
    if (!kfd_->init(err)) {
      kfd_.reset();
      return false;
    }
    const auto& node = kfd_->node();
    dev_info_.device_ordinal = opts_.device_ordinal;
    dev_info_.gcn_arch_name = node.gcn_arch_name();
    dev_info_.compute_units = static_cast<int32_t>(node.compute_units());
    dev_info_.wavefront_size = static_cast<int32_t>(node.wave_front_size);
    dev_info_.is_uma = true;
    dev_info_.total_vram_bytes = node.local_mem_size;
    dev_info_.free_vram_bytes = catalyst::read_linux_mem_available_bytes();

    if (opts_.catalyst_hsaco_path.empty()) {
      err = "HearthInitOptions::catalyst_hsaco_path is required for Catalyst-AQL";
      shutdown();
      return false;
    }
    if (!kfd_->load_hsaco_file(opts_.catalyst_hsaco_path, hsaco_, err)) {
      shutdown();
      return false;
    }
    if (!resolve_kernels(err)) {
      shutdown();
      return false;
    }
#elif defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL
    if (!metal_dev_.init(opts_.device_ordinal, err)) {
      shutdown();
      return false;
    }
    dev_info_.device_ordinal = opts_.device_ordinal;
    dev_info_.gcn_arch_name = metal_dev_.arch_name();
    dev_info_.compute_units = metal_dev_.compute_units();
    dev_info_.wavefront_size = static_cast<int32_t>(metal_dev_.simd_width());
    dev_info_.is_uma = metal_dev_.has_unified_memory();
    dev_info_.total_vram_bytes = metal_dev_.recommended_max_working_set_bytes();
    dev_info_.free_vram_bytes = metal_dev_.recommended_max_working_set_bytes();

    bool mod_ok = false;
    if (!opts_.catalyst_hsaco_path.empty() &&
        opts_.catalyst_hsaco_path.size() >= 9u &&
        opts_.catalyst_hsaco_path.substr(opts_.catalyst_hsaco_path.size() - 9u) == ".metallib") {
      mod_ok = metal_mod_.load_metallib_file(metal_dev_, opts_.catalyst_hsaco_path, err);
    } else {
      mod_ok = metal_mod_.load_default_directory(metal_dev_, err, opts_.catalyst_hsaco_path);
    }
    if (!mod_ok || !resolve_kernels(err)) {
      shutdown();
      return false;
    }
#else
    dev_info_.device_ordinal = opts_.device_ordinal;
    dev_info_.gcn_arch_name = "host-ref";
    dev_info_.compute_units = 1;
    dev_info_.wavefront_size = 32;
    dev_info_.is_uma = true;
#endif

    slots_.assign(static_cast<size_t>(opts_.max_slots), SlotBook{});
    initialized_ = true;
    return true;
  }

  bool load_model(std::string_view gguf_path, std::string& err) override {
    if (!initialized_) {
      err = "HearthAqlEngine::init must be called before load_model";
      return false;
    }
    try {
      auto bundle = HearthGgufBundle::open(std::string(gguf_path));
      auto loras = HearthLoraSet::load(opts_.lora_adapters);
      std::vector<HearthLoraSet> dyn_loras;
      dyn_loras.reserve(opts_.dynamic_loras.size());
      for (const auto& dspec : opts_.dynamic_loras) {
        dyn_loras.push_back(HearthLoraSet::load({HearthLoraSpec{dspec.path, dspec.scale}}));
      }
      std::optional<HearthLoopSidecar> loop_sc;
      if (!opts_.loop_sidecar_path.empty()) {
        const auto peek_arch = bundle.bind_weights().arch;
        loop_sc = HearthLoopSidecar::from_file(opts_.loop_sidecar_path, peek_arch);
      }
      return load_from_bundle(std::move(bundle), loras, dyn_loras, loop_sc ? &*loop_sc : nullptr, err);
    } catch (const std::exception& ex) {
      err = std::string("Hearth load_model failed: ") + ex.what();
      return false;
    }
  }

  // Load directly from in-memory shard buffers (for host ASan+UBSan unit tests).
  bool load_model_from_memory(
      std::vector<std::span<const uint8_t>> shards,
      std::string& err,
      const std::vector<std::pair<std::span<const uint8_t>, float>>& memory_loras = {},
      const std::vector<uint8_t>* memory_loop_sidecar = nullptr,
      const std::vector<std::pair<std::span<const uint8_t>, float>>& memory_dynamic_loras = {}) {
    if (!initialized_) {
      err = "HearthAqlEngine::init must be called before load_model_from_memory";
      return false;
    }
    try {
      auto bundle = HearthGgufBundle::from_memory_shards(std::move(shards));
      auto loras = memory_loras.empty() ? HearthLoraSet::load(opts_.lora_adapters)
                                        : HearthLoraSet::from_memory(memory_loras);
      std::vector<HearthLoraSet> dyn_loras;
      if (!memory_dynamic_loras.empty()) {
        dyn_loras.reserve(memory_dynamic_loras.size());
        for (const auto& ml : memory_dynamic_loras) {
          dyn_loras.push_back(HearthLoraSet::from_memory({ml}));
        }
      } else {
        dyn_loras.reserve(opts_.dynamic_loras.size());
        for (const auto& dspec : opts_.dynamic_loras) {
          dyn_loras.push_back(HearthLoraSet::load({HearthLoraSpec{dspec.path, dspec.scale}}));
        }
      }
      std::optional<HearthLoopSidecar> loop_sc;
      if (memory_loop_sidecar && !memory_loop_sidecar->empty()) {
        const auto peek_arch = bundle.bind_weights().arch;
        loop_sc = HearthLoopSidecar::from_memory(*memory_loop_sidecar, peek_arch);
      } else if (!opts_.loop_sidecar_path.empty()) {
        const auto peek_arch = bundle.bind_weights().arch;
        loop_sc = HearthLoopSidecar::from_file(opts_.loop_sidecar_path, peek_arch);
      }
      return load_from_bundle(std::move(bundle), loras, dyn_loras, loop_sc ? &*loop_sc : nullptr, err);
    } catch (const std::exception& ex) {
      err = std::string("Hearth load_model_from_memory failed: ") + ex.what();
      return false;
    }
  }

  void shutdown() noexcept override {
    invalidate_rings();
#if defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL
    if (kfd_) {
      for (auto& b : weight_slabs_) kfd_->free_buffer(b);
      weight_slabs_.clear();
      kfd_->free_buffer(loop_weights_buf_);
      dev_loop_layers_.clear();
      kfd_->free_buffer(dyn_lora_buf_);
      dev_dyn_loras_.clear();
      kfd_->free_buffer(yarn_freq_buf_);
      kfd_->free_buffer(swa_k_buf_);
      kfd_->free_buffer(swa_v_buf_);
      kv_scale_bands_.shutdown();
      kv_bands_.shutdown();
      scales_banded_ = false;
      kfd_->free_buffer(glob_k_buf_);
      kfd_->free_buffer(glob_v_buf_);
      kfd_->free_buffer(glob_k_sc_buf_);
      kfd_->free_buffer(glob_v_sc_buf_);
      kfd_->free_buffer(page_table_buf_);
      kfd_->free_buffer(scratch_buf_);
      kfd_->free_buffer(kernarg_ring_buf_);
      kfd_->free_buffer(logits_buf_);
      kfd_->free_buffer(vis_scatter_buf_);
      kfd_->free_buffer(vis_scatter_rows_buf_);
      vis_scatter_n_ = 0;
      kfd_->unload_hsaco(hsaco_);
      kfd_->shutdown();
      kfd_.reset();
    }
#elif defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL
    if (metal_dev_.is_initialized()) {
      for (auto& b : weight_slabs_) metal_dev_.free_shared(b);
      weight_slabs_.clear();
      metal_dev_.free_shared(loop_weights_buf_);
      dev_loop_layers_.clear();
      metal_dev_.free_shared(dyn_lora_buf_);
      dev_dyn_loras_.clear();
      metal_dev_.free_shared(yarn_freq_buf_);
      metal_dev_.free_shared(swa_k_buf_);
      metal_dev_.free_shared(swa_v_buf_);
      if (opts_.elastic_global_kv) {
        metal_kv_scale_pool_.shutdown();
        metal_kv_pool_.shutdown();
        glob_k_buf_ = {};
        glob_v_buf_ = {};
        glob_k_sc_buf_ = {};
        glob_v_sc_buf_ = {};
      } else {
        metal_dev_.free_shared(glob_k_buf_);
        metal_dev_.free_shared(glob_v_buf_);
        metal_dev_.free_shared(glob_k_sc_buf_);
        metal_dev_.free_shared(glob_v_sc_buf_);
      }
      scales_banded_ = false;
      metal_dev_.free_shared(page_table_buf_);
      metal_dev_.free_shared(scratch_buf_);
      metal_dev_.free_shared(logits_buf_);
      metal_dev_.free_shared(vis_scatter_buf_);
      metal_dev_.free_shared(vis_scatter_rows_buf_);
      vis_scatter_n_ = 0;
      metal_mod_.unload();
      metal_dev_.shutdown();
    }
#endif
    host_bundle_.reset();
    host_weights_ = {};
    host_merged_tensors_.clear();
    host_dyn_loras_.clear();
    biweave_embed_overrides_.clear();
    num_dyn_loras_ = 0;
    max_dyn_lora_rank_ = 0;
    loop_sidecar_ = {};
    loop_active_ = false;
    loop_passes_ = 1;
    visits_.clear();
    n_swa_kv_slots_ = 0;
    n_glob_kv_slots_ = 0;
    host_swa_k_.clear();
    host_swa_v_.clear();
    host_glob_k_.clear();
    host_glob_v_.clear();
    host_glob_k_sc_.clear();
    host_glob_v_sc_.clear();
    host_page_table_.clear();
    host_logits_.clear();
    free_pages_.clear();
    slots_.clear();
    model_loaded_ = false;
    initialized_ = false;
  }

  [[nodiscard]] const HearthArchConfig& arch() const noexcept override { return arch_; }
  [[nodiscard]] const HearthDeviceInfo& device_info() const noexcept override { return dev_info_; }

  [[nodiscard]] HearthKvPoolStats kv_pool_stats() const noexcept override {
    HearthKvPoolStats st{};
    st.total_pages = total_global_pages_;
    st.free_pages = static_cast<uint32_t>(free_pages_.size());
    st.active_pages = (total_global_pages_ >= st.free_pages) ? (total_global_pages_ - st.free_pages) : 0u;
    st.page_tokens = opts_.kv_page_tokens;
    st.total_token_capacity = static_cast<int64_t>(total_global_pages_) * opts_.kv_page_tokens;
    int64_t active_toks = 0;
    for (const auto& s : slots_) {
      if (s.state.allocated) active_toks += s.state.seq_len;
    }
    st.active_tokens = active_toks;
    st.global_kv_bytes = global_kv_bytes_;
    st.backed_global_kv_bytes = global_kv_bytes_;
    st.elastic_global_kv = opts_.elastic_global_kv;
#if defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL
    if (opts_.elastic_global_kv) {
      st.backed_global_kv_bytes =
          kv_bands_.resident_bytes() +
          (scales_banded_ ? kv_scale_bands_.resident_bytes()
                          : (glob_k_sc_buf_.size + glob_v_sc_buf_.size));
    }
#elif defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL
    if (opts_.elastic_global_kv) {
      st.backed_global_kv_bytes =
          metal_kv_pool_.resident_bytes() +
          (scales_banded_ ? metal_kv_scale_pool_.resident_bytes()
                          : (glob_k_sc_buf_.size + glob_v_sc_buf_.size));
    }
#endif
    st.swa_kv_bytes = swa_kv_bytes_;
    st.global_kv_quant = opts_.global_kv_quant;
    return st;
  }

  bool alloc_slot(int32_t slot, int32_t max_ctx, uint64_t scope_id, std::string& err) override {
    if (!model_loaded_) {
      err = "Hearth model not loaded";
      return false;
    }
    if (slot < 0 || slot >= opts_.max_slots) {
      err = "slot index out of range";
      return false;
    }
    auto& sb = slots_[static_cast<size_t>(slot)];
    if (sb.state.allocated) {
      err = "slot already allocated";
      return false;
    }
    if (max_ctx <= 0 || max_ctx > opts_.max_ctx_per_slot) {
      max_ctx = opts_.max_ctx_per_slot;
    }
    if (opts_.elastic_global_kv) sb.pages.reserve(static_cast<size_t>(max_pages_per_slot_));
    sb.state = {};
    sb.state.allocated = true;
    sb.state.scope_id = scope_id;
    sb.state.seq_len = 0;
    sb.state.max_ctx = max_ctx;
    sb.state.kv_generation = ++kv_gen_counter_;
    sb.pages.clear();
    clear_slot_page_table(slot);
    return true;
  }

  bool reset_slot(int32_t slot, uint64_t new_scope_id, std::string& err) override {
    if (slot < 0 || slot >= opts_.max_slots) {
      err = "slot index out of range";
      return false;
    }
    auto& sb = slots_[static_cast<size_t>(slot)];
    if (!sb.state.allocated) {
      err = "slot is not allocated";
      return false;
    }
    release_slot_pages(slot, 0);
    sb.state.scope_id = new_scope_id;
    sb.state.seq_len = 0;
    sb.state.swa = {};
    sb.state.kv_generation = ++kv_gen_counter_;
    sb.state.kv_pages_resident = 0;
    return true;
  }

  void free_slot(int32_t slot) noexcept override {
    if (slot < 0 || slot >= static_cast<int32_t>(slots_.size())) return;
    release_slot_pages(slot, 0);
    slots_[static_cast<size_t>(slot)].state = {};
  }

  // Biweave Modality Bank (Qwen4 ViT + Qwen3-ASR AuT + AST AudioSet) & zero-diff
  // post-embed_q8 multimodal row override API (ForOss120b H=2880, empirical gamma_init=1.750).
  [[nodiscard]] bool has_vision() const noexcept { return biweave_bank_.has_vision_primary(); }
  [[nodiscard]] bool has_biweave_vision() const noexcept override { return biweave_bank_.has_vision_primary(); }
  [[nodiscard]] bool has_biweave_audio() const noexcept override { return biweave_bank_.has_hearing_primary(); }
  [[nodiscard]] bool has_audio() const noexcept { return biweave_bank_.has_hearing_primary(); }
  [[nodiscard]] bool has_ast_tagger() const noexcept { return biweave_bank_.has_ast_tagger(); }
  [[nodiscard]] size_t vision_host_weights_bytes() const noexcept {
    return biweave_bank_.slot(biweave::ModalitySlotId::VisionPrimaryQwen4Vit).weights_bytes;
  }
  [[nodiscard]] size_t audio_host_weights_bytes() const noexcept {
    return biweave_bank_.slot(biweave::ModalitySlotId::HearingPrimaryQwen3Aut).weights_bytes;
  }
  [[nodiscard]] float vision_gamma_rms() const noexcept {
    return biweave_bank_.slot(biweave::ModalitySlotId::VisionPrimaryQwen4Vit).calibrated_gamma_rms;
  }
  [[nodiscard]] float audio_gamma_rms() const noexcept {
    return biweave_bank_.slot(biweave::ModalitySlotId::HearingPrimaryQwen3Aut).calibrated_gamma_rms;
  }
  [[nodiscard]] const biweave::BiweaveModalityBank& modality_bank() const noexcept {
    return biweave_bank_;
  }
  [[nodiscard]] biweave::BiweaveModalityBank& modality_bank() noexcept {
    return biweave_bank_;
  }
  [[nodiscard]] bool has_pending_embed_overrides() const noexcept {
    return biweave_embed_overrides_.active();
  }
  [[nodiscard]] size_t pending_embed_overrides_count() const noexcept {
    return biweave_embed_overrides_.count();
  }

  [[nodiscard]] biweave_gpu::BiweaveGpuOptions make_biweave_gpu_opts() const {
    biweave_gpu::BiweaveGpuOptions g{};
    g.require_gpu = false;
#if defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL
    g.backend = biweave_gpu::BiweaveGpuBackend::Aql;
    g.external_aql_runtime = kfd_.get();
    if (const char* env_hsaco = std::getenv("ANNUL_BIWEAVE_HSACO"); env_hsaco && *env_hsaco) {
      g.module_path = env_hsaco;
    } else {
      g.module_path = opts_.catalyst_hsaco_path;
    }
#elif defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL
    g.backend = biweave_gpu::BiweaveGpuBackend::Metal;
    if (const char* env_dir = std::getenv("ANNUL_CATALYST_METAL_DIR"); env_dir && *env_dir) {
      g.module_path = env_dir;
    } else if (!opts_.catalyst_hsaco_path.empty()) {
      std::error_code ec;
      const std::filesystem::path p(opts_.catalyst_hsaco_path);
      if (std::filesystem::is_directory(p, ec) && !ec) {
        g.module_path = p.string();
      } else if (p.has_parent_path()) {
        g.module_path = p.parent_path().string();
      }
    }
#else
    g.backend = biweave_gpu::BiweaveGpuBackend::Auto;
#endif
    return g;
  }

  // Enforces Trap #4 fail-closed radial guard for oss120b (LearnedGammaRmsNorm ~1.750).
  bool load_biweave_vision_model(
      const std::filesystem::path& trunk_path,
      const std::filesystem::path& projector_path,
      int32_t max_image_tokens,
      std::string& err) {
    const int32_t hid = (arch_.hidden > 0) ? arch_.hidden : 2880;
    const auto cfg = biweave_vision::BiweaveQwen4VisionConfig::ForOss120b(hid);
    return biweave_bank_.load_vision_primary(
        trunk_path, projector_path, cfg, max_image_tokens,
        biweave::RadialGammaGuard::ForOss120b(), err, make_biweave_gpu_opts());
  }

  bool encode_biweave_clips(
      std::span<const biweave_vision::PreprocessedBiweaveClip> clips,
      std::vector<float>& out_embeds_f32,
      std::string& err,
      std::string_view scope_id = {}) const override {
    out_embeds_f32.clear();
    if (!biweave_bank_.has_vision_primary()) {
      err = "HearthAqlEngine: Biweave vision model is not loaded";
      return false;
    }
    const size_t H = static_cast<size_t>(biweave_bank_.vision_primary().config().text_hidden_size);
    size_t total_toks = 0u;
    for (const auto& c : clips) {
      total_toks += static_cast<size_t>(std::max<int32_t>(0, c.num_merged_tokens));
    }
    out_embeds_f32.reserve(total_toks * H);
    std::vector<float> clip_emb;
    for (const auto& c : clips) {
      if (!biweave_bank_.encode_vision_clip_cached(
              c, scope_id, /*use_specialist=*/false, clip_emb, err)) {
        out_embeds_f32.clear();
        return false;
      }
      out_embeds_f32.insert(out_embeds_f32.end(), clip_emb.begin(), clip_emb.end());
    }
    return true;
  }

  // Enforces Trap #4 fail-closed radial guard for oss120b (LearnedGammaRmsNorm ~1.750).
  bool load_biweave_audio_model(
      const std::filesystem::path& trunk_path,
      const std::filesystem::path& projector_path,
      std::string& err) {
    const int32_t hid = (arch_.hidden > 0) ? arch_.hidden : 2880;
    const auto cfg = biweave_audio::BiweaveQwen3AudioConfig::ForOss120b(hid);
    return biweave_bank_.load_hearing_primary(
        trunk_path, projector_path, cfg,
        biweave::RadialGammaGuard::ForOss120b(), err, make_biweave_gpu_opts());
  }

  bool load_ast_audio_tagger(
      const std::filesystem::path& model_dir,
      std::string& err) {
    return biweave_bank_.load_ast_audio_tagger(model_dir, err, make_biweave_gpu_opts());
  }

  bool encode_biweave_audio(
      std::span<const float> pcm_16khz_f32,
      std::vector<float>& out_embeds_f32,
      int32_t& out_num_tokens,
      std::string& err,
      std::string_view scope_id = {}) const {
    if (!biweave_bank_.has_hearing_primary()) {
      err = "HearthAqlEngine: Biweave audio model is not loaded";
      out_num_tokens = 0;
      return false;
    }
    const auto sha = gemma4::compute_pcm_f32_content_sha256(pcm_16khz_f32, gemma4::kAudioSampleRate);
    return biweave_bank_.encode_audio_chunk_cached(
        pcm_16khz_f32, sha, scope_id, out_embeds_f32, out_num_tokens, err);
  }

  bool encode_biweave_audio_chunks(
      std::span<const std::vector<float>> chunks_16khz,
      std::vector<float>& out_embeds_f32,
      std::vector<int32_t>* out_chunk_tokens,
      std::string& err,
      std::string_view scope_id = {}) const override {
    out_embeds_f32.clear();
    if (out_chunk_tokens != nullptr) out_chunk_tokens->clear();
    if (!biweave_bank_.has_hearing_primary()) {
      err = "HearthAqlEngine: Biweave audio model is not loaded";
      return false;
    }
    std::vector<float> chunk_emb;
    for (const auto& pcm : chunks_16khz) {
      int32_t nt = 0;
      const auto sha = gemma4::compute_pcm_f32_content_sha256(pcm, gemma4::kAudioSampleRate);
      if (!biweave_bank_.encode_audio_chunk_cached(pcm, sha, scope_id, chunk_emb, nt, err)) {
        out_embeds_f32.clear();
        if (out_chunk_tokens != nullptr) out_chunk_tokens->clear();
        return false;
      }
      out_embeds_f32.insert(out_embeds_f32.end(), chunk_emb.begin(), chunk_emb.end());
      if (out_chunk_tokens != nullptr) out_chunk_tokens->push_back(nt);
    }
    return true;
  }

  // Stage coexisting vision + audio embed_overrides to be scattered directly over post-embed_q8
  // hidden rows on the next forward pass. Passing empty spans clears pending overrides
  // (guaranteed 0.0-ULP byte-identical stock text path).
  bool set_pending_embed_overrides(
      std::span<const float> vis_embeds_f32,
      std::span<const int32_t> vis_rows,
      std::span<const float> aud_embeds_f32,
      std::span<const int32_t> aud_rows,
      std::string& err) override {
    clear_pending_embed_overrides();
    if (!biweave_embed_overrides_.stage(
            vis_embeds_f32, vis_rows, aud_embeds_f32, aud_rows, arch_.hidden, err)) {
      return false;
    }
    if (!biweave_embed_overrides_.active()) return true;
#if KPS_HEARTH_HAS_GPU
#if defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL
    const bool gpu_active = (kfd_ != nullptr);
#elif defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL
    const bool gpu_active = metal_dev_.is_initialized();
#else
    const bool gpu_active = false;
#endif
    if (gpu_active) {
      if (k_.vis_scatter_rows_f32 == nullptr) {
        err = "HearthAqlEngine: GPU module missing k_hearth_scatter_rows_f32";
        clear_pending_embed_overrides();
        return false;
      }
      std::vector<int32_t> rows_sorted;
      std::vector<float> embeds_sorted;
      biweave_embed_overrides_.materialize_contiguous(rows_sorted, embeds_sorted);
      const size_t eb = embeds_sorted.size() * sizeof(float);
      const size_t rb = rows_sorted.size() * sizeof(int32_t);
      if (vis_scatter_buf_.size < eb) {
#if defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL
        kfd_->free_buffer(vis_scatter_buf_);
#elif defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL
        metal_dev_.free_shared(vis_scatter_buf_);
#endif
        if (!gpu_alloc(eb, 256u, vis_scatter_buf_, err)) {
          clear_pending_embed_overrides();
          return false;
        }
      }
      if (vis_scatter_rows_buf_.size < rb) {
#if defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL
        kfd_->free_buffer(vis_scatter_rows_buf_);
#elif defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL
        metal_dev_.free_shared(vis_scatter_rows_buf_);
#endif
        if (!gpu_alloc(rb, 256u, vis_scatter_rows_buf_, err)) {
          clear_pending_embed_overrides();
          return false;
        }
      }
      void* eb_dst = buf_cpu(vis_scatter_buf_);
      void* rb_dst = buf_cpu(vis_scatter_rows_buf_);
      if (!eb_dst || !rb_dst) {
        clear_pending_embed_overrides();
        err = "HearthAqlEngine: embed override staging buffer has null host mapping";
        return false;
      }
      std::memcpy(eb_dst, embeds_sorted.data(), eb);
      std::memcpy(rb_dst, rows_sorted.data(), rb);
      vis_scatter_n_ = static_cast<int32_t>(rows_sorted.size());
    }
#endif
    return true;
  }

  void clear_pending_embed_overrides() noexcept override {
    biweave_embed_overrides_.clear();
#if KPS_HEARTH_HAS_GPU
    vis_scatter_n_ = 0;
#endif
  }

  // Backward-compatible scatter entry points delegating to `set_pending_embed_overrides`.
  bool set_pending_vision_scatter(
      std::span<const float> vis_embeds_f32,
      std::span<const int32_t> vis_rows,
      std::string& err) {
    return set_pending_embed_overrides(vis_embeds_f32, vis_rows, {}, {}, err);
  }

  void clear_pending_vision_scatter() noexcept { clear_pending_embed_overrides(); }

  bool set_pending_audio_scatter(
      std::span<const float> aud_embeds_f32,
      std::span<const int32_t> aud_rows,
      std::string& err) {
    return set_pending_embed_overrides({}, {}, aud_embeds_f32, aud_rows, err);
  }

  bool set_pending_multimodal_scatter(
      std::span<const float> vis_embeds_f32,
      std::span<const int32_t> vis_rows,
      std::span<const float> aud_embeds_f32,
      std::span<const int32_t> aud_rows,
      std::string& err) {
    return set_pending_embed_overrides(vis_embeds_f32, vis_rows, aud_embeds_f32, aud_rows, err);
  }

  void clear_pending_multimodal_scatter() noexcept { clear_pending_embed_overrides(); }

  [[nodiscard]] HearthSlotState slot_state(int32_t slot) const noexcept override {
    if (slot < 0 || slot >= static_cast<int32_t>(slots_.size())) return {};
    return slots_[static_cast<size_t>(slot)].state;
  }

  bool commit_slot(int32_t slot, int32_t new_seq_len, std::string& err) override {
    if (slot < 0 || slot >= opts_.max_slots) {
      err = "slot index out of range";
      return false;
    }
    auto& sb = slots_[static_cast<size_t>(slot)];
    if (!sb.state.allocated) {
      err = "slot not allocated";
      return false;
    }
    if (new_seq_len < 0 || new_seq_len > sb.state.max_ctx) {
      err = "commit_slot seq_len out of range";
      return false;
    }
    if (new_seq_len < sb.state.seq_len) {
      return rollback_slot(slot, new_seq_len, err);
    }
    sb.state.seq_len = new_seq_len;
    sb.state.swa.wrote(new_seq_len, arch_.swa_ring);
    return true;
  }

  bool rollback_slot(int32_t slot, int32_t target_seq_len, std::string& err) override {
    if (slot < 0 || slot >= opts_.max_slots) {
      err = "slot index out of range";
      return false;
    }
    auto& sb = slots_[static_cast<size_t>(slot)];
    if (!sb.state.allocated) {
      err = "slot not allocated";
      return false;
    }
    if (target_seq_len < 0 || target_seq_len > sb.state.max_ctx) {
      err = "rollback_slot target_seq_len out of range";
      return false;
    }
    if (!sb.state.swa.whole_at(target_seq_len, arch_.sliding_window)) {
      err = "rollback_slot: SWA ring overwritten past target_seq_len";
      return false;
    }
    const size_t keep_pages =
        (target_seq_len > 0)
            ? static_cast<size_t>((target_seq_len + opts_.kv_page_tokens - 1) / opts_.kv_page_tokens)
            : 0u;
    release_slot_pages(slot, keep_pages);
    sb.state.seq_len = target_seq_len;
    if (target_seq_len == 0) sb.state.swa = {};
    sb.state.kv_pages_resident = static_cast<uint32_t>(sb.pages.size());
    return true;
  }

  void invalidate_rings() noexcept override {
#if defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL
    if (kfd_) {
      for (auto& [k, seq] : prebaked_decode_rings_) {
        kfd_->free_buffer(seq.owned_kernarg_slab);
      }
    }
    prebaked_decode_rings_.clear();
#elif defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL
    prebaked_decode_rings_.clear();
#endif
  }

  bool synchronize(std::string& err) override {
#if defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL
    if (!kfd_) return true;
    return kfd_->synchronize(err);
#elif defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL
    if (!metal_dev_.is_initialized()) return true;
    return metal_dev_.synchronize(err);
#else
    (void)err;
    return true;
#endif
  }

  bool forward_mixed_frame(
      const HearthMixedFrame& frame,
      HearthForwardOutput& out,
      std::string& err) override {
    struct OverrideGuard {
      HearthAqlEngine* self = nullptr;
      ~OverrideGuard() noexcept {
        if (self) self->clear_pending_embed_overrides();
      }
    } override_guard{this};
    if (!model_loaded_) {
      err = "Hearth model not loaded";
      return false;
    }
    if (!frame.validate(opts_.max_slots, arch_.swa_ring, arch_.sliding_window)) {
      err = "HearthMixedFrame validation failed";
      return false;
    }

    // Ensure KV pages are allocated for every touched slot & position.
    // No dispatch has occurred yet. If any mapping fails, undo just this
    // frame's additions, including any successful siblings, in reverse order.
    std::array<std::pair<int32_t, size_t>, kHearthMaxDecodeOwners + kHearthMaxPrefillOwners> marks;
    size_t marked = 0;
    auto prepare = [&](const auto& span) {
      const auto& pages = slots_[static_cast<size_t>(span.slot)].pages;
      marks[marked++] = {span.slot, pages.size()};
      if (ensure_slot_pages(span.slot, span.first_pos + span.n_rows, err)) {
        slots_[static_cast<size_t>(span.slot)].state.swa.wrote(span.first_pos + span.n_rows, arch_.swa_ring);
        return true;
      }
      while (marked) {
        const auto [slot, count] = marks[--marked];
        release_slot_pages(slot, count);
      }
      return false;
    };
    for (int32_t i = 0; i < frame.decode_owners; ++i) {
      const auto& d = frame.decode[static_cast<size_t>(i)];
      if (!prepare(d)) return false;
    }
    for (int32_t i = 0; i < frame.prefill_owners; ++i) {
      const auto& p = frame.prefill[static_cast<size_t>(i)];
      if (!prepare(p)) return false;
    }

    const auto t0 = std::chrono::steady_clock::now();
    bool ok = false;
#if KPS_HEARTH_HAS_GPU
    ok = forward_catalyst_gpu(frame, out, err);
#else
    ok = forward_host_reference(frame, out, err);
#endif
    const auto t1 = std::chrono::steady_clock::now();
    out.gpu_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    if (ok) {
      // Advance slot seq_len to the highest written position (caller may rollback rejected drafts).
      for (int32_t i = 0; i < frame.decode_owners; ++i) {
        const auto& d = frame.decode[static_cast<size_t>(i)];
        auto& st = slots_[static_cast<size_t>(d.slot)].state;
        st.seq_len = std::max(st.seq_len, d.first_pos + d.n_rows);
      }
      for (int32_t i = 0; i < frame.prefill_owners; ++i) {
        const auto& p = frame.prefill[static_cast<size_t>(i)];
        auto& st = slots_[static_cast<size_t>(p.slot)].state;
        st.seq_len = std::max(st.seq_len, p.first_pos + p.n_rows);
      }
    }
    return ok;
  }

 private:
  struct SlotBook {
    HearthSlotState state{};
    std::vector<int32_t> pages;
  };

  struct LayerVisit {
    int32_t layer = 0;
    int32_t pass = 1;
    int32_t pool_idx = 0;
    bool save_prelude = false;
    bool load_prelude = false;
    bool record_state = false;
    bool swap_states = false;
    bool apply_ctrl = false;
  };

  void build_visit_schedule(const HearthLoopSidecar* loop_sc) {
    visits_.clear();
    loop_active_ = false;
    loop_passes_ = 1;
    loop_sidecar_ = {};
    if (loop_sc && loop_sc->valid()) {
      loop_sidecar_ = *loop_sc;
      const int32_t eff_passes =
          (opts_.loop_passes > 0) ? opts_.loop_passes : loop_sc->default_passes;
      loop_passes_ = std::max<int32_t>(1, eff_passes);
      loop_active_ = (loop_passes_ >= 2);
    }

    int32_t swa_i = 0, glob_i = 0;
    auto push_visit = [&](int32_t l, int32_t pass, bool save_pre, bool load_pre,
                          bool rec_st, bool swap_st, bool ctrl) {
      LayerVisit v{};
      v.layer = l;
      v.pass = pass;
      v.pool_idx = arch_.layer_is_swa(l) ? (swa_i++) : (glob_i++);
      v.save_prelude = save_pre;
      v.load_prelude = load_pre;
      v.record_state = rec_st;
      v.swap_states = swap_st;
      v.apply_ctrl = ctrl;
      visits_.push_back(v);
    };

    if (!loop_active_) {
      for (int32_t l = 0; l < arch_.n_layers; ++l) {
        push_visit(l, 1, false, false, false, false, false);
      }
    } else {
      const int32_t ls = loop_sidecar_.start;
      const int32_t le = loop_sidecar_.end;
      for (int32_t l = 0; l < ls; ++l) {
        push_visit(l, 1, false, false, false, false, false);
      }
      for (int32_t p = 1; p <= loop_passes_; ++p) {
        const bool is_last = (p == loop_passes_);
        for (int32_t l = ls; l < le; ++l) {
          push_visit(l, p,
                     /*save_pre=*/(p == 1 && l == ls),
                     /*load_pre=*/(p >= 2 && l == ls),
                     /*rec_st=*/!is_last,
                     /*swap_st=*/(!is_last && l == le - 1),
                     /*ctrl=*/(p >= 2));
        }
      }
      for (int32_t l = le; l < arch_.n_layers; ++l) {
        push_visit(l, 1, false, false, false, false, false);
      }
    }
    n_swa_kv_slots_ = swa_i;
    n_glob_kv_slots_ = glob_i;
  }

  [[nodiscard]] bool fuse_next_attn_norm(size_t vi) const noexcept {
    if (vi + 1u >= visits_.size()) return false;
    const auto& nxt = visits_[vi + 1u];
    return !nxt.load_prelude && !nxt.apply_ctrl;
  }

  struct HostDynLoraProj {
    int32_t rank = 0;
    int32_t k_in = 0;
    int32_t n_out = 0;
    std::vector<float> a_f32;         // [num_dyn, rank, k_in]
    std::vector<float> b_scaled_f32;  // [num_dyn, n_out, rank] (eff_scale pre-folded)
  };

  bool build_dynamic_loras(const HearthModelWeights& weights,
                           const std::vector<HearthLoraSet>& dyn_loras,
                           std::string& err) {
    host_dyn_loras_.clear();
    num_dyn_loras_ = static_cast<int32_t>(dyn_loras.size());
    max_dyn_lora_rank_ = 0;
    if (dyn_loras.empty()) return true;
    if (num_dyn_loras_ > kHearthMaxDynamicLoras) {
      err = "configured dynamic LoRAs (" + std::to_string(num_dyn_loras_) +
            ") exceed kHearthMaxDynamicLoras=" + std::to_string(kHearthMaxDynamicLoras);
      return false;
    }

    host_dyn_loras_.resize(static_cast<size_t>(arch_.n_layers));
    std::vector<size_t> matched(dyn_loras.size(), 0u);

    auto pack_proj = [&](int32_t layer, int32_t proj_idx, const GgufTensorView& tv) -> bool {
      const int32_t K = static_cast<int32_t>(tv.ne[0]);
      const int32_t N = static_cast<int32_t>(tv.ne[1]);
      int32_t r_max = 0;
      for (size_t aid = 0; aid < dyn_loras.size(); ++aid) {
        const auto* cs = dyn_loras[aid].find(tv.name);
        if (!cs) continue;
        ++matched[aid];
        int32_t r_sum = 0;
        for (const auto& c : *cs) {
          if (static_cast<int32_t>(c.k_in) != K || static_cast<int32_t>(c.n_out) != N) {
            err = "dynamic LoRA[" + std::to_string(aid) + "] shape mismatch for " + tv.name;
            return false;
          }
          r_sum += static_cast<int32_t>(c.rank);
        }
        r_max = std::max(r_max, r_sum);
      }
      if (r_max <= 0) return true;

      auto& dst = host_dyn_loras_[static_cast<size_t>(layer)][static_cast<size_t>(proj_idx)];
      dst.rank = r_max;
      dst.k_in = K;
      dst.n_out = N;
      dst.a_f32.assign(static_cast<size_t>(num_dyn_loras_) * r_max * K, 0.0f);
      dst.b_scaled_f32.assign(static_cast<size_t>(num_dyn_loras_) * N * r_max, 0.0f);

      for (size_t aid = 0; aid < dyn_loras.size(); ++aid) {
        const auto* cs = dyn_loras[aid].find(tv.name);
        if (!cs) continue;
        int32_t r_off = 0;
        for (const auto& c : *cs) {
          const int32_t R = static_cast<int32_t>(c.rank);
          for (int32_t r = 0; r < R; ++r) {
            const float* a_src = c.a_f32.data() + static_cast<size_t>(r) * K;
            float* a_dst = dst.a_f32.data() +
                           (aid * static_cast<size_t>(r_max) + static_cast<size_t>(r_off + r)) * K;
            std::memcpy(a_dst, a_src, static_cast<size_t>(K) * sizeof(float));
          }
          for (int32_t n = 0; n < N; ++n) {
            const float* b_src = c.b_f32.data() + static_cast<size_t>(n) * R;
            float* b_dst = dst.b_scaled_f32.data() +
                           (aid * static_cast<size_t>(N) + static_cast<size_t>(n)) * r_max + r_off;
            for (int32_t r = 0; r < R; ++r) {
              b_dst[r] = c.eff_scale * b_src[r];
            }
          }
          r_off += R;
        }
      }
      max_dyn_lora_rank_ = std::max(max_dyn_lora_rank_, r_max);
      return true;
    };

    for (int32_t l = 0; l < arch_.n_layers; ++l) {
      const auto& lw = weights.layers[static_cast<size_t>(l)];
      if (!pack_proj(l, 0, lw.attn_q_weight) ||
          !pack_proj(l, 1, lw.attn_k_weight) ||
          !pack_proj(l, 2, lw.attn_v_weight) ||
          !pack_proj(l, 3, lw.attn_output_weight)) {
        return false;
      }
    }

    for (size_t aid = 0; aid < dyn_loras.size(); ++aid) {
      if (matched[aid] != dyn_loras[aid].target_tensor_count()) {
        err = "dynamic LoRA[" + std::to_string(aid) + "] referenced " +
              std::to_string(dyn_loras[aid].target_tensor_count()) + " tensor(s) but only " +
              std::to_string(matched[aid]) + " matched Hearth attention Q/K/V/O weights";
        return false;
      }
    }
    return true;
  }

  bool load_from_bundle(
      HearthGgufBundle bundle,
      const HearthLoraSet& loras,
      const std::vector<HearthLoraSet>& dyn_loras,
      const HearthLoopSidecar* loop_sc,
      std::string& err) {
    HearthModelWeights weights = bundle.bind_weights();
    arch_ = weights.arch;
    arch_.swa_ring = std::max(opts_.swa_ring_tokens, arch_.sliding_window + 64);
    hearth_detail::compute_hearth_yarn_table(arch_, yarn_inv_freq_, yarn_mscale_);
    build_visit_schedule(loop_sc);
    if (!build_dynamic_loras(weights, dyn_loras, err)) return false;

    // Compute huge shared Global KV pool capacity (accounts for per-pass KV on looped layers!).
    const size_t head_payload =
        tq_kv::kv_head_payload_bytes(opts_.global_kv_quant, arch_.head_dim);
    const size_t head_scale = tq_kv::kv_head_scale_bytes(opts_.global_kv_quant);
    const size_t bytes_per_token_global =
        static_cast<size_t>(n_glob_kv_slots_) * 2u *
        static_cast<size_t>(arch_.n_kv_heads) * (head_payload + head_scale);

    int64_t target_tokens = opts_.total_global_kv_tokens;
    const int64_t full_logical =
        static_cast<int64_t>(opts_.max_slots) * static_cast<int64_t>(opts_.max_ctx_per_slot);
    if (target_tokens <= 0) {
      target_tokens = full_logical;
#if defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL
      if (!opts_.elastic_global_kv) {
        const uint64_t avail = catalyst::read_linux_mem_available_bytes();
        const size_t swa_bytes =
            static_cast<size_t>(n_swa_kv_slots_) * 2u * static_cast<size_t>(opts_.max_slots) *
            static_cast<size_t>(arch_.n_kv_heads) * static_cast<size_t>(arch_.swa_ring) *
            static_cast<size_t>(arch_.head_dim) * sizeof(uint16_t);
        const uint64_t fixed_need =
            weights.total_tensor_bytes + swa_bytes + (8ull << 30);  // 8 GiB OS/scratch headroom
        if (avail > fixed_need) {
          const int64_t fit_tokens =
              static_cast<int64_t>((avail - fixed_need) / std::max<size_t>(1u, bytes_per_token_global));
          target_tokens = std::min(target_tokens, std::max<int64_t>(opts_.kv_page_tokens * 64, fit_tokens));
        } else {
          target_tokens = std::min<int64_t>(target_tokens, 524288);
        }
      }
#endif
    }
    total_global_pages_ = static_cast<uint32_t>(
        std::max<int64_t>(1, (target_tokens + opts_.kv_page_tokens - 1) / opts_.kv_page_tokens));
    free_pages_.resize(total_global_pages_);
    for (uint32_t p = 0; p < total_global_pages_; ++p) {
      free_pages_[p] = static_cast<int32_t>(total_global_pages_ - 1u - p);
    }
    if (opts_.elastic_global_kv)
      std::make_heap(free_pages_.begin(), free_pages_.end(), std::greater<int32_t>{});

    swa_kv_bytes_ = static_cast<uint64_t>(n_swa_kv_slots_) * 2ull *
                    static_cast<uint64_t>(opts_.max_slots) *
                    static_cast<uint64_t>(arch_.n_kv_heads) *
                    static_cast<uint64_t>(arch_.swa_ring) *
                    static_cast<uint64_t>(arch_.head_dim) * sizeof(uint16_t);
    global_kv_bytes_ =
        static_cast<uint64_t>(total_global_pages_) * static_cast<uint64_t>(opts_.kv_page_tokens) *
        static_cast<uint64_t>(bytes_per_token_global);

#if KPS_HEARTH_HAS_GPU
    if (!upload_weights_and_alloc_pools_gpu(weights, loras, err)) return false;
    // Immediately release host GGUF mmap so OS frees the 60 GiB page cache!
    bundle = {};
#else
    host_bundle_ = std::make_unique<HearthGgufBundle>(std::move(bundle));
    host_weights_ = host_bundle_->bind_weights();
    if (!apply_loras_host(host_weights_, loras, err)) return false;
    alloc_host_pools();
#endif

    model_loaded_ = true;
    return true;
  }

  void clear_slot_page_table(int32_t slot) noexcept {
    int32_t* pt = page_table_host_ptr();
    if (!pt) return;
    int32_t* row = pt + static_cast<size_t>(slot) * static_cast<size_t>(max_pages_per_slot_);
    std::fill(row, row + max_pages_per_slot_, -1);
  }

  void release_slot_pages(int32_t slot, size_t keep_pages) noexcept {
    auto& sb = slots_[static_cast<size_t>(slot)];
    int32_t* pt = page_table_host_ptr();
    while (sb.pages.size() > keep_pages) {
      const size_t lp = sb.pages.size() - 1u;
      const int32_t pp = sb.pages.back();
      sb.pages.pop_back();
      if (pt) {
        pt[static_cast<size_t>(slot) * static_cast<size_t>(max_pages_per_slot_) + lp] = -1;
      }
      if (pp >= 0) {
        free_pages_.push_back(pp);
        if (opts_.elastic_global_kv) {
          std::push_heap(free_pages_.begin(), free_pages_.end(), std::greater<int32_t>{});
#if defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL
          if (scales_banded_) kv_scale_bands_.release(static_cast<size_t>(pp));
          kv_bands_.release(static_cast<size_t>(pp));
#elif defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL
          if (scales_banded_) metal_kv_scale_pool_.release(static_cast<size_t>(pp));
          metal_kv_pool_.release(static_cast<size_t>(pp));
#endif
        }
      }
    }
    sb.state.kv_pages_resident = static_cast<uint32_t>(sb.pages.size());
  }

  bool ensure_slot_pages(int32_t slot, int32_t required_seq_len, std::string& err) {
    auto& sb = slots_[static_cast<size_t>(slot)];
    if (!sb.state.allocated) {
      err = "frame references unallocated slot " + std::to_string(slot);
      return false;
    }
    if (required_seq_len > sb.state.max_ctx) {
      err = "slot " + std::to_string(slot) + " exceeded max_ctx=" + std::to_string(sb.state.max_ctx);
      return false;
    }
    const size_t need_pages =
        (required_seq_len > 0)
            ? static_cast<size_t>((required_seq_len + opts_.kv_page_tokens - 1) / opts_.kv_page_tokens)
            : 0u;
    int32_t* pt = page_table_host_ptr();
    while (sb.pages.size() < need_pages) {
      if (free_pages_.empty()) {
        err = "shared Hearth Global KV pool exhausted (" + std::to_string(total_global_pages_) + " pages)";
        return false;
      }
      if (opts_.elastic_global_kv) {
#if defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL
        const size_t p_acq = static_cast<size_t>(free_pages_.front());
        if (!kv_bands_.acquire(p_acq, err)) {
          return false;
        }
        if (scales_banded_ && !kv_scale_bands_.acquire(p_acq, err)) {
          kv_bands_.release(p_acq);
          return false;
        }
#elif defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL
        const size_t p_acq = static_cast<size_t>(free_pages_.front());
        if (!metal_kv_pool_.acquire(p_acq, err)) {
          return false;
        }
        if (scales_banded_ && !metal_kv_scale_pool_.acquire(p_acq, err)) {
          metal_kv_pool_.release(p_acq);
          return false;
        }
#endif
        std::pop_heap(free_pages_.begin(), free_pages_.end(), std::greater<int32_t>{});
      }
      const int32_t pp = free_pages_.back();
      free_pages_.pop_back();
      const size_t lp = sb.pages.size();
      sb.pages.push_back(pp);
      if (pt) {
        pt[static_cast<size_t>(slot) * static_cast<size_t>(max_pages_per_slot_) + lp] = pp;
      }
    }
    sb.state.kv_pages_resident = static_cast<uint32_t>(sb.pages.size());
    return true;
  }

  int32_t* page_table_host_ptr() noexcept {
#if KPS_HEARTH_HAS_GPU
    return static_cast<int32_t*>(buf_cpu(page_table_buf_));
#else
    return host_page_table_.empty() ? nullptr : host_page_table_.data();
#endif
  }

#if KPS_HEARTH_HAS_GPU
  // =========================================================================
  // Direct Catalyst-AQL (/dev/kfd) & Catalyst-Metal (Apple Silicon) GPU Path
  // =========================================================================

#if defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL
  using GpuBuf = catalyst::KfdBuffer;
  using GpuKernel = catalyst::AqlKernelInfo;
  using GpuArgPacker = catalyst::KernargPacker;
  static uint64_t buf_va(const GpuBuf& b) noexcept { return b.va; }
  static void* buf_cpu(const GpuBuf& b) noexcept { return b.cpu_ptr; }
  static uint8_t* buf_bytes(const GpuBuf& b) noexcept { return b.cpu_bytes(); }
  bool gpu_alloc(size_t bytes, size_t align, GpuBuf& out, std::string& err) {
    return kfd_->alloc_coherent_uma(bytes, align, out, err);
  }
#elif defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL
  using GpuBuf = catalyst_metal::MetalUmaAlloc;
  using GpuKernel = catalyst_metal::MetalKernelInfo;
  struct MetalArgPackerAdapter {
    catalyst_metal::MetalArgPacker& inner;
    bool push_ptr(uint64_t va, std::string&) {
      inner.push<uint64_t>(va);
      return true;
    }
    template <typename T>
    bool push(const T& v, std::string&) {
      inner.push<T>(v);
      return true;
    }
  };
  using GpuArgPacker = MetalArgPackerAdapter;
  static uint64_t buf_va(const GpuBuf& b) noexcept { return b.gpu_addr; }
  static void* buf_cpu(const GpuBuf& b) noexcept { return b.host_ptr; }
  static uint8_t* buf_bytes(const GpuBuf& b) noexcept { return b.host_bytes(); }
  bool gpu_alloc(size_t bytes, size_t /*align*/, GpuBuf& out, std::string& err) {
    return metal_dev_.alloc_shared(bytes, out, err);
  }
#endif

  struct DevLayerPtrs {
    bool is_swa = false;
    bool o_is_f32 = false;
    int32_t pool_idx = 0;
    uint64_t attn_norm = 0;
    uint64_t q_w = 0, q_d = 0, q_b = 0;
    uint64_t k_w = 0, k_d = 0, k_b = 0;
    uint64_t v_w = 0, v_d = 0, v_b = 0;
    int32_t qkv_d_row_stride = 0;
    uint64_t sinks = 0;
    uint64_t o_w = 0, o_d = 0, o_b = 0;
    int32_t o_d_row_stride = 0;
    uint64_t post_attn_norm = 0;
    uint64_t router_w = 0, router_b = 0;
    uint64_t gate_qs = 0, gate_sc = 0, gate_b = 0;
    uint64_t up_qs = 0, up_sc = 0, up_b = 0;
    uint64_t down_qs = 0, down_sc = 0, down_b = 0;
    size_t gate_qs_stride = 0, gate_sc_stride = 0;
    size_t down_qs_stride = 0, down_sc_stride = 0;
    int32_t gate_sc_row_stride = 0, down_sc_row_stride = 0;
  };

  struct KernelSet {
    const GpuKernel* embed_q8 = nullptr;
    const GpuKernel* vis_scatter_rows_f32 = nullptr;
    const GpuKernel* rmsnorm = nullptr;
    const GpuKernel* qkv_gemv_m1 = nullptr;
    const GpuKernel* qkv_gemv = nullptr;
    const GpuKernel* q8_gemv_m1 = nullptr;
    const GpuKernel* q8_gemv_m1_fast = nullptr;
    const GpuKernel* q8_gemv = nullptr;
    const GpuKernel* q8_iu8_wmma16 = nullptr;
    const GpuKernel* q8_iu8_wmma64 = nullptr;
    const GpuKernel* q8_wmma16 = nullptr;
    const GpuKernel* q8_wmma32 = nullptr;
    const GpuKernel* q8_wmma = nullptr;
    const GpuKernel* bf16_gemv_m1 = nullptr;
    const GpuKernel* bf16_gemv = nullptr;
    const GpuKernel* bf16_wmma = nullptr;
    const GpuKernel* rope_scatter = nullptr;
    const GpuKernel* attn_dec_split = nullptr;
    const GpuKernel* attn_dec_red = nullptr;
    const GpuKernel* attn_dec_single = nullptr;
    const GpuKernel* attn_prefill = nullptr;
    const GpuKernel* router_top4 = nullptr;
    const GpuKernel* router_gemv = nullptr;
    const GpuKernel* router_soft = nullptr;
    const GpuKernel* bucket_build = nullptr;
    const GpuKernel* moe_w13_m1 = nullptr;
    const GpuKernel* moe_w2_m1 = nullptr;
    const GpuKernel* moe_w13_gemv = nullptr;
    const GpuKernel* moe_w2_gemv = nullptr;
    const GpuKernel* moe_w13_wmma32 = nullptr;
    const GpuKernel* moe_w2_wmma32 = nullptr;
    const GpuKernel* moe_w13_wmma = nullptr;
    const GpuKernel* moe_w2_wmma = nullptr;
    const GpuKernel* moe_reduce = nullptr;
    const GpuKernel* moe_reduce_rmsnorm = nullptr;
    const GpuKernel* gather_rows = nullptr;
    const GpuKernel* argmax_f32 = nullptr;
    const GpuKernel* argmax_f32_fast = nullptr;
    const GpuKernel* loop_copy_rms = nullptr;
    const GpuKernel* loop_messages = nullptr;
    const GpuKernel* loop_ctrl_prep = nullptr;
    const GpuKernel* loop_ctrl_down = nullptr;
    const GpuKernel* loop_ctrl_down_fused = nullptr;
    const GpuKernel* loop_ctrl_apply = nullptr;
    const GpuKernel* dyn_lora_down = nullptr;
    const GpuKernel* dyn_lora_up_add = nullptr;
  };

  struct DevDynLoraProj {
    int32_t rank = 0;
    uint64_t a_va = 0;
    uint64_t b_va = 0;
  };

  struct DevLoopLayerPtrs {
    uint64_t query = 0;
    std::array<uint64_t, 4> down{};
    std::array<uint64_t, 4> gain{};
    std::array<uint64_t, 4> forget{};
  };

  bool resolve_kernels(std::string& err) {
#if defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL
    auto grab = [&](std::string_view sub, const GpuKernel*& dst) -> bool {
      auto hits = hsaco_.parsed.find_kernels_containing(sub);
      if (hits.empty()) {
        err = "HSACO missing Hearth kernel matching: " + std::string(sub);
        return false;
      }
      dst = hits.front();
      if (dst->private_segment_fixed_size != 0) {
        err = "Hearth kernel has register spill: " + dst->name;
        return false;
      }
      return true;
    };
    auto grab_opt = [&](std::string_view sub, const GpuKernel*& dst) -> bool {
      auto hits = hsaco_.parsed.find_kernels_containing(sub);
      if (hits.empty()) {
        dst = nullptr;
        return true;
      }
      dst = hits.front();
      if (dst->private_segment_fixed_size != 0) {
        err = "Hearth kernel has register spill: " + dst->name;
        return false;
      }
      return true;
    };
#elif defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL
    auto grab = [&](const char* name, const GpuKernel*& dst) -> bool {
      return metal_mod_.resolve(name, dst, err);
    };
    auto grab_opt = [&](const char* name, const GpuKernel*& dst) -> bool {
      dst = metal_mod_.find(name);
      return true;
    };
#endif
    return grab("k_hearth_embed_q8_0", k_.embed_q8) &&
           grab("k_hearth_rmsnorm_f32_bf16", k_.rmsnorm) &&
           grab("k_hearth_q8_0_qkv_gemv_m1", k_.qkv_gemv_m1) &&
           grab("k_hearth_q8_0_qkv_gemv_multi", k_.qkv_gemv) &&
           grab("k_hearth_q8_0_gemv_m1", k_.q8_gemv_m1) &&
           grab("k_hearth_q8_0_gemv_multi", k_.q8_gemv) &&
           grab("k_hearth_q8_0_wmma64", k_.q8_wmma) &&
           grab("k_hearth_bf16_gemv_m1", k_.bf16_gemv_m1) &&
           grab("k_hearth_bf16_gemv_multi", k_.bf16_gemv) &&
           grab("k_hearth_bf16_wmma64", k_.bf16_wmma) &&
           grab("k_hearth_rope_yarn_kv_scatter", k_.rope_scatter) &&
           grab("k_hearth_attn_decode_splitkv", k_.attn_dec_split) &&
           grab("k_hearth_attn_decode_reduce", k_.attn_dec_red) &&
           grab("k_hearth_attn_decode_single", k_.attn_dec_single) &&
           grab("k_hearth_attn_prefill_flash", k_.attn_prefill) &&
           grab("k_hearth_router_f32_top4", k_.router_top4) &&
           grab("k_hearth_router_f32_gemv", k_.router_gemv) &&
           grab("k_hearth_router_top4_softmax", k_.router_soft) &&
           grab("k_hearth_moe_bucket_build", k_.bucket_build) &&
           grab("k_hearth_moe_w13_mxfp4_soa_m1", k_.moe_w13_m1) &&
           grab("k_hearth_moe_w2_mxfp4_soa_m1", k_.moe_w2_m1) &&
           grab("k_hearth_moe_w13_mxfp4_soa_gemv", k_.moe_w13_gemv) &&
           grab("k_hearth_moe_w2_mxfp4_soa_gemv", k_.moe_w2_gemv) &&
           grab("k_hearth_moe_w13_mxfp4_soa_wmma32", k_.moe_w13_wmma32) &&
           grab("k_hearth_moe_w2_mxfp4_soa_wmma32", k_.moe_w2_wmma32) &&
           grab("k_hearth_moe_w13_mxfp4_soa_wmma64", k_.moe_w13_wmma) &&
           grab("k_hearth_moe_w2_mxfp4_soa_wmma64", k_.moe_w2_wmma) &&
           grab("k_hearth_moe_reduce_add", k_.moe_reduce) &&
           grab("k_hearth_moe_reduce_rmsnorm", k_.moe_reduce_rmsnorm) &&
           grab("k_hearth_gather_rows", k_.gather_rows) &&
           grab("k_hearth_argmax_f32", k_.argmax_f32) &&
           grab_opt("k_hearth_argmax_f32_fast", k_.argmax_f32_fast) &&
           grab_opt("k_hearth_loop_copy_rms", k_.loop_copy_rms) &&
           grab_opt("k_hearth_loop_messages", k_.loop_messages) &&
           grab_opt("k_hearth_loop_ctrl_prep", k_.loop_ctrl_prep) &&
           grab_opt("k_hearth_loop_ctrl_down", k_.loop_ctrl_down) &&
           grab_opt("k_hearth_loop_ctrl_down_fused", k_.loop_ctrl_down_fused) &&
           grab_opt("k_hearth_loop_ctrl_apply", k_.loop_ctrl_apply) &&
           grab_opt("k_hearth_dyn_lora_down", k_.dyn_lora_down) &&
           grab_opt("k_hearth_dyn_lora_up_add", k_.dyn_lora_up_add) &&
           grab_opt("k_hearth_scatter_rows_f32", k_.vis_scatter_rows_f32)
#if defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL
           && grab_opt("k_hearth_q8_0_iu8_wmma16_32n", k_.q8_iu8_wmma16)
           && grab_opt("k_hearth_q8_0_iu8_wmma64", k_.q8_iu8_wmma64)
#elif defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL
           && grab_opt("k_muse_q8_0_gemv_m1", k_.q8_gemv_m1_fast)
           && grab_opt("k_hearth_q8_0_wmma16", k_.q8_wmma16)
           && grab_opt("k_muse_q8_0_wmma32", k_.q8_wmma32)
#endif
           ;
  }

  // Pack weights into 2 MiB-aligned 4 GiB-chunked coherent UMA slabs (low TLB misses, fast ioctl).
  // Any configured LoRA adapters are merged cleanly into matching dense/Q8_0 weights during slab copy
  // so runtime inference pays zero LoRA overhead.
  bool upload_weights_and_alloc_pools_gpu(
      const HearthModelWeights& w, const HearthLoraSet& loras, std::string& err) {
    constexpr size_t kSlabCap = 4ull << 30;  // 4 GiB per KFD BO slab
    constexpr size_t kAlign = 256u;

    enum class CopyKind : uint8_t { Raw = 0, F32ToBf16 = 1, Mxfp4Soa = 2, Q8Soa = 3, F32ToQ8Soa = 4 };
    struct CopyItem {
      const GgufTensorView* tv = nullptr;
      const std::vector<HearthLoraContribution>* lora = nullptr;
      const uint8_t* src = nullptr;
      size_t src_bytes = 0;
      size_t bytes = 0;
      uint64_t* dst_va = nullptr;
      uint64_t* dst_sc_va = nullptr;
      size_t sc_off_in_item = 0;
      size_t n_rows_total = 0;
      size_t nblk = 0;
      size_t sc_row_stride = 0;
      CopyKind kind = CopyKind::Raw;
    };
    std::vector<CopyItem> items;
    items.reserve(700);
    size_t matched_lora_tensors = 0;

    auto add = [&](const GgufTensorView& tv, uint64_t* out_va, bool to_bf16 = false) {
      CopyItem it{};
      it.tv = &tv;
      it.lora = loras.empty() ? nullptr : loras.find(tv.name);
      if (it.lora) {
        if (tv.format != VellumQuantFormat::Q8_0 && tv.format != VellumQuantFormat::F32) {
          throw std::runtime_error("LoRA merge unsupported for tensor format of " + tv.name);
        }
        ++matched_lora_tensors;
      }
      it.src = tv.data;
      it.src_bytes = tv.n_bytes;
      it.bytes = to_bf16 ? (tv.n_bytes / 2u) : tv.n_bytes;
      it.dst_va = out_va;
      it.kind = to_bf16 ? CopyKind::F32ToBf16 : CopyKind::Raw;
      items.push_back(it);
    };
    auto add_q8_soa = [&](const GgufTensorView& tv,
                          int32_t rows,
                          int32_t K,
                          uint64_t* out_qs_va,
                          uint64_t* out_d_va,
                          int32_t* out_d_row_stride) {
      if (tv.format != VellumQuantFormat::Q8_0 && tv.format != VellumQuantFormat::F32) {
        throw std::runtime_error("Expected Q8_0 or F32 tensor for SOA Q8_0 upload: " + tv.name);
      }
      const size_t nblk = static_cast<size_t>(K) / 32u;
      const size_t d_rs = hearth_detail::align_up(nblk, 16u);  // 32-byte aligned FP16 scales
      const size_t qs_total = static_cast<size_t>(rows) * static_cast<size_t>(K);
      const size_t d_off = hearth_detail::align_up(qs_total, kAlign);
      const size_t d_total = static_cast<size_t>(rows) * d_rs * sizeof(uint16_t);
      if (out_d_row_stride) *out_d_row_stride = static_cast<int32_t>(d_rs);
      CopyItem it{};
      it.tv = &tv;
      it.lora = loras.empty() ? nullptr : loras.find(tv.name);
      if (it.lora) ++matched_lora_tensors;
      it.src = tv.data;
      it.src_bytes = tv.n_bytes;
      it.bytes = d_off + d_total;
      it.dst_va = out_qs_va;
      it.dst_sc_va = out_d_va;
      it.sc_off_in_item = d_off;
      it.n_rows_total = static_cast<size_t>(rows);
      it.nblk = nblk;
      it.sc_row_stride = d_rs;
      it.kind = (tv.format == VellumQuantFormat::F32) ? CopyKind::F32ToQ8Soa : CopyKind::Q8Soa;
      items.push_back(it);
    };
    auto add_mxfp4_soa = [&](const GgufTensorView& tv,
                             int32_t E,
                             int32_t rows,
                             int32_t K,
                             uint64_t* out_qs_va,
                             uint64_t* out_sc_va,
                             size_t* out_qs_stride,
                             size_t* out_sc_stride,
                             int32_t* out_sc_row_stride) {
      const size_t nblk = static_cast<size_t>(K) / 32u;
      const size_t sc_rs = hearth_detail::align_up(nblk, 16u);
      const size_t qs_e_stride = static_cast<size_t>(rows) * nblk * 16u;
      const size_t sc_e_stride = static_cast<size_t>(rows) * sc_rs;
      const size_t qs_total = static_cast<size_t>(E) * qs_e_stride;
      const size_t sc_off = hearth_detail::align_up(qs_total, kAlign);
      const size_t sc_total = static_cast<size_t>(E) * sc_e_stride;
      if (out_qs_stride) *out_qs_stride = qs_e_stride;
      if (out_sc_stride) *out_sc_stride = sc_e_stride;
      if (out_sc_row_stride) *out_sc_row_stride = static_cast<int32_t>(sc_rs);
      CopyItem it{};
      it.src = tv.data;
      it.src_bytes = tv.n_bytes;
      it.bytes = sc_off + sc_total;
      it.dst_va = out_qs_va;
      it.dst_sc_va = out_sc_va;
      it.sc_off_in_item = sc_off;
      it.n_rows_total = static_cast<size_t>(E) * static_cast<size_t>(rows);
      it.nblk = nblk;
      it.sc_row_stride = sc_rs;
      it.kind = CopyKind::Mxfp4Soa;
      items.push_back(it);
    };

    const int32_t Qdim_w = arch_.n_q_heads * arch_.head_dim;
    const int32_t KVdim_w = arch_.n_kv_heads * arch_.head_dim;

    add(w.token_embd, &dev_token_embd_);
    add(w.output_norm, &dev_output_norm_);
    add_q8_soa(w.output_weight, arch_.vocab_size, arch_.hidden,
               &dev_output_weight_, &dev_output_weight_d_, &dev_output_d_row_stride_);

    dev_layers_.resize(w.layers.size());
    int32_t swa_i = 0, glob_i = 0;
    for (size_t l = 0; l < w.layers.size(); ++l) {
      const auto& lw = w.layers[l];
      auto& dl = dev_layers_[l];
      dl.is_swa = lw.is_swa;
      dl.o_is_f32 = false;  // All 36 attn_output layers uploaded as 32B-aligned SOA Q8_0 for sdot4!
      dl.pool_idx = lw.is_swa ? (swa_i++) : (glob_i++);
      add(lw.attn_norm, &dl.attn_norm);
      add_q8_soa(lw.attn_q_weight, Qdim_w, arch_.hidden, &dl.q_w, &dl.q_d, &dl.qkv_d_row_stride);
      add(lw.attn_q_bias, &dl.q_b);
      add_q8_soa(lw.attn_k_weight, KVdim_w, arch_.hidden, &dl.k_w, &dl.k_d, nullptr);
      add(lw.attn_k_bias, &dl.k_b);
      add_q8_soa(lw.attn_v_weight, KVdim_w, arch_.hidden, &dl.v_w, &dl.v_d, nullptr);
      add(lw.attn_v_bias, &dl.v_b);
      add(lw.attn_sinks, &dl.sinks);
      add_q8_soa(lw.attn_output_weight, arch_.hidden, Qdim_w, &dl.o_w, &dl.o_d, &dl.o_d_row_stride);
      add(lw.attn_output_bias, &dl.o_b);
      add(lw.post_attn_norm, &dl.post_attn_norm);
      add(lw.router_weight, &dl.router_w);
      add(lw.router_bias, &dl.router_b);
      add_mxfp4_soa(lw.gate_exps_weight, arch_.n_experts, arch_.inter, arch_.hidden,
                    &dl.gate_qs, &dl.gate_sc,
                    &dl.gate_qs_stride, &dl.gate_sc_stride, &dl.gate_sc_row_stride);
      add(lw.gate_exps_bias, &dl.gate_b);
      add_mxfp4_soa(lw.up_exps_weight, arch_.n_experts, arch_.inter, arch_.hidden,
                    &dl.up_qs, &dl.up_sc, nullptr, nullptr, nullptr);
      add(lw.up_exps_bias, &dl.up_b);
      add_mxfp4_soa(lw.down_exps_weight, arch_.n_experts, arch_.hidden, arch_.inter,
                    &dl.down_qs, &dl.down_sc,
                    &dl.down_qs_stride, &dl.down_sc_stride, &dl.down_sc_row_stride);
      add(lw.down_exps_bias, &dl.down_b);
    }

    if (!loras.empty() && matched_lora_tensors != loras.target_tensor_count()) {
      err = "LoRA adapter referenced " + std::to_string(loras.target_tensor_count()) +
            " tensor(s) but only " + std::to_string(matched_lora_tensors) +
            " matched Hearth dense/Q8_0 base weights";
      return false;
    }

    size_t idx = 0;
    while (idx < items.size()) {
      size_t slab_sz = 0;
      size_t end = idx;
      while (end < items.size()) {
        const size_t next_sz = hearth_detail::align_up(slab_sz, kAlign) + items[end].bytes;
        if (end > idx && next_sz > kSlabCap) break;
        slab_sz = next_sz;
        ++end;
      }
      GpuBuf slab{};
      if (!gpu_alloc(slab_sz, 2ull << 20, slab, err)) return false;
      std::vector<size_t> offs(end - idx);
      size_t off = 0;
      for (size_t i = idx; i < end; ++i) {
        off = hearth_detail::align_up(off, kAlign);
        offs[i - idx] = off;
        *items[i].dst_va = buf_va(slab) + off;
        if (items[i].dst_sc_va) *items[i].dst_sc_va = buf_va(slab) + off + items[i].sc_off_in_item;
        off += items[i].bytes;
      }
      auto copy_one = [&](size_t i) {
        const auto& it = items[idx + i];
        uint8_t* dst = buf_bytes(slab) + offs[i];
        if (it.kind == CopyKind::F32ToQ8Soa) {
          uint8_t* dst_qs = dst;
          uint16_t* dst_d = reinterpret_cast<uint16_t*>(dst + it.sc_off_in_item);
          HearthLoraSet::quantize_f32_to_q8_0_soa(*it.tv, it.lora, dst_qs, dst_d, it.sc_row_stride);
        } else if (it.kind == CopyKind::Q8Soa) {
          uint8_t* dst_qs = dst;
          uint16_t* dst_d = reinterpret_cast<uint16_t*>(dst + it.sc_off_in_item);
          if (it.lora != nullptr) {
            HearthLoraSet::merge_into_q8_0_soa(*it.tv, *it.lora, dst_qs, dst_d, it.sc_row_stride);
          } else {
            const uint8_t* s = it.src;
            for (size_t r = 0; r < it.n_rows_total; ++r) {
              uint8_t* rq = dst_qs + r * it.nblk * 32u;
              uint16_t* rd = dst_d + r * it.sc_row_stride;
              for (size_t b = 0; b < it.nblk; ++b) {
                std::memcpy(&rd[b], s, 2u);
                std::memcpy(rq + b * 32u, s + 2u, 32u);
                s += 34u;
              }
              if (it.sc_row_stride > it.nblk) {
                std::memset(rd + it.nblk, 0, (it.sc_row_stride - it.nblk) * sizeof(uint16_t));
              }
            }
          }
        } else if (it.lora != nullptr) {
          if (it.kind == CopyKind::F32ToBf16) {
            HearthLoraSet::merge_into_f32_to_bf16(*it.tv, *it.lora, reinterpret_cast<uint16_t*>(dst));
          } else if (it.tv->format == VellumQuantFormat::Q8_0) {
            HearthLoraSet::merge_into_q8_0(*it.tv, *it.lora, dst);
          } else {
            HearthLoraSet::merge_into_f32(*it.tv, *it.lora, reinterpret_cast<float*>(dst));
          }
        } else if (it.kind == CopyKind::Raw) {
          std::memcpy(dst, it.src, it.bytes);
        } else if (it.kind == CopyKind::F32ToBf16) {
          const float* sf = reinterpret_cast<const float*>(it.src);
          uint16_t* db = reinterpret_cast<uint16_t*>(dst);
          const size_t n = it.bytes / sizeof(uint16_t);
          for (size_t j = 0; j < n; ++j) db[j] = quant::f32_to_bf16(sf[j]);
        } else {
          uint8_t* dst_qs = dst;
          uint8_t* dst_sc = dst + it.sc_off_in_item;
          const uint8_t* s = it.src;
          for (size_t r = 0; r < it.n_rows_total; ++r) {
            uint8_t* rq = dst_qs + r * it.nblk * 16u;
            uint8_t* rs = dst_sc + r * it.sc_row_stride;
            for (size_t b = 0; b < it.nblk; ++b) {
              rs[b] = s[0];
              std::memcpy(rq + b * 16u, s + 1, 16u);
              s += 17u;
            }
            if (it.sc_row_stride > it.nblk) {
              std::memset(rs + it.nblk, 0, it.sc_row_stride - it.nblk);
            }
          }
        }
#if defined(__linux__)
        // Drop read-only GGUF page-cache pages immediately after copying into KFD UMA
        // so Linux never balloons to 60 GiB page cache and stalls in direct reclaim.
        if (it.src && it.src_bytes >= 65536u) {
          const uintptr_t p0 = (reinterpret_cast<uintptr_t>(it.src) + 4095u) & ~uintptr_t(4095u);
          const uintptr_t p1 = (reinterpret_cast<uintptr_t>(it.src) + it.src_bytes) & ~uintptr_t(4095u);
          if (p1 > p0) {
            (void)::madvise(reinterpret_cast<void*>(p0), p1 - p0, MADV_DONTNEED);
          }
        }
#endif
      };
      // Parallel multi-threaded copy into GTT slab (saturates UMA bandwidth for fast 60 GiB load).
      const size_t n_items = end - idx;
      const size_t n_thr = std::min<size_t>(8u, n_items);
      if (n_thr <= 1u || slab_sz < (16ull << 20)) {
        for (size_t i = 0; i < n_items; ++i) copy_one(i);
      } else {
        std::atomic<size_t> next_i{0};
        std::vector<std::thread> workers;
        workers.reserve(n_thr);
        for (size_t t = 0; t < n_thr; ++t) {
          workers.emplace_back([&]() {
            for (;;) {
              const size_t i = next_i.fetch_add(1u, std::memory_order_relaxed);
              if (i >= n_items) break;
              copy_one(i);
            }
          });
        }
        for (auto& th : workers) th.join();
      }
      weight_slabs_.push_back(slab);
      idx = end;
    }

    // Upload optional loop-sidecar controller weights (~36 MB F32) into one coherent UMA buffer.
    dev_loop_layers_.clear();
    if (loop_active_) {
      if (!k_.loop_copy_rms || !k_.loop_messages || !k_.loop_ctrl_prep ||
          !k_.loop_ctrl_down || !k_.loop_ctrl_apply) {
        err = "HSACO missing Hearth v9 loop-sidecar kernels (recompile catalyst_hearth_kernels.hip)";
        return false;
      }
      size_t loop_off = 0;
      const size_t n_ll = loop_sidecar_.layers.size();
      dev_loop_layers_.resize(n_ll);
      auto plan = [&](const std::vector<float>& vec, uint64_t& out_off) {
        loop_off = hearth_detail::align_up(loop_off, 256u);
        out_off = static_cast<uint64_t>(loop_off);
        loop_off += vec.size() * sizeof(float);
      };
      for (size_t i = 0; i < n_ll; ++i) {
        const auto& lw = loop_sidecar_.layers[i];
        auto& dl = dev_loop_layers_[i];
        plan(lw.query, dl.query);
        for (size_t c = 0; c < 4u; ++c) {
          plan(lw.down[c], dl.down[c]);
          plan(lw.gain[c], dl.gain[c]);
          plan(lw.forget[c], dl.forget[c]);
        }
      }
      if (!gpu_alloc(std::max<size_t>(4096u, loop_off), 2ull << 20, loop_weights_buf_, err)) {
        return false;
      }
      auto copy_f32 = [&](const std::vector<float>& vec, uint64_t& va_field) {
        const size_t off_b = static_cast<size_t>(va_field);
        std::memcpy(buf_bytes(loop_weights_buf_) + off_b, vec.data(), vec.size() * sizeof(float));
        va_field = buf_va(loop_weights_buf_) + static_cast<uint64_t>(off_b);
      };
      for (size_t i = 0; i < n_ll; ++i) {
        const auto& lw = loop_sidecar_.layers[i];
        auto& dl = dev_loop_layers_[i];
        copy_f32(lw.query, dl.query);
        for (size_t c = 0; c < 4u; ++c) {
          copy_f32(lw.down[c], dl.down[c]);
          copy_f32(lw.gain[c], dl.gain[c]);
          copy_f32(lw.forget[c], dl.forget[c]);
        }
      }
    }

    // Upload optional per-request dynamic LoRA adapters (A + scale-folded B, FP32) into one UMA buffer.
    dev_dyn_loras_.clear();
    if (num_dyn_loras_ > 0 && max_dyn_lora_rank_ > 0) {
      if (!k_.dyn_lora_down || !k_.dyn_lora_up_add) {
        err = "HSACO missing Hearth dynamic LoRA kernels (recompile catalyst_hearth_kernels.hip)";
        return false;
      }
      dev_dyn_loras_.resize(static_cast<size_t>(arch_.n_layers));
      size_t dyn_off = 0;
      auto plan_dyn = [&](const std::vector<float>& vec, uint64_t& out_off) {
        dyn_off = hearth_detail::align_up(dyn_off, 256u);
        out_off = static_cast<uint64_t>(dyn_off);
        dyn_off += vec.size() * sizeof(float);
      };
      for (int32_t l = 0; l < arch_.n_layers; ++l) {
        for (size_t p = 0; p < 4u; ++p) {
          const auto& hp = host_dyn_loras_[static_cast<size_t>(l)][p];
          if (hp.rank <= 0) continue;
          auto& dp = dev_dyn_loras_[static_cast<size_t>(l)][p];
          dp.rank = hp.rank;
          plan_dyn(hp.a_f32, dp.a_va);
          plan_dyn(hp.b_scaled_f32, dp.b_va);
        }
      }
      if (dyn_off > 0) {
        if (!gpu_alloc(std::max<size_t>(4096u, dyn_off), 2ull << 20, dyn_lora_buf_, err)) {
          return false;
        }
        auto copy_dyn = [&](const std::vector<float>& vec, uint64_t& va_field) {
          const size_t off_b = static_cast<size_t>(va_field);
          std::memcpy(buf_bytes(dyn_lora_buf_) + off_b, vec.data(), vec.size() * sizeof(float));
          va_field = buf_va(dyn_lora_buf_) + static_cast<uint64_t>(off_b);
        };
        for (int32_t l = 0; l < arch_.n_layers; ++l) {
          for (size_t p = 0; p < 4u; ++p) {
            const auto& hp = host_dyn_loras_[static_cast<size_t>(l)][p];
            if (hp.rank <= 0) continue;
            auto& dp = dev_dyn_loras_[static_cast<size_t>(l)][p];
            copy_dyn(hp.a_f32, dp.a_va);
            copy_dyn(hp.b_scaled_f32, dp.b_va);
          }
        }
      }
      host_dyn_loras_.clear();
    }

    // YaRN inv_freq table.
    if (!gpu_alloc(4096u, 4096u, yarn_freq_buf_, err)) return false;
    std::memcpy(buf_cpu(yarn_freq_buf_), yarn_inv_freq_.data(), sizeof(yarn_inv_freq_));

    // SWA-128 ring pool (FP16 K & V).
    const size_t swa_half_bytes = swa_kv_bytes_ / 2u;
    if (!gpu_alloc(swa_half_bytes, 2ull << 20, swa_k_buf_, err)) return false;
    if (!gpu_alloc(swa_half_bytes, 2ull << 20, swa_v_buf_, err)) return false;

    // Huge shared Global Paged KV pool (FP16 / TQ8 / TQ4; includes per-pass KV on looped layers).
    const size_t total_head_slots =
        static_cast<size_t>(n_glob_kv_slots_) * static_cast<size_t>(total_global_pages_) *
        static_cast<size_t>(arch_.n_kv_heads) * static_cast<size_t>(opts_.kv_page_tokens);
    const size_t head_payload =
        tq_kv::kv_head_payload_bytes(opts_.global_kv_quant, arch_.head_dim);
#if defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL
    if (opts_.elastic_global_kv) {
      const size_t page_bytes = size_t(arch_.n_kv_heads) * opts_.kv_page_tokens * head_payload;
      if (!kv_bands_.init(*kfd_, glob_k_buf_, glob_v_buf_, n_glob_kv_slots_,
                          total_global_pages_, page_bytes, err)) return false;
    } else if (!gpu_alloc(total_head_slots * head_payload, 2ull << 20, glob_k_buf_, err) ||
               !gpu_alloc(total_head_slots * head_payload, 2ull << 20, glob_v_buf_, err)) {
      return false;
    }
    if (opts_.global_kv_quant != tq_kv::VellumKvQuantMode::FP16) {
      const size_t scale_page_bytes =
          static_cast<size_t>(arch_.n_kv_heads) * static_cast<size_t>(opts_.kv_page_tokens) * sizeof(uint16_t);
      if (opts_.elastic_global_kv &&
          catalyst::KvBands::valid_alignment(total_global_pages_, scale_page_bytes,
                                             catalyst::KvBands::pages_per_band)) {
        if (!kv_scale_bands_.init(*kfd_, glob_k_sc_buf_, glob_v_sc_buf_, n_glob_kv_slots_,
                                  total_global_pages_, scale_page_bytes, err)) {
          return false;
        }
        scales_banded_ = true;
      } else {
        if (!gpu_alloc(total_head_slots * sizeof(uint16_t), 2ull << 20, glob_k_sc_buf_, err)) {
          return false;
        }
        if (!gpu_alloc(total_head_slots * sizeof(uint16_t), 2ull << 20, glob_v_sc_buf_, err)) {
          return false;
        }
      }
    }
#elif defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL
    if (opts_.elastic_global_kv) {
      const size_t page_all_layers_bytes =
          static_cast<size_t>(n_glob_kv_slots_) * static_cast<size_t>(arch_.n_kv_heads) *
          static_cast<size_t>(opts_.kv_page_tokens) * head_payload;
      if (!metal_kv_pool_.init(
              metal_dev_, total_global_pages_, page_all_layers_bytes,
              [this](const catalyst_metal::MetalUmaAlloc& k, const catalyst_metal::MetalUmaAlloc& v) {
                glob_k_buf_ = k;
                glob_v_buf_ = v;
                invalidate_rings();
              },
              err)) {
        return false;
      }
      if (opts_.global_kv_quant != tq_kv::VellumKvQuantMode::FP16) {
        const size_t scale_all_layers_bytes =
            static_cast<size_t>(n_glob_kv_slots_) * static_cast<size_t>(arch_.n_kv_heads) *
            static_cast<size_t>(opts_.kv_page_tokens) * sizeof(uint16_t);
        if (!metal_kv_scale_pool_.init(
                metal_dev_, total_global_pages_, scale_all_layers_bytes,
                [this](const catalyst_metal::MetalUmaAlloc& k, const catalyst_metal::MetalUmaAlloc& v) {
                  glob_k_sc_buf_ = k;
                  glob_v_sc_buf_ = v;
                  invalidate_rings();
                },
                err)) {
          return false;
        }
        scales_banded_ = true;
      }
    } else {
      if (!gpu_alloc(total_head_slots * head_payload, 2ull << 20, glob_k_buf_, err) ||
          !gpu_alloc(total_head_slots * head_payload, 2ull << 20, glob_v_buf_, err)) {
        return false;
      }
      if (opts_.global_kv_quant != tq_kv::VellumKvQuantMode::FP16) {
        if (!gpu_alloc(total_head_slots * sizeof(uint16_t), 2ull << 20, glob_k_sc_buf_, err) ||
            !gpu_alloc(total_head_slots * sizeof(uint16_t), 2ull << 20, glob_v_sc_buf_, err)) {
          return false;
        }
      }
    }
#endif

    // Page table [max_slots * max_pages_per_slot].
    const size_t pt_bytes =
        static_cast<size_t>(opts_.max_slots) * static_cast<size_t>(max_pages_per_slot_) * sizeof(int32_t);
    if (!gpu_alloc(std::max<size_t>(4096u, pt_bytes), 4096u, page_table_buf_, err)) {
      return false;
    }
    std::fill_n(static_cast<int32_t*>(buf_cpu(page_table_buf_)),
                static_cast<size_t>(opts_.max_slots) * static_cast<size_t>(max_pages_per_slot_),
                -1);

    // Scratch activation buffers (supports up to M_max = 2176 rows in one frame!).
    max_decode_splits_ = 16;
    max_decode_rows_cap_ = std::max<int32_t>(
        256, opts_.max_slots * kHearthMaxVerifyRowsPerOwner + kHearthMaxPrefillOwners);
    max_frame_rows_ = std::max<int32_t>(
        kHearthMaxPurePrefillRows + 128, kHearthMaxMixedPrefillRows + max_decode_rows_cap_);
    const size_t M = static_cast<size_t>(max_frame_rows_);
    const size_t D = static_cast<size_t>(arch_.hidden);
    const size_t I = static_cast<size_t>(arch_.inter);
    const size_t Qdim = static_cast<size_t>(arch_.n_q_heads) * static_cast<size_t>(arch_.head_dim);
    const size_t KVdim = static_cast<size_t>(arch_.n_kv_heads) * static_cast<size_t>(arch_.head_dim);

    size_t off = 0;
    auto carve = [&](size_t bytes, size_t& out_off) {
      off = hearth_detail::align_up(off, 256u);
      out_off = off;
      off += bytes;
    };
    carve(M * sizeof(int32_t), sc_.tokens_off);
    carve(M * sizeof(int32_t), sc_.row_adapter_off);
    carve(M * sizeof(hearth_kernels::HearthRowMeta), sc_.row_meta_off);
    carve(M * sizeof(hearth_kernels::HearthPrefillTile), sc_.prefill_tiles_off);
    carve(M * sizeof(int32_t), sc_.logit_row_idx_off);
    carve(M * D * sizeof(float), sc_.h_off);
    carve(M * D * sizeof(float), sc_.h_norm_off);
    carve(M * D * sizeof(uint16_t), sc_.h_norm_bf16_off);
    carve(M * D * sizeof(int8_t), sc_.h_norm_q8_qs_off);
    carve(M * (D / 32u) * sizeof(float), sc_.h_norm_q8_d_off);
    carve(M * (D / 2u) * sizeof(uint32_t), sc_.h_norm_fp16_paired_off);
    carve(M * Qdim * sizeof(float), sc_.q_off);
    carve(M * KVdim * sizeof(float), sc_.k_off);
    carve(M * KVdim * sizeof(float), sc_.v_off);
    carve(M * Qdim * sizeof(float), sc_.attn_o_off);
    carve(M * Qdim * sizeof(uint16_t), sc_.attn_o_bf16_off);
    carve(M * Qdim * sizeof(int8_t), sc_.attn_o_q8_qs_off);
    carve(M * (Qdim / 32u) * sizeof(float), sc_.attn_o_q8_d_off);
    carve(static_cast<size_t>(max_decode_rows_cap_) * arch_.n_q_heads * max_decode_splits_ * 64u * sizeof(float),
          sc_.split_o_off);
    carve(static_cast<size_t>(max_decode_rows_cap_) * arch_.n_q_heads * max_decode_splits_ * 2u * sizeof(float),
          sc_.split_ml_off);
    carve(M * static_cast<size_t>(arch_.n_experts) * sizeof(float), sc_.router_logits_off);
    carve(M * 4u * sizeof(int32_t), sc_.topk_ids_off);
    carve(M * 4u * sizeof(float), sc_.topk_weights_off);
    carve((M * 4u + 128u) * sizeof(hearth_kernels::HearthMoeTicket), sc_.tickets_off);
    carve(M * 4u * sizeof(int32_t), sc_.bucket_tok_off);
    carve(M * 4u * sizeof(int32_t), sc_.bucket_slot_off);
    carve(256u, sc_.num_tickets_off);
    carve(M * 4u * I * sizeof(float), sc_.moe_mid_f32_off);
    carve(M * 4u * I * sizeof(uint16_t), sc_.moe_mid_bf16_off);
    carve(M * 4u * D * sizeof(float), sc_.moe_down_off);
    carve(static_cast<size_t>(max_decode_rows_cap_) * D * sizeof(float), sc_.logit_h_off);
    carve(static_cast<size_t>(max_decode_rows_cap_) * D * sizeof(float), sc_.logit_h_norm_off);
    carve(static_cast<size_t>(max_decode_rows_cap_) * D * sizeof(uint16_t), sc_.logit_h_norm_bf16_off);
    carve(static_cast<size_t>(max_decode_rows_cap_) * D * sizeof(int8_t), sc_.logit_h_norm_q8_qs_off);
    carve(static_cast<size_t>(max_decode_rows_cap_) * (D / 32u) * sizeof(float), sc_.logit_h_norm_q8_d_off);
    carve(static_cast<size_t>(max_decode_rows_cap_) * sizeof(int32_t), sc_.argmax_ids_off);
    if (loop_active_) {
      const size_t S = static_cast<size_t>(loop_sidecar_.end - loop_sidecar_.start);
      const size_t R = static_cast<size_t>(loop_sidecar_.rank);
      carve(M * D * sizeof(float), sc_.loop_prelude_off);
      carve(S * M * D * sizeof(float), sc_.loop_states_a_off);
      carve(S * M * D * sizeof(float), sc_.loop_states_b_off);
      carve(4u * M * D * sizeof(float), sc_.loop_msgs_off);
      carve(M * 2u * D * sizeof(float), sc_.loop_cat_off);
      carve(M * R * sizeof(float), sc_.loop_z_off);
      carve(M * D * sizeof(float), sc_.loop_x_ctrl_off);
    }
    if (max_dyn_lora_rank_ > 0) {
      carve(M * static_cast<size_t>(max_dyn_lora_rank_) * sizeof(float), sc_.dyn_lora_z_off);
    }

    if (!gpu_alloc(off, 2ull << 20, scratch_buf_, err)) return false;

    // Pinned coherent logits output buffer (up to 256+ logit rows x 201088 vocab).
    const size_t logit_bytes =
        static_cast<size_t>(max_decode_rows_cap_) * static_cast<size_t>(arch_.vocab_size) * sizeof(float);
    if (!gpu_alloc(logit_bytes, 2ull << 20, logits_buf_, err)) return false;

#if defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL
    // Dynamic kernarg ring buffer (4 MiB holds >8000 kernel argument blocks).
    if (!gpu_alloc(4ull << 20, 4096u, kernarg_ring_buf_, err)) return false;
#endif
    return true;
  }

  bool forward_catalyst_gpu(
      const HearthMixedFrame& frame,
      HearthForwardOutput& out,
      std::string& err) {
    const int32_t M_decode = frame.total_decode_rows();
    const int32_t M_prefill = frame.total_prefill_rows();
    const int32_t M_total = M_decode + M_prefill;
    const int32_t M_logit = frame.total_logit_rows();
    if (M_total > max_frame_rows_ || M_decode > max_decode_rows_cap_ ||
        M_logit > max_decode_rows_cap_) {
      err = "HearthMixedFrame exceeds allocated scratch rows";
      return false;
    }

    // 1. Populate tokens, row_adapter_ids, row_meta, prefill_tiles, and logit_row_indices in coherent scratch.
    auto* tok_ptr = reinterpret_cast<int32_t*>(buf_bytes(scratch_buf_) + sc_.tokens_off);
    auto* aid_ptr = reinterpret_cast<int32_t*>(buf_bytes(scratch_buf_) + sc_.row_adapter_off);
    auto* meta_ptr =
        reinterpret_cast<hearth_kernels::HearthRowMeta*>(buf_bytes(scratch_buf_) + sc_.row_meta_off);
    auto* tile_ptr = reinterpret_cast<hearth_kernels::HearthPrefillTile*>(
        buf_bytes(scratch_buf_) + sc_.prefill_tiles_off);
    auto* lidx_ptr = reinterpret_cast<int32_t*>(buf_bytes(scratch_buf_) + sc_.logit_row_idx_off);

    int32_t r = 0;
    int32_t l_out = 0;
    int32_t max_dec_pos = 0;
    bool any_dyn_lora = false;
    for (int32_t i = 0; i < frame.decode_owners; ++i) {
      const auto& d = frame.decode[static_cast<size_t>(i)];
      if (d.adapter_id < 0 || d.adapter_id > num_dyn_loras_) {
        err = "decode span adapter_id=" + std::to_string(d.adapter_id) +
              " out of range [0, " + std::to_string(num_dyn_loras_) + "]";
        return false;
      }
      if (d.adapter_id > 0) any_dyn_lora = true;
      for (int32_t j = 0; j < d.n_rows; ++j) {
        tok_ptr[r] = d.tokens[static_cast<size_t>(j)];
        aid_ptr[r] = d.adapter_id;
        meta_ptr[r] = {d.slot, d.first_pos + j, 0, 0};
        max_dec_pos = std::max(max_dec_pos, d.first_pos + j);
        if (d.emit_all_logits || j == d.n_rows - 1) lidx_ptr[l_out++] = r;
        ++r;
      }
    }
    int32_t num_prefill_tiles = 0;
    for (int32_t i = 0; i < frame.prefill_owners; ++i) {
      const auto& p = frame.prefill[static_cast<size_t>(i)];
      if (p.adapter_id < 0 || p.adapter_id > num_dyn_loras_) {
        err = "prefill span adapter_id=" + std::to_string(p.adapter_id) +
              " out of range [0, " + std::to_string(num_dyn_loras_) + "]";
        return false;
      }
      if (p.adapter_id > 0) any_dyn_lora = true;
      const int32_t span_start = r;
      for (int32_t j = 0; j < p.n_rows; ++j) {
        tok_ptr[r] = p.tokens[static_cast<size_t>(j)];
        aid_ptr[r] = p.adapter_id;
        meta_ptr[r] = {p.slot, p.first_pos + j, 1, 0};
        ++r;
      }
      for (int32_t off = 0; off < p.n_rows; off += 64) {
        tile_ptr[num_prefill_tiles++] = {
            span_start + off, std::min(64, p.n_rows - off), p.slot, p.first_pos + off};
      }
      if (p.emit_last_logit) lidx_ptr[l_out++] = r - 1;
    }

    const int32_t glob_splits =
        (max_dec_pos < 512) ? 1 : ((max_dec_pos < 4096) ? 4 : ((max_dec_pos < 16384) ? 8 : 16));

    // Check pre-baked ring cache for hot low-M pure decode frames (M<=32).
    // High-M ragged speculative shapes (M=33..448) vary every step and run >150ms,
    // so dynamic burst avoids 512 KiB KFD ioctl allocation stalls on new M values.
    const bool can_prebake =
        opts_.enable_aql_rings && vis_scatter_n_ == 0 && M_prefill == 0 && M_decode > 0 &&
        M_decode <= 32 && M_decode == M_logit;
    const uint64_t ring_key =
        (static_cast<uint64_t>(M_decode) << 16u) | static_cast<uint64_t>(glob_splits) |
        (any_dyn_lora ? (1ull << 32u) : 0ull);

    std::atomic_thread_fence(std::memory_order_release);

#if defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL
    if (can_prebake) {
      auto it = prebaked_decode_rings_.find(ring_key);
      if (it == prebaked_decode_rings_.end()) {
        catalyst::PrebakedAqlSequence seq{};
        if (!build_frame_sequence(M_decode, 0, M_logit, 0, glob_splits, any_dyn_lora,
                                  /*prebaked=*/true, &seq, nullptr, err)) {
          return false;
        }
        it = prebaked_decode_rings_.emplace(ring_key, std::move(seq)).first;
      }
      if (!kfd_->submit_prebaked(it->second, /*wait_completion=*/true, err)) return false;
      out.ring_replayed = true;
    } else {
      std::vector<catalyst::AqlKernelDispatchPacket> pkts;
      pkts.reserve(768);
      if (!build_frame_sequence(
              M_decode, M_prefill, M_logit, num_prefill_tiles, glob_splits, any_dyn_lora,
              /*prebaked=*/false, nullptr, &pkts, err)) {
        return false;
      }
      if (!kfd_->submit_raw_burst(pkts, /*wait_completion=*/true, err)) return false;
      out.ring_replayed = false;
    }
#elif defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL
    if (can_prebake) {
      auto it = prebaked_decode_rings_.find(ring_key);
      if (it == prebaked_decode_rings_.end()) {
        catalyst_metal::PrebakedMetalSequence seq{};
        if (!build_frame_sequence(M_decode, 0, M_logit, 0, glob_splits, any_dyn_lora,
                                  /*prebaked=*/true, &seq, err)) {
          return false;
        }
        it = prebaked_decode_rings_.emplace(ring_key, std::move(seq)).first;
      }
      if (!metal_dev_.replay_sequence(it->second, /*wait_completion=*/true, err)) return false;
      out.ring_replayed = true;
    } else {
      catalyst_metal::PrebakedMetalSequence seq{};
      seq.dispatches.reserve(768);
      if (!build_frame_sequence(
              M_decode, M_prefill, M_logit, num_prefill_tiles, glob_splits, any_dyn_lora,
              /*prebaked=*/false, &seq, err)) {
        return false;
      }
      if (!metal_dev_.replay_sequence(seq, /*wait_completion=*/true, err)) return false;
      out.ring_replayed = false;
    }
#endif

    std::atomic_thread_fence(std::memory_order_acquire);
    out.logits = std::span<float>(
        static_cast<float*>(buf_cpu(logits_buf_)),
        static_cast<size_t>(M_logit) * static_cast<size_t>(arch_.vocab_size));
    out.argmax_ids = (M_logit > 0)
        ? std::span<const int32_t>(
              reinterpret_cast<const int32_t*>(buf_bytes(scratch_buf_) + sc_.argmax_ids_off),
              static_cast<size_t>(M_logit))
        : std::span<const int32_t>{};
    return true;
  }

  bool build_frame_sequence(
      int32_t M_decode,
      int32_t M_prefill,
      int32_t M_logit,
      int32_t num_prefill_tiles,
      int32_t glob_splits,
      bool any_dyn_lora,
      bool prebaked,
#if defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL
      catalyst::PrebakedAqlSequence* out_seq,
      std::vector<catalyst::AqlKernelDispatchPacket>* out_pkts,
#elif defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL
      catalyst_metal::PrebakedMetalSequence* out_seq,
#endif
      std::string& err) {
    const int32_t M = M_decode + M_prefill;
    const int32_t D = arch_.hidden;
    const int32_t I = arch_.inter;
    const int32_t Qdim = arch_.n_q_heads * arch_.head_dim;
    const int32_t KVdim = arch_.n_kv_heads * arch_.head_dim;
    const int32_t kv_qmode = static_cast<int32_t>(opts_.global_kv_quant);
#if defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL
    // Metal has no int8 sdot4: hardware simdgroup_half8x8 WMMA16 beats scalar q8_0_gemv_multi 2-5x for M>=5
    // while M=2..4 stays faster on q8_0_gemv_multi (avoids 16-row tile zero-padding).
    const bool use_wmma_dense = (k_.q8_wmma16 != nullptr && M >= 5) || (M >= 17) || (num_prefill_tiles > 0);
#else
    const bool use_wmma_dense = (M >= 17) || (num_prefill_tiles > 0);
#endif
    const int32_t wmma32_moe_thresh = []() {
      if (const char* env = std::getenv("KPS_HEARTH_WMMA32_MOE_M")) {
        const int v = std::atoi(env);
        if (v >= 8 && v <= 4096) return v;
      }
#if defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL
      return 65;
#else
      return 96;
#endif
    }();
    const int32_t wmma64_moe_thresh = []() {
      if (const char* env = std::getenv("KPS_HEARTH_WMMA_MOE_M")) {
        const int v = std::atoi(env);
        if (v >= 8 && v <= 4096) return v;
      }
#if defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL
      // Metal M3/M4/M5: zero-spill K_TILE=64 wmma32 outperforms wmma64 across all M.
      return 4096;
#else
      return 1024;
#endif
    }();
    const bool use_wmma64_moe = (M >= wmma64_moe_thresh);
    const bool use_wmma32_moe = (!use_wmma64_moe && M >= wmma32_moe_thresh);
    const bool use_wmma_moe = (use_wmma32_moe || use_wmma64_moe);
    const int32_t moe_tile_max = use_wmma64_moe ? 64 : (use_wmma32_moe ? 32 : 8);
    const int32_t moe_max_tickets =
        std::min(M * 4, arch_.n_experts + (M * 4) / moe_tile_max);

    auto sc_va = [&](size_t off) -> uint64_t { return buf_va(scratch_buf_) + off; };

#if defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL
    uint8_t* ka_host = nullptr;
    uint64_t ka_va = 0;
    size_t ka_cap = 0;
    size_t ka_off = 0;

    if (prebaked) {
      constexpr size_t kPrebakeSlab = 512u * 1024u;
      if (!kfd_->alloc_coherent_uma(kPrebakeSlab, 4096u, out_seq->owned_kernarg_slab, err)) {
        return false;
      }
      out_seq->bind_owned_slab();
      ka_host = out_seq->slab_host_ptr;
      ka_va = out_seq->slab_dev_va;
      ka_cap = out_seq->slab_bytes;
    } else {
      ka_host = kernarg_ring_buf_.cpu_bytes();
      ka_va = kernarg_ring_buf_.va;
      ka_cap = kernarg_ring_buf_.size;
    }

    const auto hctx = kfd_->hidden_kernarg_context();

    auto emit = [&](const GpuKernel* ki,
                    uint32_t gx, uint32_t gy, uint32_t gz,
                    uint16_t bx, uint16_t by, uint16_t bz,
                    auto&& pack_fn) -> bool {
      const size_t align = std::max<size_t>(16u, ki->kernarg_segment_align);
      ka_off = hearth_detail::align_up(ka_off, align);
      if (ka_off + ki->kernarg_segment_size > ka_cap) {
        err = "Hearth kernarg slab overflow";
        return false;
      }
      GpuArgPacker kp(*ki, std::span<uint8_t>(ka_host + ka_off, ki->kernarg_segment_size));
      if (!pack_fn(kp)) return false;
      if (!kp.finalize(gx, gy, gz, bx, by, bz, err, hctx)) return false;

      catalyst::AqlKernelDispatchPacket pkt{};
      if (!kfd_->make_dispatch_packet(
              hsaco_, *ki, ka_va + ka_off, gx, gy, gz, bx, by, bz, pkt, err)) {
        return false;
      }
      if (prebaked) {
        out_seq->dispatches.push_back({pkt, ka_off, ki->kernarg_segment_size});
      } else {
        out_pkts->push_back(pkt);
      }
      ka_off += ki->kernarg_segment_size;
      return true;
    };
#elif defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL
    (void)prebaked;
    catalyst_metal::MetalArgPacker mpacker;
    auto emit = [&](const GpuKernel* ki,
                    uint32_t gx, uint32_t gy, uint32_t gz,
                    uint16_t bx, uint16_t by, uint16_t bz,
                    auto&& pack_fn) -> bool {
      if (!ki || !ki->valid()) {
        err = "Hearth Metal null kernel info";
        return false;
      }
      mpacker.reset();
      GpuArgPacker kp{mpacker};
      if (!pack_fn(kp)) return false;
      mpacker.finalize();
      const uint32_t arg_off = static_cast<uint32_t>(out_seq->arg_blob.size());
      const uint32_t arg_sz = static_cast<uint32_t>(mpacker.size());
      out_seq->arg_blob.insert(out_seq->arg_blob.end(), mpacker.data(), mpacker.data() + arg_sz);
      out_seq->dispatches.push_back(catalyst_metal::MetalDispatch{
          ki, gx, gy, gz, bx, by, bz, arg_off, arg_sz, /*barrier=*/true});
      return true;
    };
#endif

    // 1. Token embedding lookup.
    if (!emit(k_.embed_q8, (D + 127) / 128, M, 1, 128, 1, 1, [&](GpuArgPacker& kp) {
          return kp.push_ptr(dev_token_embd_, err) &&
                 kp.push_ptr(sc_va(sc_.tokens_off), err) &&
                 kp.push_ptr(sc_va(sc_.h_off), err) &&
                 kp.push<int32_t>(M, err) &&
                 kp.push<int32_t>(D, err) &&
                 kp.push<int32_t>(arch_.vocab_size, err);
        })) {
      return false;
    }

    // 1b. Optional Biweave post-embed_q8 vision/audio row scatter (zero-overhead skip when vis_scatter_n_ == 0).
    if (vis_scatter_n_ > 0 && k_.vis_scatter_rows_f32 != nullptr) {
      if (!biweave_embed_overrides_.validate_bounds(M, err)) {
        clear_pending_embed_overrides();
        return false;
      }
      const int32_t vn = vis_scatter_n_;
      if (!emit(k_.vis_scatter_rows_f32, static_cast<uint32_t>(vn), 1, 1, 256, 1, 1,
                [&](GpuArgPacker& kp) {
                  return kp.push_ptr(buf_va(vis_scatter_buf_), err) &&
                         kp.push_ptr(buf_va(vis_scatter_rows_buf_), err) &&
                         kp.push_ptr(sc_va(sc_.h_off), err) &&
                         kp.push<int32_t>(vn, err) &&
                         kp.push<int32_t>(D, err) &&
                         kp.push<int32_t>(M, err);
                })) {
        clear_pending_embed_overrides();
        return false;
      }
      clear_pending_embed_overrides();
    }

    // 2. All Transformer visits (bare: 36 layers; loop sidecar: prelude + passes * [start, end) + tail).
    const bool fuse_final_norm = (M_logit > 0 && M_logit == M && M_prefill == 0);
#if defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL
    const bool use_wmma_unembed = (k_.q8_wmma16 != nullptr && M_logit >= 4) || (M_logit >= 17);
#else
    const bool use_wmma_unembed = (M_logit >= 17);
#endif
    const bool use_iu8_wmma64_qkv = (k_.q8_iu8_wmma64 != nullptr && use_wmma_dense && M >= 17);
    const bool use_iu8_wmma64_unembed = (k_.q8_iu8_wmma64 != nullptr && use_wmma_unembed && M_logit >= 17);
    const bool qkv_needs_q8 = (!use_wmma_dense || use_iu8_wmma64_qkv);
    const bool qkv_needs_bf16 = (use_wmma_dense && !use_iu8_wmma64_qkv);
    const bool unembed_needs_q8 = (!use_wmma_unembed || use_iu8_wmma64_unembed);
    const bool unembed_needs_bf16 = (use_wmma_unembed && !use_iu8_wmma64_unembed);
    const int32_t loop_S = loop_active_ ? (loop_sidecar_.end - loop_sidecar_.start) : 0;
    const int32_t loop_R = loop_active_ ? loop_sidecar_.rank : 0;
    uint64_t prev_states_va = loop_active_ ? sc_va(sc_.loop_states_a_off) : 0ull;
    uint64_t cur_states_va = loop_active_ ? sc_va(sc_.loop_states_b_off) : 0ull;

    auto emit_q8_single = [&](uint64_t Wq, uint64_t Wd, int32_t drs, uint64_t B,
                              uint64_t Y, int32_t N_out) -> bool {
      if (M == 1 && !use_wmma_dense) {
        const bool fast16 = (k_.q8_gemv_m1_fast != nullptr);
        const auto* kn = fast16 ? k_.q8_gemv_m1_fast : k_.q8_gemv_m1;
        const uint32_t gx = fast16 ? static_cast<uint32_t>((N_out + 15) / 16)
                                   : static_cast<uint32_t>((N_out + 7) / 8);
        return emit(kn, gx, 1, 1, 128, 1, 1, [&](GpuArgPacker& kp) {
          return kp.push_ptr(Wq, err) && kp.push_ptr(Wd, err) && kp.push<int32_t>(drs, err) &&
                 kp.push_ptr(B, err) &&
                 kp.push_ptr(sc_va(sc_.h_norm_q8_qs_off), err) &&
                 kp.push_ptr(sc_va(sc_.h_norm_q8_d_off), err) &&
                 kp.push_ptr(Y, err) && kp.push<int32_t>(N_out, err) &&
                 kp.push<int32_t>(D, err) && kp.push<int32_t>(0, err);
        });
      }
      if (!use_wmma_dense) {
        if (k_.q8_iu8_wmma16 != nullptr && M >= 5 && M <= 16) {
          return emit(k_.q8_iu8_wmma16, (N_out + 31) / 32, (M + 15) / 16, 1, 64, 1, 1, [&](GpuArgPacker& kp) {
            return kp.push_ptr(Wq, err) && kp.push_ptr(Wd, err) && kp.push<int32_t>(drs, err) &&
                   kp.push_ptr(B, err) &&
                   kp.push_ptr(sc_va(sc_.h_norm_q8_qs_off), err) &&
                   kp.push_ptr(sc_va(sc_.h_norm_q8_d_off), err) &&
                   kp.push_ptr(Y, err) && kp.push<int32_t>(M, err) &&
                   kp.push<int32_t>(N_out, err) && kp.push<int32_t>(D, err) && kp.push<int32_t>(0, err);
          });
        }
        return emit(k_.q8_gemv, (N_out + 3) / 4, 1, 1, 128, 1, 1, [&](GpuArgPacker& kp) {
          return kp.push_ptr(Wq, err) && kp.push_ptr(Wd, err) && kp.push<int32_t>(drs, err) &&
                 kp.push_ptr(B, err) &&
                 kp.push_ptr(sc_va(sc_.h_norm_q8_qs_off), err) &&
                 kp.push_ptr(sc_va(sc_.h_norm_q8_d_off), err) &&
                 kp.push_ptr(Y, err) && kp.push<int32_t>(M, err) &&
                 kp.push<int32_t>(N_out, err) && kp.push<int32_t>(D, err) && kp.push<int32_t>(0, err);
        });
      }
      if (use_iu8_wmma64_qkv) {
        return emit(k_.q8_iu8_wmma64, (N_out + 63) / 64, (M + 63) / 64, 1, 128, 1, 1, [&](GpuArgPacker& kp) {
          return kp.push_ptr(Wq, err) && kp.push_ptr(Wd, err) && kp.push<int32_t>(drs, err) &&
                 kp.push_ptr(B, err) &&
                 kp.push_ptr(sc_va(sc_.h_norm_q8_qs_off), err) &&
                 kp.push_ptr(sc_va(sc_.h_norm_q8_d_off), err) &&
                 kp.push_ptr(Y, err) && kp.push<int32_t>(M, err) &&
                 kp.push<int32_t>(N_out, err) && kp.push<int32_t>(D, err) && kp.push<int32_t>(0, err);
        });
      }
      const bool use16 = (k_.q8_wmma16 != nullptr && M <= 16);
      const bool use32 = (!use16 && k_.q8_wmma32 != nullptr && M <= 32);
      const auto* kn = use16 ? k_.q8_wmma16 : (use32 ? k_.q8_wmma32 : k_.q8_wmma);
      const uint32_t gy = use16 ? 1u
                                : (use32 ? static_cast<uint32_t>((M + 31) / 32)
                                         : static_cast<uint32_t>((M + 63) / 64));
      return emit(kn, (N_out + 63) / 64, gy, 1, 128, 1, 1, [&](GpuArgPacker& kp) {
        return kp.push_ptr(Wq, err) && kp.push_ptr(Wd, err) && kp.push<int32_t>(drs, err) &&
               kp.push_ptr(B, err) && kp.push_ptr(sc_va(sc_.h_norm_bf16_off), err) &&
               kp.push_ptr(Y, err) && kp.push<int32_t>(M, err) &&
               kp.push<int32_t>(N_out, err) && kp.push<int32_t>(D, err) && kp.push<int32_t>(0, err);
      });
    };

    auto emit_loop_ctrl = [&](const DevLoopLayerPtrs& ll, int32_t site, uint64_t x_va, uint64_t out_va) -> bool {
      const uint64_t msg_va = sc_va(sc_.loop_msgs_off) +
                              static_cast<uint64_t>(site) * static_cast<uint64_t>(M) *
                                  static_cast<uint64_t>(D) * sizeof(float);
      const bool down_ok = (k_.loop_ctrl_down_fused != nullptr)
          ? emit(k_.loop_ctrl_down_fused, loop_R, M, 1, 128, 1, 1, [&](GpuArgPacker& kp) {
              return kp.push_ptr(x_va, err) && kp.push_ptr(msg_va, err) &&
                     kp.push_ptr(ll.down[static_cast<size_t>(site)], err) &&
                     kp.push_ptr(sc_va(sc_.loop_z_off), err) &&
                     kp.push<int32_t>(M, err) && kp.push<int32_t>(loop_R, err) &&
                     kp.push<int32_t>(D, err) && kp.push<float>(1e-6f, err);
            })
          : (emit(k_.loop_ctrl_prep, M, 1, 1, 256, 1, 1, [&](GpuArgPacker& kp) {
               return kp.push_ptr(x_va, err) && kp.push_ptr(msg_va, err) &&
                      kp.push_ptr(sc_va(sc_.loop_cat_off), err) &&
                      kp.push<int32_t>(M, err) && kp.push<int32_t>(D, err) &&
                      kp.push<float>(1e-6f, err);
             }) &&
             emit(k_.loop_ctrl_down, loop_R, M, 1, 128, 1, 1, [&](GpuArgPacker& kp) {
               return kp.push_ptr(sc_va(sc_.loop_cat_off), err) &&
                      kp.push_ptr(ll.down[static_cast<size_t>(site)], err) &&
                      kp.push_ptr(sc_va(sc_.loop_z_off), err) &&
                      kp.push<int32_t>(M, err) && kp.push<int32_t>(loop_R, err) &&
                      kp.push<int32_t>(2 * D, err);
             }));
      return down_ok &&
             emit(k_.loop_ctrl_apply, (D + 3) / 4, M, 1, 128, 1, 1, [&](GpuArgPacker& kp) {
               return kp.push_ptr(x_va, err) && kp.push_ptr(msg_va, err) &&
                      kp.push_ptr(sc_va(sc_.loop_z_off), err) &&
                      kp.push_ptr(ll.gain[static_cast<size_t>(site)], err) &&
                      kp.push_ptr(ll.forget[static_cast<size_t>(site)], err) &&
                      kp.push_ptr(out_va, err) &&
                      kp.push<int32_t>(M, err) && kp.push<int32_t>(D, err) &&
                      kp.push<int32_t>(loop_R, err);
             });
    };

    auto emit_dyn_lora = [&](int32_t layer, int32_t proj_idx, uint64_t x_va, uint64_t y_va,
                             int32_t K, int32_t N) -> bool {
      if (!any_dyn_lora || num_dyn_loras_ <= 0 ||
          static_cast<size_t>(layer) >= dev_dyn_loras_.size()) {
        return true;
      }
      const auto& dp = dev_dyn_loras_[static_cast<size_t>(layer)][static_cast<size_t>(proj_idx)];
      if (dp.rank <= 0) return true;
      return emit(k_.dyn_lora_down, dp.rank, M, 1, 128, 1, 1, [&](GpuArgPacker& kp) {
               return kp.push_ptr(x_va, err) && kp.push_ptr(dp.a_va, err) &&
                      kp.push_ptr(sc_va(sc_.row_adapter_off), err) &&
                      kp.push_ptr(sc_va(sc_.dyn_lora_z_off), err) &&
                      kp.push<int32_t>(M, err) && kp.push<int32_t>(dp.rank, err) &&
                      kp.push<int32_t>(K, err) && kp.push<int32_t>(num_dyn_loras_, err);
             }) &&
             emit(k_.dyn_lora_up_add, (N + 3) / 4, M, 1, 128, 1, 1, [&](GpuArgPacker& kp) {
               return kp.push_ptr(sc_va(sc_.dyn_lora_z_off), err) && kp.push_ptr(dp.b_va, err) &&
                      kp.push_ptr(sc_va(sc_.row_adapter_off), err) && kp.push_ptr(y_va, err) &&
                      kp.push<int32_t>(M, err) && kp.push<int32_t>(N, err) &&
                      kp.push<int32_t>(dp.rank, err) && kp.push<int32_t>(num_dyn_loras_, err);
             });
    };

    for (size_t vi = 0; vi < visits_.size(); ++vi) {
      const auto& v = visits_[vi];
      const int32_t l = v.layer;
      const auto& dl = dev_layers_[static_cast<size_t>(l)];
      const int32_t is_swa = dl.is_swa ? 1 : 0;
      const int32_t kv_pool_idx = v.pool_idx;
      const bool prev_fused_norm = (vi > 0u) && fuse_next_attn_norm(vi - 1u);

      if (v.save_prelude) {
        if (!emit(k_.loop_copy_rms, M, 1, 1, 256, 1, 1, [&](GpuArgPacker& kp) {
              return kp.push_ptr(sc_va(sc_.h_off), err) &&
                     kp.push_ptr(sc_va(sc_.loop_prelude_off), err) &&
                     kp.push_ptr(0ull, err) && kp.push<int32_t>(0, err) &&
                     kp.push<int32_t>(M, err) && kp.push<int32_t>(D, err) &&
                     kp.push<float>(1e-6f, err);
            })) {
          return false;
        }
      }
      if (v.load_prelude) {
        if (!emit(k_.loop_copy_rms, M, 1, 1, 256, 1, 1, [&](GpuArgPacker& kp) {
              return kp.push_ptr(sc_va(sc_.loop_prelude_off), err) &&
                     kp.push_ptr(sc_va(sc_.h_off), err) &&
                     kp.push_ptr(0ull, err) && kp.push<int32_t>(0, err) &&
                     kp.push<int32_t>(M, err) && kp.push<int32_t>(D, err) &&
                     kp.push<float>(1e-6f, err);
            })) {
          return false;
        }
      }

      if (v.apply_ctrl) {
        const auto& ll = dev_loop_layers_[static_cast<size_t>(l - loop_sidecar_.start)];
        // Mix previous-pass RMS-normed states into msgs[0..3] (q, k, v, ffn).
        if (!emit(k_.loop_messages, M, 1, 1, 256, 1, 1, [&](GpuArgPacker& kp) {
              return kp.push_ptr(prev_states_va, err) &&
                     kp.push_ptr(ll.query, err) &&
                     kp.push_ptr(sc_va(sc_.loop_msgs_off), err) &&
                     kp.push<int32_t>(M, err) && kp.push<int32_t>(loop_S, err) &&
                     kp.push<int32_t>(D, err);
            })) {
          return false;
        }
        auto emit_attn_norm_ctrl = [&]() -> bool {
          return emit(k_.rmsnorm, M, 1, 1, 256, 1, 1, [&](GpuArgPacker& kp) {
            return kp.push_ptr(sc_va(sc_.loop_x_ctrl_off), err) &&
                   kp.push_ptr(dl.attn_norm, err) &&
                   kp.push_ptr(sc_va(sc_.h_norm_off), err) &&
                   kp.push_ptr(qkv_needs_bf16 ? sc_va(sc_.h_norm_bf16_off) : 0ull, err) &&
                   kp.push_ptr(0ull, err) &&
                   kp.push_ptr(qkv_needs_q8 ? sc_va(sc_.h_norm_q8_qs_off) : 0ull, err) &&
                   kp.push_ptr(qkv_needs_q8 ? sc_va(sc_.h_norm_q8_d_off) : 0ull, err) &&
                   kp.push_ptr(0ull, err) &&
                   kp.push<int32_t>(M, err) && kp.push<int32_t>(D, err) &&
                   kp.push<float>(arch_.rms_eps, err);
          });
        };
        // Controlled Q, K, V projections (exact pre-attn_norm control matching kith-incubator body.rs).
        if (!emit_loop_ctrl(ll, 0, sc_va(sc_.h_off), sc_va(sc_.loop_x_ctrl_off)) ||
            !emit_attn_norm_ctrl() ||
            !emit_q8_single(dl.q_w, dl.q_d, dl.qkv_d_row_stride, dl.q_b, sc_va(sc_.q_off), Qdim) ||
            !emit_dyn_lora(l, 0, sc_va(sc_.h_norm_off), sc_va(sc_.q_off), D, Qdim) ||
            !emit_loop_ctrl(ll, 1, sc_va(sc_.h_off), sc_va(sc_.loop_x_ctrl_off)) ||
            !emit_attn_norm_ctrl() ||
            !emit_q8_single(dl.k_w, dl.k_d, dl.qkv_d_row_stride, dl.k_b, sc_va(sc_.k_off), KVdim) ||
            !emit_dyn_lora(l, 1, sc_va(sc_.h_norm_off), sc_va(sc_.k_off), D, KVdim) ||
            !emit_loop_ctrl(ll, 2, sc_va(sc_.h_off), sc_va(sc_.loop_x_ctrl_off)) ||
            !emit_attn_norm_ctrl() ||
            !emit_q8_single(dl.v_w, dl.v_d, dl.qkv_d_row_stride, dl.v_b, sc_va(sc_.v_off), KVdim) ||
            !emit_dyn_lora(l, 2, sc_va(sc_.h_norm_off), sc_va(sc_.v_off), D, KVdim)) {
          return false;
        }
      } else {
        // 2a. Bare Attention RMSNorm when not fused into previous visit's moe_reduce_rmsnorm.
        if (!prev_fused_norm) {
          if (!emit(k_.rmsnorm, M, 1, 1, 256, 1, 1, [&](GpuArgPacker& kp) {
                return kp.push_ptr(sc_va(sc_.h_off), err) &&
                       kp.push_ptr(dl.attn_norm, err) &&
                       kp.push_ptr(sc_va(sc_.h_norm_off), err) &&
                       kp.push_ptr(qkv_needs_bf16 ? sc_va(sc_.h_norm_bf16_off) : 0ull, err) &&
                       kp.push_ptr(0ull, err) &&
                       kp.push_ptr(qkv_needs_q8 ? sc_va(sc_.h_norm_q8_qs_off) : 0ull, err) &&
                       kp.push_ptr(qkv_needs_q8 ? sc_va(sc_.h_norm_q8_d_off) : 0ull, err) &&
                       kp.push_ptr(0ull, err) &&
                       kp.push<int32_t>(M, err) &&
                       kp.push<int32_t>(D, err) &&
                       kp.push<float>(arch_.rms_eps, err);
              })) {
            return false;
          }
        }

        // 2b. Bare QKV Projection (SOA Q8_0 x Q8_1 sdot4: M=1 2-row, M=2..16 single-pass, M>=17 WMMA64).
        if (M == 1 && !use_wmma_dense) {
          if (!emit(k_.qkv_gemv_m1, (Qdim + KVdim + KVdim + 7) / 8, 1, 1, 128, 1, 1,
                    [&](GpuArgPacker& kp) {
                      return kp.push_ptr(dl.q_w, err) && kp.push_ptr(dl.q_d, err) && kp.push_ptr(dl.q_b, err) &&
                             kp.push_ptr(dl.k_w, err) && kp.push_ptr(dl.k_d, err) && kp.push_ptr(dl.k_b, err) &&
                             kp.push_ptr(dl.v_w, err) && kp.push_ptr(dl.v_d, err) && kp.push_ptr(dl.v_b, err) &&
                             kp.push<int32_t>(dl.qkv_d_row_stride, err) &&
                             kp.push_ptr(sc_va(sc_.h_norm_q8_qs_off), err) &&
                             kp.push_ptr(sc_va(sc_.h_norm_q8_d_off), err) &&
                             kp.push_ptr(sc_va(sc_.q_off), err) &&
                             kp.push_ptr(sc_va(sc_.k_off), err) &&
                             kp.push_ptr(sc_va(sc_.v_off), err) &&
                             kp.push<int32_t>(Qdim, err) &&
                             kp.push<int32_t>(KVdim, err) && kp.push<int32_t>(KVdim, err) &&
                             kp.push<int32_t>(D, err);
                    })) {
            return false;
          }
        } else if (!use_wmma_dense) {
          if (k_.q8_iu8_wmma16 != nullptr && M >= 5 && M <= 16) {
            if (!emit_q8_single(dl.q_w, dl.q_d, dl.qkv_d_row_stride, dl.q_b, sc_va(sc_.q_off), Qdim) ||
                !emit_q8_single(dl.k_w, dl.k_d, dl.qkv_d_row_stride, dl.k_b, sc_va(sc_.k_off), KVdim) ||
                !emit_q8_single(dl.v_w, dl.v_d, dl.qkv_d_row_stride, dl.v_b, sc_va(sc_.v_off), KVdim)) {
              return false;
            }
          } else if (!emit(k_.qkv_gemv, (Qdim + KVdim + KVdim + 3) / 4, 1, 1, 128, 1, 1,
                    [&](GpuArgPacker& kp) {
                      return kp.push_ptr(dl.q_w, err) && kp.push_ptr(dl.q_d, err) && kp.push_ptr(dl.q_b, err) &&
                             kp.push_ptr(dl.k_w, err) && kp.push_ptr(dl.k_d, err) && kp.push_ptr(dl.k_b, err) &&
                             kp.push_ptr(dl.v_w, err) && kp.push_ptr(dl.v_d, err) && kp.push_ptr(dl.v_b, err) &&
                             kp.push<int32_t>(dl.qkv_d_row_stride, err) &&
                             kp.push_ptr(sc_va(sc_.h_norm_q8_qs_off), err) &&
                             kp.push_ptr(sc_va(sc_.h_norm_q8_d_off), err) &&
                             kp.push_ptr(sc_va(sc_.q_off), err) &&
                             kp.push_ptr(sc_va(sc_.k_off), err) &&
                             kp.push_ptr(sc_va(sc_.v_off), err) &&
                             kp.push<int32_t>(M, err) && kp.push<int32_t>(Qdim, err) &&
                             kp.push<int32_t>(KVdim, err) && kp.push<int32_t>(KVdim, err) &&
                             kp.push<int32_t>(D, err);
                    })) {
            return false;
          }
        } else {
          if (!emit_q8_single(dl.q_w, dl.q_d, dl.qkv_d_row_stride, dl.q_b, sc_va(sc_.q_off), Qdim) ||
              !emit_q8_single(dl.k_w, dl.k_d, dl.qkv_d_row_stride, dl.k_b, sc_va(sc_.k_off), KVdim) ||
              !emit_q8_single(dl.v_w, dl.v_d, dl.qkv_d_row_stride, dl.v_b, sc_va(sc_.v_off), KVdim)) {
            return false;
          }
        }
        if (!emit_dyn_lora(l, 0, sc_va(sc_.h_norm_off), sc_va(sc_.q_off), D, Qdim) ||
            !emit_dyn_lora(l, 1, sc_va(sc_.h_norm_off), sc_va(sc_.k_off), D, KVdim) ||
            !emit_dyn_lora(l, 2, sc_va(sc_.h_norm_off), sc_va(sc_.v_off), D, KVdim)) {
          return false;
        }
      }

      // 2c. NeoX YaRN RoPE + Q-FWHT + SWA/Global KV Scatter.
      if (!emit(k_.rope_scatter, M, arch_.n_q_heads + arch_.n_kv_heads, 1, 32, 1, 1, [&](GpuArgPacker& kp) {
            return kp.push_ptr(sc_va(sc_.q_off), err) &&
                   kp.push_ptr(sc_va(sc_.k_off), err) &&
                   kp.push_ptr(sc_va(sc_.v_off), err) &&
                   kp.push_ptr(buf_va(yarn_freq_buf_), err) &&
                   kp.push_ptr(sc_va(sc_.row_meta_off), err) &&
                   kp.push_ptr(buf_va(page_table_buf_), err) &&
                   kp.push_ptr(buf_va(swa_k_buf_), err) &&
                   kp.push_ptr(buf_va(swa_v_buf_), err) &&
                   kp.push_ptr(buf_va(glob_k_buf_), err) &&
                   kp.push_ptr(buf_va(glob_v_buf_), err) &&
                   kp.push_ptr(buf_va(glob_k_sc_buf_), err) &&
                   kp.push_ptr(buf_va(glob_v_sc_buf_), err) &&
                   kp.push<int32_t>(M, err) &&
                   kp.push<int32_t>(arch_.n_q_heads, err) &&
                   kp.push<int32_t>(arch_.n_kv_heads, err) &&
                   kp.push<int32_t>(is_swa, err) &&
                   kp.push<int32_t>(kv_pool_idx, err) &&
                   kp.push<int32_t>(opts_.max_slots, err) &&
                   kp.push<int32_t>(arch_.swa_ring, err) &&
                   kp.push<int32_t>(max_pages_per_slot_, err) &&
                   kp.push<int32_t>(static_cast<int32_t>(total_global_pages_), err) &&
                   kp.push<int32_t>(opts_.kv_page_tokens, err) &&
                   kp.push<int32_t>(kv_qmode, err) &&
                   kp.push<float>(yarn_mscale_, err)
#if defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL
                   && kp.push<int32_t>(n_glob_kv_slots_, err)
#endif
                   ;
          })) {
        return false;
      }

      // 2d. Decode / Ragged Verify Attention (4-wave cooperative single-dispatch + fused Q8_1!).
      if (M_decode > 0) {
        const int32_t n_splits = dl.is_swa ? 1 : glob_splits;
        const bool use_iu8_o = (k_.q8_iu8_wmma64 != nullptr && use_wmma_dense && M >= 17 && M_prefill == 0 && !dl.o_is_f32);
        const bool emit_o_q8 = ((!use_wmma_dense || use_iu8_o) && !dl.o_is_f32);
        if (n_splits == 1) {
          if (!emit(k_.attn_dec_single, arch_.n_q_heads, M_decode, 1, 128, 1, 1, [&](GpuArgPacker& kp) {
                return kp.push_ptr(sc_va(sc_.q_off), err) &&
                       kp.push_ptr(sc_va(sc_.row_meta_off), err) &&
                       kp.push_ptr(buf_va(page_table_buf_), err) &&
                       kp.push_ptr(buf_va(swa_k_buf_), err) &&
                       kp.push_ptr(buf_va(swa_v_buf_), err) &&
                       kp.push_ptr(buf_va(glob_k_buf_), err) &&
                       kp.push_ptr(buf_va(glob_v_buf_), err) &&
                       kp.push_ptr(buf_va(glob_k_sc_buf_), err) &&
                       kp.push_ptr(buf_va(glob_v_sc_buf_), err) &&
                       kp.push_ptr(dl.sinks, err) &&
                       kp.push_ptr(sc_va(sc_.attn_o_off), err) &&
                       kp.push_ptr(use_wmma_dense ? sc_va(sc_.attn_o_bf16_off) : 0ull, err) &&
                       kp.push_ptr(emit_o_q8 ? sc_va(sc_.attn_o_q8_qs_off) : 0ull, err) &&
                       kp.push_ptr(emit_o_q8 ? sc_va(sc_.attn_o_q8_d_off) : 0ull, err) &&
                       kp.push<int32_t>(M_decode, err) &&
                       kp.push<int32_t>(arch_.n_q_heads, err) &&
                       kp.push<int32_t>(arch_.n_kv_heads, err) &&
                       kp.push<int32_t>(is_swa, err) &&
                       kp.push<int32_t>(kv_pool_idx, err) &&
                       kp.push<int32_t>(opts_.max_slots, err) &&
                       kp.push<int32_t>(arch_.sliding_window, err) &&
                       kp.push<int32_t>(arch_.swa_ring, err) &&
                       kp.push<int32_t>(max_pages_per_slot_, err) &&
                       kp.push<int32_t>(static_cast<int32_t>(total_global_pages_), err) &&
                       kp.push<int32_t>(opts_.kv_page_tokens, err) &&
                       kp.push<int32_t>(kv_qmode, err)
#if defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL
                       && kp.push<int32_t>(n_glob_kv_slots_, err)
#endif
                       ;
              })) {
            return false;
          }
        } else {
          if (!emit(k_.attn_dec_split, arch_.n_q_heads, M_decode, n_splits, 32, 1, 1, [&](GpuArgPacker& kp) {
                return kp.push_ptr(sc_va(sc_.q_off), err) &&
                       kp.push_ptr(sc_va(sc_.row_meta_off), err) &&
                       kp.push_ptr(buf_va(page_table_buf_), err) &&
                       kp.push_ptr(buf_va(swa_k_buf_), err) &&
                       kp.push_ptr(buf_va(swa_v_buf_), err) &&
                       kp.push_ptr(buf_va(glob_k_buf_), err) &&
                       kp.push_ptr(buf_va(glob_v_buf_), err) &&
                       kp.push_ptr(buf_va(glob_k_sc_buf_), err) &&
                       kp.push_ptr(buf_va(glob_v_sc_buf_), err) &&
                       kp.push_ptr(sc_va(sc_.split_o_off), err) &&
                       kp.push_ptr(sc_va(sc_.split_ml_off), err) &&
                       kp.push_ptr(dl.sinks, err) &&
                       kp.push_ptr(sc_va(sc_.attn_o_off), err) &&
                       kp.push_ptr(use_wmma_dense ? sc_va(sc_.attn_o_bf16_off) : 0ull, err) &&
                       kp.push<int32_t>(M_decode, err) &&
                       kp.push<int32_t>(arch_.n_q_heads, err) &&
                       kp.push<int32_t>(arch_.n_kv_heads, err) &&
                       kp.push<int32_t>(is_swa, err) &&
                       kp.push<int32_t>(kv_pool_idx, err) &&
                       kp.push<int32_t>(opts_.max_slots, err) &&
                       kp.push<int32_t>(arch_.sliding_window, err) &&
                       kp.push<int32_t>(arch_.swa_ring, err) &&
                       kp.push<int32_t>(max_pages_per_slot_, err) &&
                       kp.push<int32_t>(static_cast<int32_t>(total_global_pages_), err) &&
                       kp.push<int32_t>(opts_.kv_page_tokens, err) &&
                       kp.push<int32_t>(kv_qmode, err) &&
                       kp.push<int32_t>(n_splits, err)
#if defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL
                       && kp.push<int32_t>(n_glob_kv_slots_, err)
#endif
                       ;
              })) {
            return false;
          }
          const int32_t apply_inv = (!dl.is_swa && kv_qmode != 0) ? 1 : 0;
          if (!emit(k_.attn_dec_red, arch_.n_q_heads, M_decode, 1, 32, 1, 1, [&](GpuArgPacker& kp) {
                return kp.push_ptr(sc_va(sc_.split_o_off), err) &&
                       kp.push_ptr(sc_va(sc_.split_ml_off), err) &&
                       kp.push_ptr(dl.sinks, err) &&
                       kp.push_ptr(sc_va(sc_.attn_o_off), err) &&
                       kp.push_ptr(use_wmma_dense ? sc_va(sc_.attn_o_bf16_off) : 0ull, err) &&
                       kp.push_ptr(emit_o_q8 ? sc_va(sc_.attn_o_q8_qs_off) : 0ull, err) &&
                       kp.push_ptr(emit_o_q8 ? sc_va(sc_.attn_o_q8_d_off) : 0ull, err) &&
                       kp.push<int32_t>(M_decode, err) &&
                       kp.push<int32_t>(arch_.n_q_heads, err) &&
                       kp.push<int32_t>(n_splits, err) &&
                       kp.push<int32_t>(apply_inv, err);
              })) {
            return false;
          }
        }
      }

      // 2e. Prefill Wave32 BF16 WMMA FlashAttn-2 (64-row tiles, Attention Sinks, Fused inv_fwht64).
      if (num_prefill_tiles > 0) {
        if (!emit(k_.attn_prefill, num_prefill_tiles, arch_.n_q_heads, 1, 128, 1, 1, [&](GpuArgPacker& kp) {
              return kp.push_ptr(sc_va(sc_.q_off), err) &&
                     kp.push_ptr(sc_va(sc_.prefill_tiles_off), err) &&
                     kp.push_ptr(buf_va(page_table_buf_), err) &&
                     kp.push_ptr(buf_va(swa_k_buf_), err) &&
                     kp.push_ptr(buf_va(swa_v_buf_), err) &&
                     kp.push_ptr(buf_va(glob_k_buf_), err) &&
                     kp.push_ptr(buf_va(glob_v_buf_), err) &&
                     kp.push_ptr(buf_va(glob_k_sc_buf_), err) &&
                     kp.push_ptr(buf_va(glob_v_sc_buf_), err) &&
                     kp.push_ptr(dl.sinks, err) &&
                     kp.push_ptr(sc_va(sc_.attn_o_off), err) &&
                     kp.push_ptr(use_wmma_dense ? sc_va(sc_.attn_o_bf16_off) : 0ull, err) &&
                     kp.push<int32_t>(num_prefill_tiles, err) &&
                     kp.push<int32_t>(arch_.n_q_heads, err) &&
                     kp.push<int32_t>(arch_.n_kv_heads, err) &&
                     kp.push<int32_t>(is_swa, err) &&
                     kp.push<int32_t>(kv_pool_idx, err) &&
                     kp.push<int32_t>(opts_.max_slots, err) &&
                     kp.push<int32_t>(arch_.sliding_window, err) &&
                     kp.push<int32_t>(arch_.swa_ring, err) &&
                     kp.push<int32_t>(max_pages_per_slot_, err) &&
                     kp.push<int32_t>(static_cast<int32_t>(total_global_pages_), err) &&
                     kp.push<int32_t>(opts_.kv_page_tokens, err) &&
                     kp.push<int32_t>(kv_qmode, err)
#if defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL
                     && kp.push<int32_t>(n_glob_kv_slots_, err)
#endif
                     ;
            })) {
          return false;
        }
      }

      // 2f. O-Projection + Residual Add into h (SOA Q8_0 x Q8_1 sdot4 or BF16 Magic Loom layers).
      if (M == 1 && !use_wmma_dense) {
        if (dl.o_is_f32) {
          if (!emit(k_.bf16_gemv_m1, (D + 7) / 8, 1, 1, 128, 1, 1, [&](GpuArgPacker& kp) {
                return kp.push_ptr(dl.o_w, err) && kp.push_ptr(dl.o_b, err) &&
                       kp.push_ptr(sc_va(sc_.attn_o_off), err) &&
                       kp.push_ptr(sc_va(sc_.h_off), err) &&
                       kp.push<int32_t>(D, err) && kp.push<int32_t>(Qdim, err) &&
                       kp.push<int32_t>(1, err);
              })) {
            return false;
          }
        } else {
          const bool fast16 = (k_.q8_gemv_m1_fast != nullptr);
          const auto* kn = fast16 ? k_.q8_gemv_m1_fast : k_.q8_gemv_m1;
          const uint32_t gx = fast16 ? static_cast<uint32_t>((D + 15) / 16)
                                     : static_cast<uint32_t>((D + 7) / 8);
          if (!emit(kn, gx, 1, 1, 128, 1, 1, [&](GpuArgPacker& kp) {
                return kp.push_ptr(dl.o_w, err) && kp.push_ptr(dl.o_d, err) &&
                       kp.push<int32_t>(dl.o_d_row_stride, err) && kp.push_ptr(dl.o_b, err) &&
                       kp.push_ptr(sc_va(sc_.attn_o_q8_qs_off), err) &&
                       kp.push_ptr(sc_va(sc_.attn_o_q8_d_off), err) &&
                       kp.push_ptr(sc_va(sc_.h_off), err) &&
                       kp.push<int32_t>(D, err) && kp.push<int32_t>(Qdim, err) &&
                       kp.push<int32_t>(1, err);
              })) {
            return false;
          }
        }
      } else if (!use_wmma_dense) {
        if (dl.o_is_f32) {
          if (!emit(k_.bf16_gemv, (D + 7) / 8, (M + 7) / 8, 1, 128, 1, 1, [&](GpuArgPacker& kp) {
                return kp.push_ptr(dl.o_w, err) && kp.push_ptr(dl.o_b, err) &&
                       kp.push_ptr(sc_va(sc_.attn_o_off), err) &&
                       kp.push_ptr(sc_va(sc_.h_off), err) &&
                       kp.push<int32_t>(M, err) && kp.push<int32_t>(D, err) &&
                       kp.push<int32_t>(Qdim, err) && kp.push<int32_t>(1, err);
              })) {
            return false;
          }
        } else {
          if (k_.q8_iu8_wmma16 != nullptr && M >= 5 && M <= 16) {
            if (!emit(k_.q8_iu8_wmma16, (D + 31) / 32, (M + 15) / 16, 1, 64, 1, 1, [&](GpuArgPacker& kp) {
                  return kp.push_ptr(dl.o_w, err) && kp.push_ptr(dl.o_d, err) &&
                         kp.push<int32_t>(dl.o_d_row_stride, err) && kp.push_ptr(dl.o_b, err) &&
                         kp.push_ptr(sc_va(sc_.attn_o_q8_qs_off), err) &&
                         kp.push_ptr(sc_va(sc_.attn_o_q8_d_off), err) &&
                         kp.push_ptr(sc_va(sc_.h_off), err) &&
                         kp.push<int32_t>(M, err) && kp.push<int32_t>(D, err) &&
                         kp.push<int32_t>(Qdim, err) && kp.push<int32_t>(1, err);
                })) {
              return false;
            }
          } else if (!emit(k_.q8_gemv, (D + 3) / 4, 1, 1, 128, 1, 1, [&](GpuArgPacker& kp) {
                return kp.push_ptr(dl.o_w, err) && kp.push_ptr(dl.o_d, err) &&
                       kp.push<int32_t>(dl.o_d_row_stride, err) && kp.push_ptr(dl.o_b, err) &&
                       kp.push_ptr(sc_va(sc_.attn_o_q8_qs_off), err) &&
                       kp.push_ptr(sc_va(sc_.attn_o_q8_d_off), err) &&
                       kp.push_ptr(sc_va(sc_.h_off), err) &&
                       kp.push<int32_t>(M, err) && kp.push<int32_t>(D, err) &&
                       kp.push<int32_t>(Qdim, err) && kp.push<int32_t>(1, err);
              })) {
            return false;
          }
        }
      } else {
        if (dl.o_is_f32) {
          if (!emit(k_.bf16_wmma, (D + 63) / 64, (M + 63) / 64, 1, 128, 1, 1, [&](GpuArgPacker& kp) {
                return kp.push_ptr(dl.o_w, err) && kp.push_ptr(dl.o_b, err) &&
                       kp.push_ptr(sc_va(sc_.attn_o_bf16_off), err) &&
                       kp.push_ptr(sc_va(sc_.h_off), err) &&
                       kp.push<int32_t>(M, err) && kp.push<int32_t>(D, err) &&
                       kp.push<int32_t>(Qdim, err) && kp.push<int32_t>(1, err);
              })) {
            return false;
          }
        } else {
          const bool use_iu8_o = (k_.q8_iu8_wmma64 != nullptr && M >= 17 && M_prefill == 0);
          if (use_iu8_o) {
            if (!emit(k_.q8_iu8_wmma64, (D + 63) / 64, (M + 63) / 64, 1, 128, 1, 1, [&](GpuArgPacker& kp) {
                  return kp.push_ptr(dl.o_w, err) && kp.push_ptr(dl.o_d, err) &&
                         kp.push<int32_t>(dl.o_d_row_stride, err) && kp.push_ptr(dl.o_b, err) &&
                         kp.push_ptr(sc_va(sc_.attn_o_q8_qs_off), err) &&
                         kp.push_ptr(sc_va(sc_.attn_o_q8_d_off), err) &&
                         kp.push_ptr(sc_va(sc_.h_off), err) &&
                         kp.push<int32_t>(M, err) && kp.push<int32_t>(D, err) &&
                         kp.push<int32_t>(Qdim, err) && kp.push<int32_t>(1, err);
                })) {
              return false;
            }
          } else {
            const bool use16 = (k_.q8_wmma16 != nullptr && M <= 16);
            const bool use32 = (!use16 && k_.q8_wmma32 != nullptr && M <= 32);
            const auto* kn = use16 ? k_.q8_wmma16 : (use32 ? k_.q8_wmma32 : k_.q8_wmma);
            const uint32_t gy = use16 ? 1u
                                      : (use32 ? static_cast<uint32_t>((M + 31) / 32)
                                               : static_cast<uint32_t>((M + 63) / 64));
            if (!emit(kn, (D + 63) / 64, gy, 1, 128, 1, 1, [&](GpuArgPacker& kp) {
                  return kp.push_ptr(dl.o_w, err) && kp.push_ptr(dl.o_d, err) &&
                         kp.push<int32_t>(dl.o_d_row_stride, err) && kp.push_ptr(dl.o_b, err) &&
                         kp.push_ptr(sc_va(sc_.attn_o_bf16_off), err) &&
                         kp.push_ptr(sc_va(sc_.h_off), err) &&
                         kp.push<int32_t>(M, err) && kp.push<int32_t>(D, err) &&
                         kp.push<int32_t>(Qdim, err) && kp.push<int32_t>(1, err);
                })) {
              return false;
            }
          }
        }
      }

      if (!emit_dyn_lora(l, 3, sc_va(sc_.attn_o_off), sc_va(sc_.h_off), Qdim, D)) {
        return false;
      }

      // 2g. Optional FFN Loop Controller + Post-Attention RMSNorm -> h_norm.
      uint64_t ffn_norm_in_va = sc_va(sc_.h_off);
      if (v.apply_ctrl) {
        const auto& ll = dev_loop_layers_[static_cast<size_t>(l - loop_sidecar_.start)];
        if (!emit_loop_ctrl(ll, 3, sc_va(sc_.h_off), sc_va(sc_.loop_x_ctrl_off))) {
          return false;
        }
        ffn_norm_in_va = sc_va(sc_.loop_x_ctrl_off);
      }
      if (!emit(k_.rmsnorm, M, 1, 1, 256, 1, 1, [&](GpuArgPacker& kp) {
            return kp.push_ptr(ffn_norm_in_va, err) &&
                   kp.push_ptr(dl.post_attn_norm, err) &&
                   kp.push_ptr(sc_va(sc_.h_norm_off), err) &&
                   kp.push_ptr(0ull, err) &&
                   kp.push_ptr(use_wmma_moe ? sc_va(sc_.h_norm_bf16_off) : 0ull, err) &&
                   kp.push_ptr(0ull, err) &&
                   kp.push_ptr(0ull, err) &&
                   kp.push_ptr(!use_wmma_moe ? sc_va(sc_.h_norm_fp16_paired_off) : 0ull, err) &&
                   kp.push<int32_t>(M, err) &&
                   kp.push<int32_t>(D, err) &&
                   kp.push<float>(arch_.rms_eps, err);
          })) {
        return false;
      }

      // 2h. F32 Router + Top-4 Softmax (multi-CU parallel GEMV at small M, fused 256-thr at large M).
#if defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL
      const bool use_router_gemv = (M < 64);
#else
      const bool use_router_gemv = (M < 16);
#endif
      if (use_router_gemv) {
#if defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL
        const uint32_t router_gx = static_cast<uint32_t>(arch_.n_experts);
#else
        const uint32_t router_gx = static_cast<uint32_t>((arch_.n_experts + 3) / 4);
#endif
        if (!emit(k_.router_gemv, router_gx, M, 1, 128, 1, 1,
                  [&](GpuArgPacker& kp) {
                    return kp.push_ptr(sc_va(sc_.h_norm_off), err) &&
                           kp.push_ptr(dl.router_w, err) &&
                           kp.push_ptr(dl.router_b, err) &&
                           kp.push_ptr(sc_va(sc_.router_logits_off), err) &&
                           kp.push<int32_t>(M, err) && kp.push<int32_t>(D, err) &&
                           kp.push<int32_t>(arch_.n_experts, err);
                  }) ||
            !emit(k_.router_soft, M, 1, 1, 32, 1, 1, [&](GpuArgPacker& kp) {
              return kp.push_ptr(sc_va(sc_.router_logits_off), err) &&
                     kp.push_ptr(sc_va(sc_.topk_ids_off), err) &&
                     kp.push_ptr(sc_va(sc_.topk_weights_off), err) &&
                     kp.push<int32_t>(M, err) && kp.push<int32_t>(arch_.n_experts, err);
            })) {
          return false;
        }
      } else {
        if (!emit(k_.router_top4, M, 1, 1, 256, 1, 1, [&](GpuArgPacker& kp) {
              return kp.push_ptr(sc_va(sc_.h_norm_off), err) &&
                     kp.push_ptr(dl.router_w, err) &&
                     kp.push_ptr(dl.router_b, err) &&
                     kp.push_ptr(sc_va(sc_.topk_ids_off), err) &&
                     kp.push_ptr(sc_va(sc_.topk_weights_off), err) &&
                     kp.push<int32_t>(M, err) && kp.push<int32_t>(D, err) &&
                     kp.push<int32_t>(arch_.n_experts, err);
            })) {
          return false;
        }
      }

      // 2i-2j. Grouped SOA MXFP4 MoE W13 (SwiGLU) + W2 (Down + Bias + Fused Weighted atomicAdd!).
      // Eliminates moe_reduce_add dispatch + barrier + down_out scratch bandwidth across ALL M!
      if (M == 1) {
        if (!emit(k_.moe_w13_m1, (I + 3) / 4, 4, 1, 128, 1, 1, [&](GpuArgPacker& kp) {
              return kp.push_ptr(dl.gate_qs, err) && kp.push_ptr(dl.gate_sc, err) &&
                     kp.push_ptr(dl.gate_b, err) &&
                     kp.push_ptr(dl.up_qs, err) && kp.push_ptr(dl.up_sc, err) &&
                     kp.push_ptr(dl.up_b, err) &&
                     kp.push<uint64_t>(dl.gate_qs_stride, err) &&
                     kp.push<uint64_t>(dl.gate_sc_stride, err) &&
                     kp.push<int32_t>(dl.gate_sc_row_stride, err) &&
                     kp.push_ptr(sc_va(sc_.h_norm_fp16_paired_off), err) &&
                     kp.push_ptr(sc_va(sc_.topk_ids_off), err) &&
                     kp.push_ptr(sc_va(sc_.moe_mid_bf16_off), err) &&
                     kp.push<int32_t>(D, err) && kp.push<int32_t>(I, err) &&
                     kp.push<float>(arch_.swiglu_alpha, err) &&
                     kp.push<float>(arch_.swiglu_limit, err);
            })) {
          return false;
        }
#if defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL
        const uint32_t w2_m1_gx = static_cast<uint32_t>((D + 3) / 4);
#else
        const uint32_t w2_m1_gx = static_cast<uint32_t>((D + 7) / 8);
#endif
        if (!emit(k_.moe_w2_m1, w2_m1_gx, 4, 1, 128, 1, 1, [&](GpuArgPacker& kp) {
              return kp.push_ptr(dl.down_qs, err) && kp.push_ptr(dl.down_sc, err) &&
                     kp.push_ptr(dl.down_b, err) &&
                     kp.push<uint64_t>(dl.down_qs_stride, err) &&
                     kp.push<uint64_t>(dl.down_sc_stride, err) &&
                     kp.push<int32_t>(dl.down_sc_row_stride, err) &&
                     kp.push_ptr(sc_va(sc_.moe_mid_bf16_off), err) &&
                     kp.push_ptr(sc_va(sc_.topk_ids_off), err) &&
                     kp.push_ptr(sc_va(sc_.moe_down_off), err) &&
                     kp.push<int32_t>(I, err) && kp.push<int32_t>(D, err);
            })) {
          return false;
        }
      } else {
        if (!emit(k_.bucket_build, 1, 1, 1, 128, 1, 1, [&](GpuArgPacker& kp) {
              return kp.push_ptr(sc_va(sc_.topk_ids_off), err) &&
                     kp.push_ptr(sc_va(sc_.tickets_off), err) &&
                     kp.push_ptr(sc_va(sc_.bucket_tok_off), err) &&
                     kp.push_ptr(sc_va(sc_.bucket_slot_off), err) &&
                     kp.push_ptr(sc_va(sc_.num_tickets_off), err) &&
                     kp.push<int32_t>(M, err) && kp.push<int32_t>(arch_.n_experts, err) &&
                     kp.push<int32_t>(moe_tile_max, err);
            })) {
          return false;
        }

        if (!use_wmma_moe) {
          if (!emit(k_.moe_w13_gemv, (I + 3) / 4, moe_max_tickets, 1, 128, 1, 1, [&](GpuArgPacker& kp) {
                return kp.push_ptr(dl.gate_qs, err) && kp.push_ptr(dl.gate_sc, err) &&
                       kp.push_ptr(dl.gate_b, err) &&
                       kp.push_ptr(dl.up_qs, err) && kp.push_ptr(dl.up_sc, err) &&
                       kp.push_ptr(dl.up_b, err) &&
                       kp.push<uint64_t>(dl.gate_qs_stride, err) &&
                       kp.push<uint64_t>(dl.gate_sc_stride, err) &&
                       kp.push<int32_t>(dl.gate_sc_row_stride, err) &&
                       kp.push_ptr(sc_va(sc_.h_norm_fp16_paired_off), err) &&
                       kp.push_ptr(sc_va(sc_.tickets_off), err) &&
                       kp.push_ptr(sc_va(sc_.num_tickets_off), err) &&
                       kp.push_ptr(sc_va(sc_.bucket_tok_off), err) &&
                       kp.push_ptr(sc_va(sc_.bucket_slot_off), err) &&
                       kp.push_ptr(sc_va(sc_.moe_mid_bf16_off), err) &&
                       kp.push<int32_t>(D, err) && kp.push<int32_t>(I, err) &&
                       kp.push<float>(arch_.swiglu_alpha, err) &&
                       kp.push<float>(arch_.swiglu_limit, err);
              })) {
            return false;
          }
          if (!emit(k_.moe_w2_gemv, (D + 7) / 8, moe_max_tickets, 1, 128, 1, 1, [&](GpuArgPacker& kp) {
                return kp.push_ptr(dl.down_qs, err) && kp.push_ptr(dl.down_sc, err) &&
                       kp.push_ptr(dl.down_b, err) &&
                       kp.push<uint64_t>(dl.down_qs_stride, err) &&
                       kp.push<uint64_t>(dl.down_sc_stride, err) &&
                       kp.push<int32_t>(dl.down_sc_row_stride, err) &&
                       kp.push_ptr(sc_va(sc_.moe_mid_bf16_off), err) &&
                       kp.push_ptr(sc_va(sc_.tickets_off), err) &&
                       kp.push_ptr(sc_va(sc_.num_tickets_off), err) &&
                       kp.push_ptr(sc_va(sc_.bucket_slot_off), err) &&
                       kp.push_ptr(sc_va(sc_.moe_down_off), err) &&
                       kp.push<int32_t>(I, err) && kp.push<int32_t>(D, err);
              })) {
            return false;
          }
        } else {
          const auto* k_w13 = use_wmma64_moe ? k_.moe_w13_wmma : k_.moe_w13_wmma32;
          const auto* k_w2 = use_wmma64_moe ? k_.moe_w2_wmma : k_.moe_w2_wmma32;
#if defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL
          const uint32_t w13_gx = use_wmma64_moe ? static_cast<uint32_t>((I + 63) / 64)
                                                 : static_cast<uint32_t>((I + 31) / 32);
#else
          const uint32_t w13_gx = static_cast<uint32_t>((I + 63) / 64);
#endif
          if (!emit(k_w13, w13_gx, moe_max_tickets, 1, 128, 1, 1, [&](GpuArgPacker& kp) {
                return kp.push_ptr(dl.gate_qs, err) && kp.push_ptr(dl.gate_sc, err) &&
                       kp.push_ptr(dl.gate_b, err) &&
                       kp.push_ptr(dl.up_qs, err) && kp.push_ptr(dl.up_sc, err) &&
                       kp.push_ptr(dl.up_b, err) &&
                       kp.push<uint64_t>(dl.gate_qs_stride, err) &&
                       kp.push<uint64_t>(dl.gate_sc_stride, err) &&
                       kp.push<int32_t>(dl.gate_sc_row_stride, err) &&
                       kp.push_ptr(sc_va(sc_.h_norm_bf16_off), err) &&
                       kp.push_ptr(sc_va(sc_.tickets_off), err) &&
                       kp.push_ptr(sc_va(sc_.num_tickets_off), err) &&
                       kp.push_ptr(sc_va(sc_.bucket_tok_off), err) &&
                       kp.push_ptr(sc_va(sc_.bucket_slot_off), err) &&
                       kp.push_ptr(sc_va(sc_.moe_mid_bf16_off), err) &&
                       kp.push<int32_t>(D, err) && kp.push<int32_t>(I, err) &&
                       kp.push<float>(arch_.swiglu_alpha, err) &&
                       kp.push<float>(arch_.swiglu_limit, err);
              })) {
            return false;
          }
          if (!emit(k_w2, (D + 63) / 64, moe_max_tickets, 1, 128, 1, 1, [&](GpuArgPacker& kp) {
                return kp.push_ptr(dl.down_qs, err) && kp.push_ptr(dl.down_sc, err) &&
                       kp.push_ptr(dl.down_b, err) &&
                       kp.push<uint64_t>(dl.down_qs_stride, err) &&
                       kp.push<uint64_t>(dl.down_sc_stride, err) &&
                       kp.push<int32_t>(dl.down_sc_row_stride, err) &&
                       kp.push_ptr(sc_va(sc_.moe_mid_bf16_off), err) &&
                       kp.push_ptr(sc_va(sc_.tickets_off), err) &&
                       kp.push_ptr(sc_va(sc_.num_tickets_off), err) &&
                       kp.push_ptr(sc_va(sc_.bucket_slot_off), err) &&
                       kp.push_ptr(sc_va(sc_.moe_down_off), err) &&
                       kp.push<int32_t>(I, err) && kp.push<int32_t>(D, err);
              })) {
            return false;
          }
        }
      }

      // 2k. Fused MoE Residual Reduce-Add + Next Visit (or Final) RMSNorm!
      const bool is_last_visit = (vi + 1u == visits_.size());
      if (fuse_next_attn_norm(vi)) {
        const auto& next_dl = dev_layers_[static_cast<size_t>(visits_[vi + 1u].layer)];
        if (!emit(k_.moe_reduce_rmsnorm, M, 1, 1, 256, 1, 1, [&](GpuArgPacker& kp) {
              return kp.push_ptr(sc_va(sc_.moe_down_off), err) &&
                     kp.push_ptr(sc_va(sc_.topk_weights_off), err) &&
                     kp.push_ptr(sc_va(sc_.h_off), err) &&
                     kp.push_ptr(next_dl.attn_norm, err) &&
                     kp.push_ptr(sc_va(sc_.h_norm_off), err) &&
                     kp.push_ptr(qkv_needs_bf16 ? sc_va(sc_.h_norm_bf16_off) : 0ull, err) &&
                     kp.push_ptr(qkv_needs_q8 ? sc_va(sc_.h_norm_q8_qs_off) : 0ull, err) &&
                     kp.push_ptr(qkv_needs_q8 ? sc_va(sc_.h_norm_q8_d_off) : 0ull, err) &&
                     kp.push<int32_t>(M, err) && kp.push<int32_t>(D, err) &&
                     kp.push<float>(arch_.rms_eps, err);
            })) {
          return false;
        }
      } else if (is_last_visit && fuse_final_norm) {
        if (!emit(k_.moe_reduce_rmsnorm, M, 1, 1, 256, 1, 1, [&](GpuArgPacker& kp) {
              return kp.push_ptr(sc_va(sc_.moe_down_off), err) &&
                     kp.push_ptr(sc_va(sc_.topk_weights_off), err) &&
                     kp.push_ptr(sc_va(sc_.h_off), err) &&
                     kp.push_ptr(dev_output_norm_, err) &&
                     kp.push_ptr(sc_va(sc_.logit_h_norm_off), err) &&
                     kp.push_ptr(unembed_needs_bf16 ? sc_va(sc_.logit_h_norm_bf16_off) : 0ull, err) &&
                     kp.push_ptr(unembed_needs_q8 ? sc_va(sc_.logit_h_norm_q8_qs_off) : 0ull, err) &&
                     kp.push_ptr(unembed_needs_q8 ? sc_va(sc_.logit_h_norm_q8_d_off) : 0ull, err) &&
                     kp.push<int32_t>(M, err) && kp.push<int32_t>(D, err) &&
                     kp.push<float>(arch_.rms_eps, err);
            })) {
          return false;
        }
      } else {
        if (!emit(k_.moe_reduce, (D + 127) / 128, M, 1, 128, 1, 1, [&](GpuArgPacker& kp) {
              return kp.push_ptr(sc_va(sc_.moe_down_off), err) &&
                     kp.push_ptr(sc_va(sc_.topk_weights_off), err) &&
                     kp.push_ptr(sc_va(sc_.h_off), err) &&
                     kp.push<int32_t>(M, err) && kp.push<int32_t>(D, err);
            })) {
          return false;
        }
      }

      if (v.record_state) {
        const int32_t st_idx = loop_sidecar_.end - 1 - l;
        if (!emit(k_.loop_copy_rms, M, 1, 1, 256, 1, 1, [&](GpuArgPacker& kp) {
              return kp.push_ptr(sc_va(sc_.h_off), err) &&
                     kp.push_ptr(0ull, err) &&
                     kp.push_ptr(cur_states_va, err) &&
                     kp.push<int32_t>(st_idx, err) &&
                     kp.push<int32_t>(M, err) && kp.push<int32_t>(D, err) &&
                     kp.push<float>(1e-6f, err);
            })) {
          return false;
        }
      }
      if (v.swap_states) {
        std::swap(prev_states_va, cur_states_va);
      }
    }

    // 3. Gather requested logit rows + Final RMSNorm (skipped when fused above!) + Q8_0 Unembed.
    if (M_logit > 0) {
      if (!fuse_final_norm) {
        uint64_t final_in_va = sc_va(sc_.h_off);
        if (M_logit != M || M_prefill > 0) {
          if (!emit(k_.gather_rows, (D + 127) / 128, M_logit, 1, 128, 1, 1, [&](GpuArgPacker& kp) {
                return kp.push_ptr(sc_va(sc_.h_off), err) &&
                       kp.push_ptr(sc_va(sc_.logit_row_idx_off), err) &&
                       kp.push_ptr(sc_va(sc_.logit_h_off), err) &&
                       kp.push<int32_t>(M_logit, err) && kp.push<int32_t>(D, err);
              })) {
            return false;
          }
          final_in_va = sc_va(sc_.logit_h_off);
        }

        if (!emit(k_.rmsnorm, M_logit, 1, 1, 256, 1, 1, [&](GpuArgPacker& kp) {
              return kp.push_ptr(final_in_va, err) &&
                     kp.push_ptr(dev_output_norm_, err) &&
                     kp.push_ptr(sc_va(sc_.logit_h_norm_off), err) &&
                     kp.push_ptr(unembed_needs_bf16 ? sc_va(sc_.logit_h_norm_bf16_off) : 0ull, err) &&
                     kp.push_ptr(0ull, err) &&
                     kp.push_ptr(unembed_needs_q8 ? sc_va(sc_.logit_h_norm_q8_qs_off) : 0ull, err) &&
                     kp.push_ptr(unembed_needs_q8 ? sc_va(sc_.logit_h_norm_q8_d_off) : 0ull, err) &&
                     kp.push_ptr(0ull, err) &&
                     kp.push<int32_t>(M_logit, err) && kp.push<int32_t>(D, err) &&
                     kp.push<float>(arch_.rms_eps, err);
            })) {
          return false;
        }
      }

      if (M_logit == 1) {
        const bool fast16 = (k_.q8_gemv_m1_fast != nullptr);
        const auto* kn = fast16 ? k_.q8_gemv_m1_fast : k_.q8_gemv_m1;
        const uint32_t gx = fast16 ? static_cast<uint32_t>((arch_.vocab_size + 15) / 16)
                                   : static_cast<uint32_t>((arch_.vocab_size + 7) / 8);
        if (!emit(kn, gx, 1, 1, 128, 1, 1,
                  [&](GpuArgPacker& kp) {
                    return kp.push_ptr(dev_output_weight_, err) &&
                           kp.push_ptr(dev_output_weight_d_, err) &&
                           kp.push<int32_t>(dev_output_d_row_stride_, err) &&
                           kp.push_ptr(0ull, err) &&
                           kp.push_ptr(sc_va(sc_.logit_h_norm_q8_qs_off), err) &&
                           kp.push_ptr(sc_va(sc_.logit_h_norm_q8_d_off), err) &&
                           kp.push_ptr(buf_va(logits_buf_), err) &&
                           kp.push<int32_t>(arch_.vocab_size, err) &&
                           kp.push<int32_t>(D, err) &&
                           kp.push<int32_t>(0, err);
                  })) {
          return false;
        }
      } else if (!use_wmma_unembed) {
        if (k_.q8_iu8_wmma16 != nullptr && M_logit >= 5 && M_logit <= 16) {
          if (!emit(k_.q8_iu8_wmma16, (arch_.vocab_size + 31) / 32, (M_logit + 15) / 16, 1, 64, 1, 1,
                    [&](GpuArgPacker& kp) {
                      return kp.push_ptr(dev_output_weight_, err) &&
                             kp.push_ptr(dev_output_weight_d_, err) &&
                             kp.push<int32_t>(dev_output_d_row_stride_, err) &&
                             kp.push_ptr(0ull, err) &&
                             kp.push_ptr(sc_va(sc_.logit_h_norm_q8_qs_off), err) &&
                             kp.push_ptr(sc_va(sc_.logit_h_norm_q8_d_off), err) &&
                             kp.push_ptr(buf_va(logits_buf_), err) &&
                             kp.push<int32_t>(M_logit, err) &&
                             kp.push<int32_t>(arch_.vocab_size, err) &&
                             kp.push<int32_t>(D, err) &&
                             kp.push<int32_t>(0, err);
                    })) {
            return false;
          }
        } else if (!emit(k_.q8_gemv, (arch_.vocab_size + 3) / 4, 1, 1, 128, 1, 1,
                  [&](GpuArgPacker& kp) {
                    return kp.push_ptr(dev_output_weight_, err) &&
                           kp.push_ptr(dev_output_weight_d_, err) &&
                           kp.push<int32_t>(dev_output_d_row_stride_, err) &&
                           kp.push_ptr(0ull, err) &&
                           kp.push_ptr(sc_va(sc_.logit_h_norm_q8_qs_off), err) &&
                           kp.push_ptr(sc_va(sc_.logit_h_norm_q8_d_off), err) &&
                           kp.push_ptr(buf_va(logits_buf_), err) &&
                           kp.push<int32_t>(M_logit, err) &&
                           kp.push<int32_t>(arch_.vocab_size, err) &&
                           kp.push<int32_t>(D, err) &&
                           kp.push<int32_t>(0, err);
                  })) {
          return false;
        }
      } else if (use_iu8_wmma64_unembed) {
        if (!emit(k_.q8_iu8_wmma64, (arch_.vocab_size + 63) / 64, (M_logit + 63) / 64, 1, 128, 1, 1,
                  [&](GpuArgPacker& kp) {
                    return kp.push_ptr(dev_output_weight_, err) &&
                           kp.push_ptr(dev_output_weight_d_, err) &&
                           kp.push<int32_t>(dev_output_d_row_stride_, err) &&
                           kp.push_ptr(0ull, err) &&
                           kp.push_ptr(sc_va(sc_.logit_h_norm_q8_qs_off), err) &&
                           kp.push_ptr(sc_va(sc_.logit_h_norm_q8_d_off), err) &&
                           kp.push_ptr(buf_va(logits_buf_), err) &&
                           kp.push<int32_t>(M_logit, err) &&
                           kp.push<int32_t>(arch_.vocab_size, err) &&
                           kp.push<int32_t>(D, err) &&
                           kp.push<int32_t>(0, err);
                  })) {
          return false;
        }
      } else {
        const bool use16 = (k_.q8_wmma16 != nullptr && M_logit <= 16);
        const bool use32 = (!use16 && k_.q8_wmma32 != nullptr && M_logit <= 32);
        const auto* kn = use16 ? k_.q8_wmma16 : (use32 ? k_.q8_wmma32 : k_.q8_wmma);
        const uint32_t gy = use16 ? 1u
                                  : (use32 ? static_cast<uint32_t>((M_logit + 31) / 32)
                                           : static_cast<uint32_t>((M_logit + 63) / 64));
        if (!emit(kn, (arch_.vocab_size + 63) / 64, gy, 1, 128, 1, 1,
                  [&](GpuArgPacker& kp) {
                    return kp.push_ptr(dev_output_weight_, err) &&
                           kp.push_ptr(dev_output_weight_d_, err) &&
                           kp.push<int32_t>(dev_output_d_row_stride_, err) &&
                           kp.push_ptr(0ull, err) &&
                           kp.push_ptr(sc_va(sc_.logit_h_norm_bf16_off), err) &&
                           kp.push_ptr(buf_va(logits_buf_), err) &&
                           kp.push<int32_t>(M_logit, err) &&
                           kp.push<int32_t>(arch_.vocab_size, err) &&
                           kp.push<int32_t>(D, err) &&
                           kp.push<int32_t>(0, err);
                  })) {
          return false;
        }
      }

      const auto* k_argmax = (k_.argmax_f32_fast != nullptr) ? k_.argmax_f32_fast : k_.argmax_f32;
      const uint16_t argmax_bx = (k_.argmax_f32_fast != nullptr) ? 1024u : 256u;
      if (!emit(k_argmax, M_logit, 1, 1, argmax_bx, 1, 1,
                [&](GpuArgPacker& kp) {
                  return kp.push_ptr(buf_va(logits_buf_), err) &&
                         kp.push_ptr(sc_va(sc_.argmax_ids_off), err) &&
                         kp.push<int32_t>(M_logit, err) &&
                         kp.push<int32_t>(arch_.vocab_size, err);
                })) {
        return false;
      }
    }

#if defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL
    if (prebaked) {
      if (!out_seq->finalize_fence_scopes(0ull, err)) return false;
    }
#endif
    return true;
  }

  struct ScratchLayout {
    size_t tokens_off = 0, row_adapter_off = 0, row_meta_off = 0, prefill_tiles_off = 0, logit_row_idx_off = 0;
    size_t h_off = 0, h_norm_off = 0, h_norm_bf16_off = 0;
    size_t h_norm_q8_qs_off = 0, h_norm_q8_d_off = 0, h_norm_fp16_paired_off = 0;
    size_t q_off = 0, k_off = 0, v_off = 0;
    size_t attn_o_off = 0, attn_o_bf16_off = 0, attn_o_q8_qs_off = 0, attn_o_q8_d_off = 0;
    size_t split_o_off = 0, split_ml_off = 0, router_logits_off = 0;
    size_t topk_ids_off = 0, topk_weights_off = 0;
    size_t tickets_off = 0, bucket_tok_off = 0, bucket_slot_off = 0, num_tickets_off = 0;
    size_t moe_mid_f32_off = 0, moe_mid_bf16_off = 0, moe_down_off = 0;
    size_t logit_h_off = 0, logit_h_norm_off = 0, logit_h_norm_bf16_off = 0;
    size_t logit_h_norm_q8_qs_off = 0, logit_h_norm_q8_d_off = 0;
    size_t argmax_ids_off = 0;
    size_t loop_prelude_off = 0;
    size_t loop_states_a_off = 0, loop_states_b_off = 0;
    size_t loop_msgs_off = 0, loop_cat_off = 0, loop_z_off = 0, loop_x_ctrl_off = 0;
    size_t dyn_lora_z_off = 0;
  };

#if defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL
  std::unique_ptr<catalyst::KfdRuntime> kfd_;
  catalyst::HsacoModule hsaco_{};
  catalyst::KvBands kv_bands_;
  catalyst::KvBands kv_scale_bands_;
  GpuBuf kernarg_ring_buf_{};
  std::unordered_map<uint64_t, catalyst::PrebakedAqlSequence> prebaked_decode_rings_;
#elif defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL
  catalyst_metal::MetalDevice metal_dev_{};
  catalyst_metal::MetalModule metal_mod_{};
  catalyst_metal::MetalKvPool metal_kv_pool_{};
  catalyst_metal::MetalKvPool metal_kv_scale_pool_{};
  std::unordered_map<uint64_t, catalyst_metal::PrebakedMetalSequence> prebaked_decode_rings_;
#endif
  KernelSet k_{};
  std::vector<GpuBuf> weight_slabs_;
  GpuBuf loop_weights_buf_{};
  std::vector<DevLoopLayerPtrs> dev_loop_layers_;
  GpuBuf dyn_lora_buf_{};
  std::vector<std::array<DevDynLoraProj, 4>> dev_dyn_loras_;
  uint64_t dev_token_embd_ = 0, dev_output_norm_ = 0;
  uint64_t dev_output_weight_ = 0, dev_output_weight_d_ = 0;
  int32_t dev_output_d_row_stride_ = 0;
  std::vector<DevLayerPtrs> dev_layers_;
  GpuBuf yarn_freq_buf_{};
  GpuBuf swa_k_buf_{}, swa_v_buf_{};
  GpuBuf glob_k_buf_{}, glob_v_buf_{}, glob_k_sc_buf_{}, glob_v_sc_buf_{};
  bool scales_banded_ = false;
  GpuBuf page_table_buf_{};
  GpuBuf scratch_buf_{};
  GpuBuf logits_buf_{};
  GpuBuf vis_scatter_buf_{};
  GpuBuf vis_scatter_rows_buf_{};
  int32_t vis_scatter_n_ = 0;
  ScratchLayout sc_{};
  int32_t max_frame_rows_ = 0;
  int32_t max_decode_splits_ = 16;
  int32_t max_decode_rows_cap_ = 256;
#endif
  biweave::BiweaveModalityBank biweave_bank_{};
  biweave::BiweaveEmbedOverrides biweave_embed_overrides_{};

  // =========================================================================
  // Host C++20 Reference Path (Exact Math Mirror for Host ASan+UBSan Tests)
  // =========================================================================

  bool apply_loras_host(HearthModelWeights& w, const HearthLoraSet& loras, std::string& err) {
    host_merged_tensors_.clear();
    if (loras.empty()) return true;
    size_t matched = 0;
    auto maybe_merge = [&](GgufTensorView& tv) {
      const auto* contribs = loras.find(tv.name);
      if (!contribs) return;
      ++matched;
      std::vector<uint8_t> buf(tv.n_bytes);
      if (tv.format == VellumQuantFormat::Q8_0) {
        HearthLoraSet::merge_into_q8_0(tv, *contribs, buf.data());
      } else if (tv.format == VellumQuantFormat::F32) {
        HearthLoraSet::merge_into_f32(tv, *contribs, reinterpret_cast<float*>(buf.data()));
      } else {
        throw std::runtime_error("LoRA merge unsupported for host tensor format of " + tv.name);
      }
      host_merged_tensors_.push_back(std::move(buf));
      tv.data = host_merged_tensors_.back().data();
    };

    maybe_merge(w.token_embd);
    maybe_merge(w.output_weight);
    for (auto& lw : w.layers) {
      maybe_merge(lw.attn_q_weight);
      maybe_merge(lw.attn_k_weight);
      maybe_merge(lw.attn_v_weight);
      maybe_merge(lw.attn_output_weight);
      maybe_merge(lw.router_weight);
    }
    if (matched != loras.target_tensor_count()) {
      err = "host LoRA adapter referenced " + std::to_string(loras.target_tensor_count()) +
            " tensor(s) but only " + std::to_string(matched) + " matched Hearth base weights";
      return false;
    }
    return true;
  }

  void alloc_host_pools() {
    const size_t swa_elems =
        static_cast<size_t>(n_swa_kv_slots_) * static_cast<size_t>(opts_.max_slots) *
        static_cast<size_t>(arch_.n_kv_heads) * static_cast<size_t>(arch_.swa_ring) * 64u;
    host_swa_k_.assign(swa_elems, 0u);
    host_swa_v_.assign(swa_elems, 0u);

    const size_t glob_slots =
        static_cast<size_t>(n_glob_kv_slots_) * static_cast<size_t>(total_global_pages_) *
        static_cast<size_t>(arch_.n_kv_heads) * static_cast<size_t>(opts_.kv_page_tokens);
    const size_t head_payload =
        tq_kv::kv_head_payload_bytes(opts_.global_kv_quant, arch_.head_dim);
    host_glob_k_.assign(glob_slots * head_payload, 0u);
    host_glob_v_.assign(glob_slots * head_payload, 0u);
    if (opts_.global_kv_quant != tq_kv::VellumKvQuantMode::FP16) {
      host_glob_k_sc_.assign(glob_slots, 0u);
      host_glob_v_sc_.assign(glob_slots, 0u);
    }
    host_page_table_.assign(
        static_cast<size_t>(opts_.max_slots) * static_cast<size_t>(max_pages_per_slot_), -1);
  }

  bool forward_host_reference(
      const HearthMixedFrame& frame,
      HearthForwardOutput& out,
      std::string& err) {
    (void)err;
    const int32_t M = frame.total_rows();
    const int32_t D = arch_.hidden;
    const int32_t I = arch_.inter;
    const int32_t H = arch_.n_q_heads;
    const int32_t KV = arch_.n_kv_heads;
    const int32_t Qdim = H * 64;
    const int32_t KVdim = KV * 64;

    std::vector<int32_t> tokens;
    std::vector<int32_t> row_aids;
    std::vector<hearth_kernels::HearthRowMeta> metas;
    std::vector<int32_t> logit_rows;
    tokens.reserve(static_cast<size_t>(M));
    row_aids.reserve(static_cast<size_t>(M));
    metas.reserve(static_cast<size_t>(M));
    for (int32_t i = 0; i < frame.decode_owners; ++i) {
      const auto& d = frame.decode[static_cast<size_t>(i)];
      if (d.adapter_id < 0 || d.adapter_id > num_dyn_loras_) {
        err = "decode span adapter_id=" + std::to_string(d.adapter_id) +
              " out of range [0, " + std::to_string(num_dyn_loras_) + "]";
        return false;
      }
      for (int32_t j = 0; j < d.n_rows; ++j) {
        if (d.emit_all_logits || j == d.n_rows - 1) logit_rows.push_back(static_cast<int32_t>(tokens.size()));
        tokens.push_back(d.tokens[static_cast<size_t>(j)]);
        row_aids.push_back(d.adapter_id);
        metas.push_back({d.slot, d.first_pos + j, 0, 0});
      }
    }
    for (int32_t i = 0; i < frame.prefill_owners; ++i) {
      const auto& p = frame.prefill[static_cast<size_t>(i)];
      if (p.adapter_id < 0 || p.adapter_id > num_dyn_loras_) {
        err = "prefill span adapter_id=" + std::to_string(p.adapter_id) +
              " out of range [0, " + std::to_string(num_dyn_loras_) + "]";
        return false;
      }
      for (int32_t j = 0; j < p.n_rows; ++j) {
        tokens.push_back(p.tokens[static_cast<size_t>(j)]);
        row_aids.push_back(p.adapter_id);
        metas.push_back({p.slot, p.first_pos + j, 1, 0});
      }
      if (p.emit_last_logit) logit_rows.push_back(static_cast<int32_t>(tokens.size()) - 1);
    }

    auto q8_matvec = [](const uint8_t* W, const float* bias, const float* X, float* Y,
                        int32_t M_rows, int32_t N_out, int32_t K_in, bool add_res) {
      const size_t nblk = static_cast<size_t>(K_in) / 32u;
      const size_t rbytes = nblk * 34u;
      for (int32_t m = 0; m < M_rows; ++m) {
        const float* xr = X + static_cast<size_t>(m) * K_in;
        float* yr = Y + static_cast<size_t>(m) * N_out;
        for (int32_t n = 0; n < N_out; ++n) {
          const uint8_t* wr = W + static_cast<size_t>(n) * rbytes;
          float acc = bias ? bias[n] : 0.0f;
          for (size_t b = 0; b < nblk; ++b) {
            const uint8_t* blk = wr + b * 34u;
            const float d = quant::f16_to_f32(quant::load_le16(blk));
            const auto* qs = reinterpret_cast<const int8_t*>(blk + 2);
            float bs = 0.0f;
            for (size_t i = 0; i < 32u; ++i) bs += static_cast<float>(qs[i]) * xr[b * 32u + i];
            acc += d * bs;
          }
          yr[n] = add_res ? (yr[n] + acc) : acc;
        }
      }
    };

    auto rmsnorm = [&](const float* x, const float* w, float* y, int32_t M_rows) {
      for (int32_t m = 0; m < M_rows; ++m) {
        const float* xr = x + static_cast<size_t>(m) * D;
        float* yr = y + static_cast<size_t>(m) * D;
        float ss = 0.0f;
        for (int32_t c = 0; c < D; ++c) ss += xr[c] * xr[c];
        const float inv = 1.0f / std::sqrt(ss / static_cast<float>(D) + arch_.rms_eps);
        for (int32_t c = 0; c < D; ++c) yr[c] = xr[c] * inv * w[c];
      }
    };

    std::vector<float> h(static_cast<size_t>(M) * D, 0.0f);
    {
      const size_t rbytes = static_cast<size_t>(D / 32) * 34u;
      for (int32_t m = 0; m < M; ++m) {
        const int32_t tok = std::clamp(tokens[static_cast<size_t>(m)], 0, arch_.vocab_size - 1);
        const uint8_t* row = host_weights_.token_embd.data + static_cast<size_t>(tok) * rbytes;
        for (int32_t b = 0; b < D / 32; ++b) {
          const uint8_t* blk = row + static_cast<size_t>(b) * 34u;
          const float d = quant::f16_to_f32(quant::load_le16(blk));
          for (int32_t j = 0; j < 32; ++j) {
            h[static_cast<size_t>(m) * D + b * 32 + j] =
                d * static_cast<float>(static_cast<int8_t>(blk[2 + j]));
          }
        }
      }
      if (biweave_embed_overrides_.active()) {
        if (!biweave_embed_overrides_.scatter_into_sequence(h, M, D, err)) {
          return false;
        }
      }
    }

    std::vector<float> hn(static_cast<size_t>(M) * D);
    std::vector<float> q(static_cast<size_t>(M) * Qdim);
    std::vector<float> k(static_cast<size_t>(M) * KVdim);
    std::vector<float> v(static_cast<size_t>(M) * KVdim);
    std::vector<float> attn_o(static_cast<size_t>(M) * Qdim);

    const int32_t loop_S = loop_active_ ? (loop_sidecar_.end - loop_sidecar_.start) : 0;
    const int32_t loop_R = loop_active_ ? loop_sidecar_.rank : 0;
    std::vector<float> loop_prelude;
    std::vector<float> prev_states, cur_states;
    std::vector<float> loop_msgs, loop_x_ctrl;
    if (loop_active_) {
      loop_prelude.resize(static_cast<size_t>(M) * D);
      prev_states.resize(static_cast<size_t>(loop_S) * M * D);
      cur_states.resize(static_cast<size_t>(loop_S) * M * D);
      loop_msgs.resize(4u * static_cast<size_t>(M) * D);
      loop_x_ctrl.resize(static_cast<size_t>(M) * D);
    }

    auto host_unit_rms = [&](const float* src, float* dst, int32_t rows, float eps) {
      for (int32_t m = 0; m < rows; ++m) {
        const float* xr = src + static_cast<size_t>(m) * D;
        float* yr = dst + static_cast<size_t>(m) * D;
        double ss = 0.0;
        for (int32_t d = 0; d < D; ++d) ss += static_cast<double>(xr[d]) * xr[d];
        const float inv = static_cast<float>(1.0 / std::sqrt(ss / D + static_cast<double>(eps)));
        for (int32_t d = 0; d < D; ++d) yr[d] = xr[d] * inv;
      }
    };
    auto host_loop_messages = [&](const HearthLoopLayerWeights& ll) {
      const float scale = 1.0f / std::sqrt(static_cast<float>(D));
      std::vector<float> sc(static_cast<size_t>(loop_S));
      for (int32_t m = 0; m < M; ++m) {
        for (int32_t c = 0; c < 4; ++c) {
          const float* qc = ll.query.data() + static_cast<size_t>(c) * D;
          float mx = -1e30f;
          for (int32_t s = 0; s < loop_S; ++s) {
            const float* st = prev_states.data() + (static_cast<size_t>(s) * M + m) * D;
            float dot = 0.0f;
            for (int32_t d = 0; d < D; ++d) dot += qc[d] * st[d];
            sc[static_cast<size_t>(s)] = dot * scale;
            mx = std::max(mx, sc[static_cast<size_t>(s)]);
          }
          float sum = 0.0f;
          for (int32_t s = 0; s < loop_S; ++s) {
            sc[static_cast<size_t>(s)] = std::exp(sc[static_cast<size_t>(s)] - mx);
            sum += sc[static_cast<size_t>(s)];
          }
          const float inv = (sum > 0.0f) ? (1.0f / sum) : (1.0f / static_cast<float>(loop_S));
          float* dst = loop_msgs.data() + (static_cast<size_t>(c) * M + m) * D;
          std::fill_n(dst, D, 0.0f);
          for (int32_t s = 0; s < loop_S; ++s) {
            const float wt = sc[static_cast<size_t>(s)] * inv;
            const float* st = prev_states.data() + (static_cast<size_t>(s) * M + m) * D;
            for (int32_t d = 0; d < D; ++d) dst[d] += wt * st[d];
          }
        }
      }
    };
    auto host_loop_ctrl = [&](const HearthLoopLayerWeights& ll, int32_t site,
                              const float* x_in, float* y_out) {
      std::vector<float> cat(2u * static_cast<size_t>(D));
      std::vector<float> z(static_cast<size_t>(loop_R));
      const float* dw = ll.down[static_cast<size_t>(site)].data();
      const float* gw = ll.gain[static_cast<size_t>(site)].data();
      const float* fw = ll.forget[static_cast<size_t>(site)].data();
      for (int32_t m = 0; m < M; ++m) {
        const float* xm = x_in + static_cast<size_t>(m) * D;
        const float* mm = loop_msgs.data() + (static_cast<size_t>(site) * M + m) * D;
        host_unit_rms(xm, cat.data(), 1, 1e-6f);
        host_unit_rms(mm, cat.data() + D, 1, 1e-6f);
        for (int32_t r = 0; r < loop_R; ++r) {
          const float* wr = dw + static_cast<size_t>(r) * (2u * D);
          float acc = 0.0f;
          for (int32_t j = 0; j < 2 * D; ++j) acc += cat[static_cast<size_t>(j)] * wr[j];
          z[static_cast<size_t>(r)] = acc;
        }
        float* ym = y_out + static_cast<size_t>(m) * D;
        for (int32_t d = 0; d < D; ++d) {
          float gl = 0.0f, fl = 0.0f;
          const float* gdr = gw + static_cast<size_t>(d) * loop_R;
          const float* fdr = fw + static_cast<size_t>(d) * loop_R;
          for (int32_t r = 0; r < loop_R; ++r) {
            gl += z[static_cast<size_t>(r)] * gdr[r];
            fl += z[static_cast<size_t>(r)] * fdr[r];
          }
          const float g = std::tanh(gl);
          const float f = std::tanh(fl);
          ym[d] = xm[d] - f * xm[d] + g * mm[d];
        }
      }
    };

    auto dense_matvec = [&](const GgufTensorView& w, const GgufTensorView& b,
                            const float* x, float* y, int32_t rows, int32_t N, int32_t K,
                            bool add_to_y) {
      const float* bf = reinterpret_cast<const float*>(b.data);
      if (w.format == VellumQuantFormat::F32) {
        const float* wf = reinterpret_cast<const float*>(w.data);
        for (int32_t m = 0; m < rows; ++m) {
          const float* xr = x + static_cast<size_t>(m) * K;
          float* yr = y + static_cast<size_t>(m) * N;
          for (int32_t n = 0; n < N; ++n) {
            float acc = bf[n];
            const float* wr = wf + static_cast<size_t>(n) * K;
            for (int32_t k_i = 0; k_i < K; ++k_i) acc += wr[k_i] * xr[k_i];
            if (add_to_y) yr[n] += acc;
            else yr[n] = acc;
          }
        }
      } else {
        q8_matvec(w.data, bf, x, y, rows, N, K, add_to_y);
      }
    };

    auto apply_dyn_lora_host = [&](int32_t layer, int32_t proj_idx, const float* x, float* y) {
      if (num_dyn_loras_ <= 0 || static_cast<size_t>(layer) >= host_dyn_loras_.size()) return;
      const auto& hp = host_dyn_loras_[static_cast<size_t>(layer)][static_cast<size_t>(proj_idx)];
      if (hp.rank <= 0) return;
      const int32_t R = hp.rank;
      const int32_t K = hp.k_in;
      const int32_t N = hp.n_out;
      std::vector<float> z(static_cast<size_t>(R));
      for (int32_t m = 0; m < M; ++m) {
        const int32_t aid = row_aids[static_cast<size_t>(m)];
        if (aid <= 0 || aid > num_dyn_loras_) continue;
        const size_t a_idx = static_cast<size_t>(aid - 1);
        const float* xm = x + static_cast<size_t>(m) * K;
        for (int32_t r = 0; r < R; ++r) {
          const float* ar = hp.a_f32.data() + (a_idx * static_cast<size_t>(R) + r) * K;
          float acc = 0.0f;
          for (int32_t k_i = 0; k_i < K; ++k_i) acc += xm[k_i] * ar[k_i];
          z[static_cast<size_t>(r)] = acc;
        }
        float* ym = y + static_cast<size_t>(m) * N;
        for (int32_t n = 0; n < N; ++n) {
          const float* bn = hp.b_scaled_f32.data() + (a_idx * static_cast<size_t>(N) + n) * R;
          float acc = 0.0f;
          for (int32_t r = 0; r < R; ++r) acc += z[static_cast<size_t>(r)] * bn[r];
          ym[n] += acc;
        }
      }
    };

    for (size_t vi = 0; vi < visits_.size(); ++vi) {
      const auto& vis = visits_[vi];
      const int32_t l = vis.layer;
      const auto& lw = host_weights_.layers[static_cast<size_t>(l)];
      const int32_t pool_idx = vis.pool_idx;
      if (vis.save_prelude) {
        std::memcpy(loop_prelude.data(), h.data(), h.size() * sizeof(float));
      }
      if (vis.load_prelude) {
        std::memcpy(h.data(), loop_prelude.data(), h.size() * sizeof(float));
      }
      if (vis.apply_ctrl) {
        const auto& ll = loop_sidecar_.layers[static_cast<size_t>(l - loop_sidecar_.start)];
        host_loop_messages(ll);
        host_loop_ctrl(ll, 0, h.data(), loop_x_ctrl.data());
        rmsnorm(loop_x_ctrl.data(), reinterpret_cast<const float*>(lw.attn_norm.data), hn.data(), M);
        dense_matvec(lw.attn_q_weight, lw.attn_q_bias, hn.data(), q.data(), M, Qdim, D, false);
        apply_dyn_lora_host(l, 0, hn.data(), q.data());
        host_loop_ctrl(ll, 1, h.data(), loop_x_ctrl.data());
        rmsnorm(loop_x_ctrl.data(), reinterpret_cast<const float*>(lw.attn_norm.data), hn.data(), M);
        dense_matvec(lw.attn_k_weight, lw.attn_k_bias, hn.data(), k.data(), M, KVdim, D, false);
        apply_dyn_lora_host(l, 1, hn.data(), k.data());
        host_loop_ctrl(ll, 2, h.data(), loop_x_ctrl.data());
        rmsnorm(loop_x_ctrl.data(), reinterpret_cast<const float*>(lw.attn_norm.data), hn.data(), M);
        dense_matvec(lw.attn_v_weight, lw.attn_v_bias, hn.data(), v.data(), M, KVdim, D, false);
        apply_dyn_lora_host(l, 2, hn.data(), v.data());
      } else {
        rmsnorm(h.data(), reinterpret_cast<const float*>(lw.attn_norm.data), hn.data(), M);
        dense_matvec(lw.attn_q_weight, lw.attn_q_bias, hn.data(), q.data(), M, Qdim, D, false);
        apply_dyn_lora_host(l, 0, hn.data(), q.data());
        dense_matvec(lw.attn_k_weight, lw.attn_k_bias, hn.data(), k.data(), M, KVdim, D, false);
        apply_dyn_lora_host(l, 1, hn.data(), k.data());
        dense_matvec(lw.attn_v_weight, lw.attn_v_bias, hn.data(), v.data(), M, KVdim, D, false);
        apply_dyn_lora_host(l, 2, hn.data(), v.data());
      }

      // YaRN RoPE + KV scatter.
      for (int32_t m = 0; m < M; ++m) {
        const auto rm = metas[static_cast<size_t>(m)];
        for (int32_t qh = 0; qh < H; ++qh) {
          float* qp = q.data() + (static_cast<size_t>(m) * H + qh) * 64u;
          for (int32_t i = 0; i < 32; ++i) {
            const float ang = static_cast<float>(rm.pos) * yarn_inv_freq_[static_cast<size_t>(i)];
            const float cs = std::cos(ang) * yarn_mscale_;
            const float sn = std::sin(ang) * yarn_mscale_;
            const float x0 = qp[i], x1 = qp[i + 32];
            qp[i] = x0 * cs - x1 * sn;
            qp[i + 32] = x0 * sn + x1 * cs;
          }
          if (!lw.is_swa && opts_.global_kv_quant != tq_kv::VellumKvQuantMode::FP16) {
            tq_kv::fwht64_host(qp, false);
          }
        }
        for (int32_t kvh = 0; kvh < KV; ++kvh) {
          float kh[64], vh[64];
          std::memcpy(kh, k.data() + (static_cast<size_t>(m) * KV + kvh) * 64u, sizeof(kh));
          std::memcpy(vh, v.data() + (static_cast<size_t>(m) * KV + kvh) * 64u, sizeof(vh));
          for (int32_t i = 0; i < 32; ++i) {
            const float ang = static_cast<float>(rm.pos) * yarn_inv_freq_[static_cast<size_t>(i)];
            const float cs = std::cos(ang) * yarn_mscale_;
            const float sn = std::sin(ang) * yarn_mscale_;
            const float x0 = kh[i], x1 = kh[i + 32];
            kh[i] = x0 * cs - x1 * sn;
            kh[i + 32] = x0 * sn + x1 * cs;
          }
          if (lw.is_swa) {
            const int32_t rp = rm.pos % arch_.swa_ring;
            const size_t base =
                (((static_cast<size_t>(pool_idx) * opts_.max_slots + rm.slot) * KV + kvh) *
                     arch_.swa_ring +
                 rp) *
                64u;
            for (int32_t d = 0; d < 64; ++d) {
              host_swa_k_[base + d] = quant::f32_to_f16(kh[d]);
              host_swa_v_[base + d] = quant::f32_to_f16(vh[d]);
            }
          } else {
            const int32_t lp = rm.pos / opts_.kv_page_tokens;
            const int32_t ip = rm.pos - lp * opts_.kv_page_tokens;
            const int32_t pp = host_page_table_[static_cast<size_t>(rm.slot) * max_pages_per_slot_ + lp];
            const size_t hs =
                ((static_cast<size_t>(pool_idx) * total_global_pages_ + pp) * KV + kvh) *
                    opts_.kv_page_tokens +
                ip;
            if (opts_.global_kv_quant == tq_kv::VellumKvQuantMode::FP16) {
              auto* kd = reinterpret_cast<uint16_t*>(host_glob_k_.data() + hs * 128u);
              auto* vd = reinterpret_cast<uint16_t*>(host_glob_v_.data() + hs * 128u);
              for (int32_t d = 0; d < 64; ++d) {
                kd[d] = quant::f32_to_f16(kh[d]);
                vd[d] = quant::f32_to_f16(vh[d]);
              }
            } else if (opts_.global_kv_quant == tq_kv::VellumKvQuantMode::TQ8) {
              tq_kv::tq8_quantize_64_host(
                  kh, reinterpret_cast<int8_t*>(host_glob_k_.data() + hs * 64u), &host_glob_k_sc_[hs]);
              tq_kv::tq8_quantize_64_host(
                  vh, reinterpret_cast<int8_t*>(host_glob_v_.data() + hs * 64u), &host_glob_v_sc_[hs]);
            } else {
              tq_kv::tq4_quantize_64_host(kh, true, host_glob_k_.data() + hs * 32u, &host_glob_k_sc_[hs]);
              tq_kv::tq4_quantize_64_host(vh, false, host_glob_v_.data() + hs * 32u, &host_glob_v_sc_[hs]);
            }
          }
        }
      }

      // Attention with Attention Sinks & GQA 8:1.
      const float* sinks = reinterpret_cast<const float*>(lw.attn_sinks.data);
      const int32_t gqa = H / KV;
      for (int32_t m = 0; m < M; ++m) {
        const auto rm = metas[static_cast<size_t>(m)];
        const int32_t t_end = rm.pos + 1;
        const int32_t t_start = lw.is_swa ? std::max(0, t_end - arch_.sliding_window) : 0;
        for (int32_t qh = 0; qh < H; ++qh) {
          const int32_t kvh = qh / gqa;
          const float* qp = q.data() + (static_cast<size_t>(m) * H + qh) * 64u;
          float mx = sinks[qh];
          float den = 1.0f;
          float acc[64] = {};
          for (int32_t t = t_start; t < t_end; ++t) {
            float kh[64], vh[64];
            if (lw.is_swa) {
              const int32_t rp = t % arch_.swa_ring;
              const size_t base =
                  (((static_cast<size_t>(pool_idx) * opts_.max_slots + rm.slot) * KV + kvh) *
                       arch_.swa_ring +
                   rp) *
                  64u;
              for (int32_t d = 0; d < 64; ++d) {
                kh[d] = quant::f16_to_f32(host_swa_k_[base + d]);
                vh[d] = quant::f16_to_f32(host_swa_v_[base + d]);
              }
            } else {
              const int32_t lp = t / opts_.kv_page_tokens;
              const int32_t ip = t - lp * opts_.kv_page_tokens;
              const int32_t pp = host_page_table_[static_cast<size_t>(rm.slot) * max_pages_per_slot_ + lp];
              const size_t hs =
                  ((static_cast<size_t>(pool_idx) * total_global_pages_ + pp) * KV + kvh) *
                      opts_.kv_page_tokens +
                  ip;
              if (opts_.global_kv_quant == tq_kv::VellumKvQuantMode::FP16) {
                const auto* kd = reinterpret_cast<const uint16_t*>(host_glob_k_.data() + hs * 128u);
                const auto* vd = reinterpret_cast<const uint16_t*>(host_glob_v_.data() + hs * 128u);
                for (int32_t d = 0; d < 64; ++d) {
                  kh[d] = quant::f16_to_f32(kd[d]);
                  vh[d] = quant::f16_to_f32(vd[d]);
                }
              } else if (opts_.global_kv_quant == tq_kv::VellumKvQuantMode::TQ8) {
                tq_kv::tq8_dequantize_64_host(
                    reinterpret_cast<const int8_t*>(host_glob_k_.data() + hs * 64u),
                    host_glob_k_sc_[hs], kh);
                tq_kv::tq8_dequantize_64_host(
                    reinterpret_cast<const int8_t*>(host_glob_v_.data() + hs * 64u),
                    host_glob_v_sc_[hs], vh);
              } else {
                tq_kv::tq4_dequantize_64_host(host_glob_k_.data() + hs * 32u, host_glob_k_sc_[hs], kh);
                tq_kv::tq4_dequantize_64_host(host_glob_v_.data() + hs * 32u, host_glob_v_sc_[hs], vh);
              }
            }
            float dot = 0.0f;
            for (int32_t d = 0; d < 64; ++d) dot += qp[d] * kh[d];
            dot *= 0.125f;
            const float new_mx = std::max(mx, dot);
            const float a = std::exp(mx - new_mx);
            const float p = std::exp(dot - new_mx);
            for (int32_t d = 0; d < 64; ++d) acc[d] = acc[d] * a + p * vh[d];
            den = den * a + p;
            mx = new_mx;
          }
          for (int32_t d = 0; d < 64; ++d) acc[d] /= den;
          if (!lw.is_swa && opts_.global_kv_quant != tq_kv::VellumKvQuantMode::FP16) {
            tq_kv::fwht64_host(acc, true);
          }
          std::memcpy(attn_o.data() + (static_cast<size_t>(m) * H + qh) * 64u, acc, sizeof(acc));
        }
      }

      // O-proj + residual add (Q8_0 or F32).
      dense_matvec(lw.attn_output_weight, lw.attn_output_bias, attn_o.data(), h.data(), M, D, Qdim, true);
      apply_dyn_lora_host(l, 3, attn_o.data(), h.data());

      // Post-attention RMSNorm (with optional FFN loop controller) + Router Top-4 Softmax + MXFP4 MoE.
      if (vis.apply_ctrl) {
        const auto& ll = loop_sidecar_.layers[static_cast<size_t>(l - loop_sidecar_.start)];
        host_loop_ctrl(ll, 3, h.data(), loop_x_ctrl.data());
        rmsnorm(loop_x_ctrl.data(), reinterpret_cast<const float*>(lw.post_attn_norm.data), hn.data(), M);
      } else {
        rmsnorm(h.data(), reinterpret_cast<const float*>(lw.post_attn_norm.data), hn.data(), M);
      }
      const float* rw = reinterpret_cast<const float*>(lw.router_weight.data);
      const float* rb = reinterpret_cast<const float*>(lw.router_bias.data);
      const float* gb = reinterpret_cast<const float*>(lw.gate_exps_bias.data);
      const float* ub = reinterpret_cast<const float*>(lw.up_exps_bias.data);
      const float* db = reinterpret_cast<const float*>(lw.down_exps_bias.data);

      std::vector<float> mid(static_cast<size_t>(I));
      for (int32_t m = 0; m < M; ++m) {
        const float* xr = hn.data() + static_cast<size_t>(m) * D;
        std::vector<float> rlogits(static_cast<size_t>(arch_.n_experts));
        for (int32_t e = 0; e < arch_.n_experts; ++e) {
          float s = rb[e];
          const float* wr = rw + static_cast<size_t>(e) * D;
          for (int32_t c = 0; c < D; ++c) s += wr[c] * xr[c];
          rlogits[static_cast<size_t>(e)] = s;
        }
        std::array<int32_t, 4> ids{};
        std::array<float, 4> vals{};
        std::vector<uint8_t> used(static_cast<size_t>(arch_.n_experts), 0u);
        for (int k_i = 0; k_i < arch_.top_k; ++k_i) {
          int32_t best = -1;
          float bv = -1e30f;
          for (int32_t e = 0; e < arch_.n_experts; ++e) {
            if (used[static_cast<size_t>(e)]) continue;
            if (best < 0 || rlogits[static_cast<size_t>(e)] > bv) {
              best = e;
              bv = rlogits[static_cast<size_t>(e)];
            }
          }
          used[static_cast<size_t>(best)] = 1u;
          ids[static_cast<size_t>(k_i)] = best;
          vals[static_cast<size_t>(k_i)] = bv;
        }
        float mxv = vals[0];
        for (int k_i = 1; k_i < arch_.top_k; ++k_i) mxv = std::max(mxv, vals[static_cast<size_t>(k_i)]);
        std::array<float, 4> wts{};
        float sum = 0.0f;
        for (int k_i = 0; k_i < arch_.top_k; ++k_i) {
          wts[static_cast<size_t>(k_i)] = std::exp(vals[static_cast<size_t>(k_i)] - mxv);
          sum += wts[static_cast<size_t>(k_i)];
        }
        for (int k_i = 0; k_i < arch_.top_k; ++k_i) wts[static_cast<size_t>(k_i)] /= sum;

        const size_t nblk_d = static_cast<size_t>(D) / 32u;
        const size_t nblk_i = static_cast<size_t>(I) / 32u;
        for (int k_i = 0; k_i < arch_.top_k; ++k_i) {
          const int32_t e = ids[static_cast<size_t>(k_i)];
          const float wt = wts[static_cast<size_t>(k_i)];
          const uint8_t* wg_e = lw.gate_exps_weight.data + static_cast<size_t>(e) * lw.gate_expert_stride_bytes;
          const uint8_t* wu_e = lw.up_exps_weight.data + static_cast<size_t>(e) * lw.up_expert_stride_bytes;
          const uint8_t* wd_e = lw.down_exps_weight.data + static_cast<size_t>(e) * lw.down_expert_stride_bytes;
          for (int32_t ri = 0; ri < I; ++ri) {
            float sg = gb[static_cast<size_t>(e) * I + ri];
            float su = ub[static_cast<size_t>(e) * I + ri];
            const uint8_t* gr = wg_e + static_cast<size_t>(ri) * nblk_d * 17u;
            const uint8_t* ur = wu_e + static_cast<size_t>(ri) * nblk_d * 17u;
            for (size_t b = 0; b < nblk_d; ++b) {
              const float scg = hearth_detail::host_mxfp4_half_scale(gr[b * 17u]);
              const float scu = hearth_detail::host_mxfp4_half_scale(ur[b * 17u]);
              for (int j = 0; j < 16; ++j) {
                const uint8_t gby = gr[b * 17u + 1u + j];
                const uint8_t uby = ur[b * 17u + 1u + j];
                sg += scg * hearth_detail::host_mxfp4_val(gby & 0x0fu) * xr[b * 32u + j];
                sg += scg * hearth_detail::host_mxfp4_val(gby >> 4u) * xr[b * 32u + 16u + j];
                su += scu * hearth_detail::host_mxfp4_val(uby & 0x0fu) * xr[b * 32u + j];
                su += scu * hearth_detail::host_mxfp4_val(uby >> 4u) * xr[b * 32u + 16u + j];
              }
            }
            mid[static_cast<size_t>(ri)] =
                hearth_detail::host_swiglu(sg, su, arch_.swiglu_alpha, arch_.swiglu_limit);
          }
          for (int32_t c = 0; c < D; ++c) {
            float sd = db[static_cast<size_t>(e) * D + c];
            const uint8_t* dr = wd_e + static_cast<size_t>(c) * nblk_i * 17u;
            for (size_t b = 0; b < nblk_i; ++b) {
              const float scd = hearth_detail::host_mxfp4_half_scale(dr[b * 17u]);
              for (int j = 0; j < 16; ++j) {
                const uint8_t dby = dr[b * 17u + 1u + j];
                sd += scd * hearth_detail::host_mxfp4_val(dby & 0x0fu) * mid[b * 32u + j];
                sd += scd * hearth_detail::host_mxfp4_val(dby >> 4u) * mid[b * 32u + 16u + j];
              }
            }
            h[static_cast<size_t>(m) * D + c] += wt * sd;
          }
        }
      }
      if (vis.record_state) {
        const int32_t st_idx = loop_sidecar_.end - 1 - l;
        host_unit_rms(h.data(), cur_states.data() + static_cast<size_t>(st_idx) * M * D, M, 1e-6f);
      }
      if (vis.swap_states) {
        std::swap(prev_states, cur_states);
      }
    }

    // Final RMSNorm + Unembed for requested logit rows.
    const int32_t M_logit = static_cast<int32_t>(logit_rows.size());
    host_logits_.assign(static_cast<size_t>(M_logit) * static_cast<size_t>(arch_.vocab_size), 0.0f);
    host_argmax_ids_.assign(static_cast<size_t>(M_logit), 0);
    if (M_logit > 0) {
      std::vector<float> lh(static_cast<size_t>(M_logit) * D);
      std::vector<float> lhn(static_cast<size_t>(M_logit) * D);
      for (int32_t i = 0; i < M_logit; ++i) {
        std::memcpy(lh.data() + static_cast<size_t>(i) * D,
                    h.data() + static_cast<size_t>(logit_rows[static_cast<size_t>(i)]) * D,
                    static_cast<size_t>(D) * sizeof(float));
      }
      rmsnorm(lh.data(), reinterpret_cast<const float*>(host_weights_.output_norm.data), lhn.data(), M_logit);
      q8_matvec(host_weights_.output_weight.data, nullptr, lhn.data(), host_logits_.data(),
                M_logit, arch_.vocab_size, D, false);
      for (int32_t m = 0; m < M_logit; ++m) {
        const float* row = host_logits_.data() + static_cast<size_t>(m) * static_cast<size_t>(arch_.vocab_size);
        float bv = -std::numeric_limits<float>::infinity();
        int32_t bi = arch_.vocab_size;
        for (int32_t v = 0; v < arch_.vocab_size; ++v) {
          const float val = row[v];
          if (val == val && (val > bv || (val == bv && v < bi))) {
            bv = val;
            bi = v;
          }
        }
        host_argmax_ids_[static_cast<size_t>(m)] = (bi < arch_.vocab_size) ? bi : 0;
      }
    }
    out.logits = std::span<float>(host_logits_.data(), host_logits_.size());
    out.argmax_ids = std::span<const int32_t>(host_argmax_ids_.data(), host_argmax_ids_.size());
    out.ring_replayed = false;
    return true;
  }

  HearthInitOptions opts_{};
  HearthArchConfig arch_{};
  HearthDeviceInfo dev_info_{};
  std::array<float, 32> yarn_inv_freq_{};
  float yarn_mscale_ = 1.0f;

  bool initialized_ = false;
  bool model_loaded_ = false;
  int32_t max_pages_per_slot_ = 0;
  uint32_t total_global_pages_ = 0;
  uint64_t global_kv_bytes_ = 0;
  uint64_t swa_kv_bytes_ = 0;
  uint64_t kv_gen_counter_ = 0;

  HearthLoopSidecar loop_sidecar_{};
  bool loop_active_ = false;
  int32_t loop_passes_ = 1;
  int32_t num_dyn_loras_ = 0;
  int32_t max_dyn_lora_rank_ = 0;
  std::vector<std::array<HostDynLoraProj, 4>> host_dyn_loras_;
  int32_t n_swa_kv_slots_ = 0;
  int32_t n_glob_kv_slots_ = 0;
  std::vector<LayerVisit> visits_;

  std::vector<SlotBook> slots_;
  std::vector<int32_t> free_pages_;

  // Host reference buffers (unused when Catalyst-AQL is active).
  std::unique_ptr<HearthGgufBundle> host_bundle_;
  HearthModelWeights host_weights_{};
  std::vector<std::vector<uint8_t>> host_merged_tensors_;
  std::vector<uint16_t> host_swa_k_, host_swa_v_;
  std::vector<uint8_t> host_glob_k_, host_glob_v_;
  std::vector<uint16_t> host_glob_k_sc_, host_glob_v_sc_;
  std::vector<int32_t> host_page_table_;
  std::vector<float> host_logits_;
  std::vector<int32_t> host_argmax_ids_;
};

}  // namespace kps::keel
