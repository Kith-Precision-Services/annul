// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// KPS Keel — Clean-Room Catalyst-AQL NemoChonk (Mistral 5 Nano / Flash) Engine.
//
// Direct /dev/kfd user-mode AQL execution (zero ROCm/HIP/HSA host linkage) with
// offline-compiled zero-spill gfx1151 HSACO, 8-thread SOA Q8_0 + MXFP4 repacking
// with MADV_DONTNEED page-cache hygiene, fused 3-stream Wide Residual, fused
// 24-WG 3-Householder GDP, DSA Sparse MQA-256, Latent Shortcut MXFP4 MoE, and
// native built-in MTP (depth 1..3) with exact GDP state rollback.
// Also includes a full C++20 host reference path when ANNUL_HAS_CATALYST_AQL=0.

#pragma once

#include "kps/keel/nemochonk_aql_kernels.hpp"
#include "kps/keel/nemochonk_gguf_loader.hpp"

#if defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL
#include "kps/keel/catalyst_aql_runtime.hpp"
#include "kps/keel/catalyst_kv_bands.hpp"
#if defined(__linux__)
#include <sys/mman.h>
#endif
#elif defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL
#include "kps/keel/catalyst_metal_runtime.hpp"
#endif

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <deque>
#include <limits>
#include <memory>
#include <numeric>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace kps::keel {

struct NemoChonkInitOptions {
  int32_t device_ordinal = 0;
  int32_t max_ctx = 8192;
  int32_t max_batch = 512;
  int32_t max_slots = 1;
  int32_t warm_mtp_max_tokens = 32;
  bool elastic_kv = true;
  std::string hsaco_path;
};

struct NemoChonkStepStats {
  int32_t tokens_emitted = 0;
  int32_t mtp_proposed = 0;
  int32_t mtp_accepted = 0;
  double wall_ms = 0.0;
};

class NemoChonkAqlEngine {
 public:
  NemoChonkAqlEngine() = default;
  ~NemoChonkAqlEngine() { shutdown(); }

  NemoChonkAqlEngine(const NemoChonkAqlEngine&) = delete;
  NemoChonkAqlEngine& operator=(const NemoChonkAqlEngine&) = delete;

  [[nodiscard]] const NemoChonkArchConfig& arch() const noexcept { return arch_; }
  [[nodiscard]] int32_t max_slots() const noexcept { return std::max<int32_t>(1, opts_.max_slots); }
  [[nodiscard]] int32_t active_slot() const noexcept { return active_slot_; }
  [[nodiscard]] int32_t pos() const noexcept { return slot_pos(active_slot_); }
  [[nodiscard]] const char* backend_name() const noexcept {
#if defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL
    return "catalyst-aql";
#elif defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL
    return "catalyst-metal";
#else
    return "host-ref";
#endif
  }
  [[nodiscard]] int32_t slot_pos(int32_t slot) const noexcept {
    if (slot < 0 || slot >= max_slots()) return 0;
#if defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL
    return (static_cast<size_t>(slot) < slots_.size()) ? slots_[static_cast<size_t>(slot)].cur_pos : 0;
#elif defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL
    return (static_cast<size_t>(slot) < mslots_.size()) ? mslots_[static_cast<size_t>(slot)].cur_pos : 0;
#else
    return (static_cast<size_t>(slot) < host_slots_.size()) ? host_slots_[static_cast<size_t>(slot)].cur_pos : 0;
#endif
  }
  [[nodiscard]] bool has_mtp() const noexcept { return arch_.n_mtp_blocks > 0; }
  [[nodiscard]] bool elastic_kv_enabled() const noexcept {
#if defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL
    return elastic_kv_active_;
#elif defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL
    return metal_elastic_kv_active_;
#else
    return false;
#endif
  }
  [[nodiscard]] size_t idx_scores_bytes() const noexcept {
#if defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL
    return idx_scores_buf_.size;
#elif defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL
    return m_idx_scores_buf_.size;
#else
    return 0;
#endif
  }
  [[nodiscard]] size_t slot_kv_resident_bytes(int32_t slot) const noexcept {
#if defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL
    if (slot < 0 || static_cast<size_t>(slot) >= slots_.size()) return 0;
    const auto& s = slots_[static_cast<size_t>(slot)];
    if (elastic_kv_active_) return s.dsa_kv_bands.resident_bytes() + s.dsa_idx_bands.resident_bytes();
    return s.dsa_k_buf.size + s.dsa_v_buf.size + s.dsa_idx_k_buf.size;
#elif defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL
    if (slot < 0 || static_cast<size_t>(slot) >= mslots_.size()) return 0;
    const auto& s = mslots_[static_cast<size_t>(slot)];
    return s.kv_chunks.size() * m_chunk_total_bytes_;
#else
    (void)slot;
    return 0;
#endif
  }
  [[nodiscard]] size_t slot_kv_reserved_bytes(int32_t slot) const noexcept {
#if defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL
    if (slot < 0 || static_cast<size_t>(slot) >= slots_.size()) return 0;
    const auto& s = slots_[static_cast<size_t>(slot)];
    if (elastic_kv_active_) return s.dsa_kv_bands.reserved_bytes() + s.dsa_idx_bands.reserved_bytes();
    return s.dsa_k_buf.size + s.dsa_v_buf.size + s.dsa_idx_k_buf.size;
#elif defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL
    if (slot < 0 || static_cast<size_t>(slot) >= mslots_.size()) return 0;
    return m_kv_max_chunks_ * m_chunk_total_bytes_;
#else
    (void)slot;
    return 0;
#endif
  }
  [[nodiscard]] size_t slot_gdp_resident_bytes(int32_t slot) const noexcept {
#if defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL
    if (slot < 0 || static_cast<size_t>(slot) >= slots_.size()) return 0;
    const auto& s = slots_[static_cast<size_t>(slot)];
    return s.gdp_ssm_buf.size + s.gdp_conv_buf.size;
#elif defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL
    if (slot < 0 || static_cast<size_t>(slot) >= mslots_.size()) return 0;
    const auto& s = mslots_[static_cast<size_t>(slot)];
    return s.gdp_ssm_buf.size + s.gdp_conv_buf.size;
#else
    (void)slot;
    return 0;
#endif
  }
  [[nodiscard]] size_t slot_checkpoint_bytes(int32_t slot) const noexcept {
#if defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL
    if (slot < 0 || static_cast<size_t>(slot) >= slots_.size()) return 0;
    const auto& s = slots_[static_cast<size_t>(slot)];
    return s.ckpt_valid ? (s.ckpt_ssm.size() + s.ckpt_conv.size()) : 0;
#elif defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL
    if (slot < 0 || static_cast<size_t>(slot) >= mslots_.size()) return 0;
    const auto& s = mslots_[static_cast<size_t>(slot)];
    return s.ckpt_valid ? (s.ckpt_ssm.size() + s.ckpt_conv.size()) : 0;
#else
    (void)slot;
    return 0;
#endif
  }
  [[nodiscard]] size_t total_checkpoint_bytes() const noexcept {
    size_t tot = 0;
    for (int32_t i = 0; i < max_slots(); ++i) tot += slot_checkpoint_bytes(i);
    return tot;
  }
  // Save a lightweight host-RAM GDP state checkpoint at the slot's current pos so
  // partial prefix reuse (e.g. when a client strips assistant thinking on the next
  // turn) restores exact recurrent state while keeping all DSA KV rows intact.
  bool save_slot_checkpoint(int32_t slot) {
    if (slot < 0 || slot >= max_slots()) return false;
#if defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL
    if (static_cast<size_t>(slot) >= slots_.size()) return false;
    auto& s = slots_[static_cast<size_t>(slot)];
    if (s.cur_pos <= 0 || !s.gdp_ssm_buf.cpu_ptr || !s.gdp_conv_buf.cpu_ptr) return false;
    s.ckpt_ssm.resize(s.gdp_ssm_buf.size);
    s.ckpt_conv.resize(s.gdp_conv_buf.size);
    std::atomic_thread_fence(std::memory_order_acquire);
    std::memcpy(s.ckpt_ssm.data(), s.gdp_ssm_buf.cpu_ptr, s.gdp_ssm_buf.size);
    std::memcpy(s.ckpt_conv.data(), s.gdp_conv_buf.cpu_ptr, s.gdp_conv_buf.size);
    s.ckpt_trunk_h = s.trunk_last_h;
    s.ckpt_pos = s.cur_pos;
    s.ckpt_valid = true;
    return true;
#elif defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL
    if (static_cast<size_t>(slot) >= mslots_.size()) return false;
    auto& s = mslots_[static_cast<size_t>(slot)];
    if (s.cur_pos <= 0 || !s.gdp_ssm_buf.host_ptr || !s.gdp_conv_buf.host_ptr) return false;
    s.ckpt_ssm.resize(s.gdp_ssm_buf.size);
    s.ckpt_conv.resize(s.gdp_conv_buf.size);
    std::atomic_thread_fence(std::memory_order_acquire);
    std::memcpy(s.ckpt_ssm.data(), s.gdp_ssm_buf.host_ptr, s.gdp_ssm_buf.size);
    std::memcpy(s.ckpt_conv.data(), s.gdp_conv_buf.host_ptr, s.gdp_conv_buf.size);
    s.ckpt_trunk_h = s.trunk_last_h;
    s.ckpt_pos = s.cur_pos;
    s.ckpt_valid = true;
    return true;
#else
    if (static_cast<size_t>(slot) >= host_slots_.size()) return false;
    auto& s = host_slots_[static_cast<size_t>(slot)];
    if (s.cur_pos <= 0) return false;
    s.ckpt_ssm = s.gdp_ssm;
    s.ckpt_conv = s.gdp_conv;
    s.ckpt_trunk_h = s.trunk_last_h;
    s.ckpt_pos = s.cur_pos;
    s.ckpt_valid = true;
    return true;
#endif
  }
  bool restore_slot_checkpoint(int32_t slot, int32_t& out_pos) {
    out_pos = 0;
    if (slot < 0 || slot >= max_slots()) return false;
#if defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL
    if (static_cast<size_t>(slot) >= slots_.size()) return false;
    auto& s = slots_[static_cast<size_t>(slot)];
    if (!s.ckpt_valid || !s.gdp_ssm_buf.cpu_ptr || !s.gdp_conv_buf.cpu_ptr ||
        s.ckpt_ssm.size() != s.gdp_ssm_buf.size || s.ckpt_conv.size() != s.gdp_conv_buf.size) {
      return false;
    }
    std::memcpy(s.gdp_ssm_buf.cpu_ptr, s.ckpt_ssm.data(), s.ckpt_ssm.size());
    std::memcpy(s.gdp_conv_buf.cpu_ptr, s.ckpt_conv.data(), s.ckpt_conv.size());
    std::atomic_thread_fence(std::memory_order_release);
    s.trunk_last_h = s.ckpt_trunk_h;
    s.cur_pos = s.ckpt_pos;
    s.mtp_pos = std::max(0, s.ckpt_pos - 1);
    s.mtp_valid_start = std::max(0, s.ckpt_pos - 1);
    out_pos = s.ckpt_pos;
    return true;
#elif defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL
    if (static_cast<size_t>(slot) >= mslots_.size()) return false;
    auto& s = mslots_[static_cast<size_t>(slot)];
    if (!s.ckpt_valid || !s.gdp_ssm_buf.host_ptr || !s.gdp_conv_buf.host_ptr ||
        s.ckpt_ssm.size() != s.gdp_ssm_buf.size || s.ckpt_conv.size() != s.gdp_conv_buf.size) {
      return false;
    }
    std::memcpy(s.gdp_ssm_buf.host_ptr, s.ckpt_ssm.data(), s.ckpt_ssm.size());
    std::memcpy(s.gdp_conv_buf.host_ptr, s.ckpt_conv.data(), s.ckpt_conv.size());
    std::atomic_thread_fence(std::memory_order_release);
    s.trunk_last_h = s.ckpt_trunk_h;
    s.cur_pos = s.ckpt_pos;
    s.mtp_pos = std::max(0, s.ckpt_pos - 1);
    s.mtp_valid_start = std::max(0, s.ckpt_pos - 1);
    out_pos = s.ckpt_pos;
    return true;
#else
    if (static_cast<size_t>(slot) >= host_slots_.size()) return false;
    auto& s = host_slots_[static_cast<size_t>(slot)];
    if (!s.ckpt_valid) return false;
    s.gdp_ssm = s.ckpt_ssm;
    s.gdp_conv = s.ckpt_conv;
    s.trunk_last_h = s.ckpt_trunk_h;
    s.cur_pos = s.ckpt_pos;
    s.mtp_pos = std::max(0, s.ckpt_pos - 1);
    s.mtp_valid_start = std::max(0, s.ckpt_pos - 1);
    out_pos = s.ckpt_pos;
    return true;
#endif
  }
  void clear_slot_checkpoint(int32_t slot) noexcept {
    if (slot < 0 || slot >= max_slots()) return;
#if defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL
    if (static_cast<size_t>(slot) >= slots_.size()) return;
    auto& s = slots_[static_cast<size_t>(slot)];
    s.ckpt_valid = false;
    s.ckpt_pos = 0;
    std::vector<uint8_t>().swap(s.ckpt_ssm);
    std::vector<uint8_t>().swap(s.ckpt_conv);
    s.ckpt_trunk_h.clear();
#elif defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL
    if (static_cast<size_t>(slot) >= mslots_.size()) return;
    auto& s = mslots_[static_cast<size_t>(slot)];
    s.ckpt_valid = false;
    s.ckpt_pos = 0;
    std::vector<uint8_t>().swap(s.ckpt_ssm);
    std::vector<uint8_t>().swap(s.ckpt_conv);
    s.ckpt_trunk_h.clear();
#else
    if (static_cast<size_t>(slot) >= host_slots_.size()) return;
    auto& s = host_slots_[static_cast<size_t>(slot)];
    s.ckpt_valid = false;
    s.ckpt_pos = 0;
    s.ckpt_ssm.clear();
    s.ckpt_conv.clear();
    s.ckpt_trunk_h.clear();
#endif
  }
  [[nodiscard]] size_t total_kv_resident_bytes() const noexcept {
#if defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL
    size_t tot = idx_scores_buf_.size;
    for (int32_t i = 0; i < static_cast<int32_t>(slots_.size()); ++i) tot += slot_kv_resident_bytes(i);
    return tot;
#elif defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL
    size_t tot = m_idx_scores_buf_.size;
    for (int32_t i = 0; i < static_cast<int32_t>(mslots_.size()); ++i) tot += slot_kv_resident_bytes(i);
    return tot;
#else
    return 0;
#endif
  }
  [[nodiscard]] size_t total_kv_reserved_bytes() const noexcept {
#if defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL
    size_t tot = 0;
    for (int32_t i = 0; i < static_cast<int32_t>(slots_.size()); ++i) tot += slot_kv_reserved_bytes(i);
    return tot;
#elif defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL
    size_t tot = 0;
    for (int32_t i = 0; i < static_cast<int32_t>(mslots_.size()); ++i) tot += slot_kv_reserved_bytes(i);
    return tot;
#else
    return 0;
#endif
  }
  [[nodiscard]] size_t total_gdp_resident_bytes() const noexcept {
#if defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL
    size_t tot = 0;
    for (int32_t i = 0; i < static_cast<int32_t>(slots_.size()); ++i) tot += slot_gdp_resident_bytes(i);
    return tot;
#elif defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL
    size_t tot = 0;
    for (int32_t i = 0; i < static_cast<int32_t>(mslots_.size()); ++i) tot += slot_gdp_resident_bytes(i);
    return tot;
#else
    return 0;
#endif
  }
  [[nodiscard]] size_t elastic_kv_resident_bytes() const noexcept {
    return total_kv_resident_bytes();
  }
  [[nodiscard]] size_t elastic_kv_reserved_bytes() const noexcept {
    return total_kv_reserved_bytes();
  }

  bool init(const NemoChonkInitOptions& opts, std::string& err) {
    (void)err;
    shutdown();
    opts_ = opts;
#if defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL
    catalyst::KfdRuntimeConfig rcfg{};
    rcfg.device_ordinal = static_cast<uint32_t>(std::max(0, opts_.device_ordinal));
    rcfg.queue_ring_packets = 4096u;
    rcfg.max_wait_total_ms = 120000u;
    kfd_ = std::make_unique<catalyst::KfdRuntime>(rcfg);
    if (!kfd_->init(err)) {
      kfd_.reset();
      return false;
    }
    if (opts_.hsaco_path.empty()) {
      err = "NemoChonkInitOptions::hsaco_path is required for Catalyst-AQL";
      shutdown();
      return false;
    }
    if (!kfd_->load_hsaco_file(opts_.hsaco_path, hsaco_, err)) {
      shutdown();
      return false;
    }
    if (!resolve_kernels(err)) {
      shutdown();
      return false;
    }
#elif defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL
    if (!metal_dev_.init(opts_.device_ordinal, err)) return false;
    if (!metal_mod_.load_default_directory(metal_dev_, err)) {
      shutdown();
      return false;
    }
    if (!resolve_metal_kernels(err)) {
      shutdown();
      return false;
    }
#endif
    initialized_ = true;
    return true;
  }

  bool load_model(std::string_view gguf_path, std::string& err) {
    if (!initialized_) {
      err = "NemoChonkAqlEngine::init must be called before load_model";
      return false;
    }
    try {
      auto bundle = HearthGgufBundle::open(std::string(gguf_path));
      return load_from_bundle(std::move(bundle), err);
    } catch (const std::exception& ex) {
      err = std::string("NemoChonk load_model failed: ") + ex.what();
      return false;
    }
  }

  bool load_model_from_memory(std::vector<std::span<const uint8_t>> shards, std::string& err) {
    if (!initialized_) {
      err = "NemoChonkAqlEngine::init must be called before load_model_from_memory";
      return false;
    }
    try {
      auto bundle = HearthGgufBundle::from_memory_shards(std::move(shards));
      return load_from_bundle(std::move(bundle), err);
    } catch (const std::exception& ex) {
      err = std::string("NemoChonk load_model_from_memory failed: ") + ex.what();
      return false;
    }
  }

  bool select_slot(int32_t slot) noexcept {
    if (slot < 0 || slot >= max_slots()) return false;
    active_slot_ = slot;
    return true;
  }

  void release_idx_scores_if_idle() noexcept {
#if defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL
    if (kfd_) kfd_->free_buffer(idx_scores_buf_);
#elif defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL
    metal_dev_.free_shared(m_idx_scores_buf_);
#endif
  }

  void reset_slot(int32_t slot) {
    if (slot < 0 || slot >= max_slots()) return;
#if defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL
    if (static_cast<size_t>(slot) >= slots_.size()) return;
    auto& s = slots_[static_cast<size_t>(slot)];
    s.cur_pos = 0;
    s.mtp_pos = 0;
    s.mtp_valid_start = 0;
    clear_slot_checkpoint(slot);
    std::fill(s.trunk_last_h.begin(), s.trunk_last_h.end(), 0.0f);
    std::fill(s.mtp_last_h.begin(), s.mtp_last_h.end(), 0.0f);
    if (kfd_ && (s.gdp_ssm_buf.size || s.gdp_conv_buf.size)) {
      invalidate_slot_baked_plans(s);
      kfd_->free_buffer(s.gdp_ssm_buf);
      kfd_->free_buffer(s.gdp_conv_buf);
    }
    if (elastic_kv_active_) {
      while (s.dsa_backed_pages > 0) {
        --s.dsa_backed_pages;
        s.dsa_idx_bands.release(s.dsa_backed_pages);
        s.dsa_kv_bands.release(s.dsa_backed_pages);
      }
    } else {
      if (s.dsa_k_buf.cpu_ptr) std::memset(s.dsa_k_buf.cpu_ptr, 0, s.dsa_k_buf.size);
      if (s.dsa_v_buf.cpu_ptr) std::memset(s.dsa_v_buf.cpu_ptr, 0, s.dsa_v_buf.size);
      if (s.dsa_idx_k_buf.cpu_ptr) std::memset(s.dsa_idx_k_buf.cpu_ptr, 0, s.dsa_idx_k_buf.size);
    }
    bool any_active = false;
    for (const auto& sl : slots_) {
      if (sl.cur_pos > 0 || sl.dsa_backed_pages > 0 || sl.gdp_ssm_buf.size > 0) {
        any_active = true;
        break;
      }
    }
    if (!any_active && kfd_) kfd_->free_buffer(idx_scores_buf_);
#elif defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL
    if (static_cast<size_t>(slot) >= mslots_.size()) return;
    auto& s = mslots_[static_cast<size_t>(slot)];
    s.cur_pos = 0;
    s.mtp_pos = 0;
    s.mtp_valid_start = 0;
    clear_slot_checkpoint(slot);
    std::fill(s.trunk_last_h.begin(), s.trunk_last_h.end(), 0.0f);
    std::fill(s.mtp_last_h.begin(), s.mtp_last_h.end(), 0.0f);
    metal_dev_.free_shared(s.gdp_ssm_buf);
    metal_dev_.free_shared(s.gdp_conv_buf);
    for (auto& ch : s.kv_chunks) metal_dev_.free_shared(ch);
    s.kv_chunks.clear();
    metal_dev_.free_shared(s.chunk_ptrs_buf);
    bool any_active = false;
    for (const auto& sl : mslots_) {
      if (sl.cur_pos > 0 || !sl.kv_chunks.empty() || sl.gdp_ssm_buf.size > 0) {
        any_active = true;
        break;
      }
    }
    if (!any_active) {
      metal_dev_.free_shared(m_idx_scores_buf_);
      metal_dev_.free_shared(m_gdp_ssm_trace_buf_);
      metal_dev_.free_shared(m_gdp_conv_trace_buf_);
    }
#else
    if (static_cast<size_t>(slot) >= host_slots_.size()) return;
    auto& s = host_slots_[static_cast<size_t>(slot)];
    s.cur_pos = 0;
    s.mtp_pos = 0;
    s.mtp_valid_start = 0;
    clear_slot_checkpoint(slot);
    for (auto& v : s.gdp_ssm) std::fill(v.begin(), v.end(), 0.0f);
    for (auto& v : s.gdp_conv) std::fill(v.begin(), v.end(), 0.0f);
    for (auto& v : s.dsa_k) std::fill(v.begin(), v.end(), 0.0f);
    for (auto& v : s.dsa_v) std::fill(v.begin(), v.end(), 0.0f);
    for (auto& v : s.dsa_idx_k) std::fill(v.begin(), v.end(), 0.0f);
    std::fill(s.trunk_last_h.begin(), s.trunk_last_h.end(), 0.0f);
    std::fill(s.mtp_last_h.begin(), s.mtp_last_h.end(), 0.0f);
#endif
  }

  void reset_state() {
    reset_slot(active_slot_);
  }

  void shutdown() {
#if defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL
    if (kfd_) {
      for (auto& s : weight_slabs_) kfd_->free_buffer(s);
      weight_slabs_.clear();
      for (auto& sl : slots_) {
        invalidate_slot_baked_plans(sl, /*free_ka=*/true);
        kfd_->free_buffer(sl.gdp_ssm_buf);
        kfd_->free_buffer(sl.gdp_conv_buf);
        sl.dsa_idx_bands.shutdown();
        sl.dsa_kv_bands.shutdown();
        sl.dsa_backed_pages = 0;
        kfd_->free_buffer(sl.dsa_k_buf);
        kfd_->free_buffer(sl.dsa_v_buf);
        kfd_->free_buffer(sl.dsa_idx_k_buf);
      }
      slots_.clear();
      kfd_->free_buffer(gdp_ssm_trace_buf_);
      kfd_->free_buffer(gdp_conv_trace_buf_);
      dsa_kv_pages_ = 0;
      elastic_kv_active_ = false;
      kfd_->free_buffer(idx_scores_buf_);
      kfd_->free_buffer(scratch_buf_);
      kfd_->free_buffer(logits_buf_);
      kfd_->free_buffer(kernarg_buf_);
      kfd_->unload_hsaco(hsaco_);
      kfd_->shutdown();
      kfd_.reset();
    }
#elif defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL
    for (auto& s : m_weight_slabs_) metal_dev_.free_shared(s);
    m_weight_slabs_.clear();
    for (auto& sl : mslots_) {
      metal_dev_.free_shared(sl.gdp_ssm_buf);
      metal_dev_.free_shared(sl.gdp_conv_buf);
      for (auto& ch : sl.kv_chunks) metal_dev_.free_shared(ch);
      sl.kv_chunks.clear();
      metal_dev_.free_shared(sl.chunk_ptrs_buf);
    }
    mslots_.clear();
    metal_dev_.free_shared(m_gdp_ssm_trace_buf_);
    metal_dev_.free_shared(m_gdp_conv_trace_buf_);
    metal_dev_.free_shared(m_idx_scores_buf_);
    metal_dev_.free_shared(m_scratch_buf_);
    metal_dev_.free_shared(m_logits_buf_);
    metal_mod_.unload();
    metal_dev_.shutdown();
    metal_elastic_kv_active_ = false;
#else
    host_slots_.clear();
    host_bundle_.reset();
#endif
    active_slot_ = 0;
    model_loaded_ = false;
    initialized_ = false;
  }

  // Convenience prefill: runs all prompt tokens through trunk, returns next greedy token
  // (and optional full logits). If warm_mtp && has_mtp(), also populates blk.40's KV cache
  // for up to the last `opts_.warm_mtp_max_tokens` prompt positions (fast TTFT at long ctx!).
  bool prefill(
      std::span<const int32_t> tokens,
      int32_t& out_next_tok,
      std::vector<float>* out_last_logits,
      bool warm_mtp,
      std::string& err) {
    if (tokens.empty()) {
      err = "NemoChonk prefill requires at least 1 token";
      return false;
    }
    const int32_t N = static_cast<int32_t>(tokens.size());
    const int32_t base_m = active_mtp_pos();
    std::vector<float> all_h;
    std::vector<int32_t> argmax;
    const bool need_h = (warm_mtp && has_mtp() && N > 1 && opts_.warm_mtp_max_tokens > 0);
    if (!forward_trunk_impl(tokens, 1, argmax, out_last_logits, need_h ? &all_h : nullptr, err)) {
      return false;
    }
    out_next_tok = argmax[0];
    if (need_h) {
      const int32_t n_warm = std::min<int32_t>(N - 1, opts_.warm_mtp_max_tokens);
      const int32_t start_p = (N - 1) - n_warm;
      if (start_p > 0 || active_pos() == N) {
        set_active_mtp_valid_start(base_m + start_p);
      }
      const int32_t D = arch_.dim;
      for (int32_t p = start_p; p + 1 < N; ++p) {
        int32_t dummy_tok = 0;
        if (!forward_mtp_one_ext(tokens[static_cast<size_t>(p + 1)], base_m + p,
                                 all_h.data() + static_cast<size_t>(p) * D,
                                 /*compute_logits=*/false, dummy_tok, err)) {
          return false;
        }
      }
      set_active_mtp_pos(active_pos() - 1);
    } else {
      set_active_mtp_valid_start(std::max(0, active_pos() - 1));
      set_active_mtp_pos(std::max(0, active_pos() - 1));
    }
    return true;
  }

  // Run M tokens through the 40-block trunk starting at cur_pos_, updating KV & GDP state.
  // Advances cur_pos_ by M. Populates last_hidden_f32 [M, D] (post-output_norm for MTP!)
  // and computes logits + argmax for the last `n_logit_rows` tokens (1 for prefill, M for verify).
  bool forward_trunk(
      std::span<const int32_t> tokens,
      int32_t n_logit_rows,
      std::vector<int32_t>& out_argmax,
      std::vector<float>* out_last_logits,
      std::string& err) {
    return forward_trunk_impl(tokens, n_logit_rows, out_argmax, out_last_logits, nullptr, err);
  }

  bool forward_trunk_impl(
      std::span<const int32_t> tokens,
      int32_t n_logit_rows,
      std::vector<int32_t>& out_argmax,
      std::vector<float>* out_last_logits,
      std::vector<float>* out_all_h,
      std::string& err) {
    if (!model_loaded_) {
      err = "NemoChonk model not loaded";
      return false;
    }
    const int32_t M = static_cast<int32_t>(tokens.size());
    if (M <= 0) return true;
    if (active_pos() + M > opts_.max_ctx) {
      err = "NemoChonk context length exceeded max_ctx";
      return false;
    }
    if (n_logit_rows < 0 || n_logit_rows > M) n_logit_rows = 1;
    if (out_all_h) {
      out_all_h->clear();
      out_all_h->reserve(static_cast<size_t>(M) * arch_.dim);
    }

    // Chunk large prefills to opts_.max_batch
    if (M > opts_.max_batch) {
      int32_t off = 0;
      while (off < M) {
        const int32_t chunk = std::min(opts_.max_batch, M - off);
        const bool is_last = (off + chunk == M);
        const int32_t lr = is_last ? std::min(n_logit_rows, chunk) : 0;
        if (!forward_trunk_chunk(tokens.subspan(static_cast<size_t>(off), static_cast<size_t>(chunk)),
                                 lr, out_argmax, is_last ? out_last_logits : nullptr, out_all_h, err)) {
          return false;
        }
        off += chunk;
      }
      return true;
    }
    return forward_trunk_chunk(tokens, n_logit_rows, out_argmax, out_last_logits, out_all_h, err);
  }

  // Greedy speculative decode step using built-in MTP (depth 0 = plain decode, 1..3 = MTP).
  // Takes the last accepted token `cur_tok` (not yet fed into trunk if first decode step after prefill,
  // or already fed? Convention: `cur_tok` is the token to feed into trunk at cur_pos_!).
  // Emits 1..(1+mtp_depth) greedy tokens into `emitted`.
  bool decode_greedy_step(
      int32_t cur_tok,
      int32_t mtp_depth,
      std::vector<int32_t>& emitted,
      NemoChonkStepStats& stats,
      std::string& err) {
    emitted.clear();
    stats = {};
    const auto t0 = std::chrono::steady_clock::now();

    if (mtp_depth <= 0 || !has_mtp() || active_pos() + mtp_depth + 2 > opts_.max_ctx) {
      std::vector<int32_t> argmax;
      const int32_t one[1] = {cur_tok};
      if (!forward_trunk(one, 1, argmax, nullptr, err)) return false;
      emitted.push_back(argmax[0]);
      stats.tokens_emitted = 1;
      stats.wall_ms = std::chrono::duration<double, std::milli>(
                          std::chrono::steady_clock::now() - t0)
                          .count();
      return true;
    }

    // 1. Draft `mtp_depth` tokens sequentially using blk.40 (MTP) starting from last trunk hidden state!
    const int32_t D_draft = std::min<int32_t>(mtp_depth, 3);
    std::vector<int32_t> draft_tokens;
    draft_tokens.reserve(static_cast<size_t>(D_draft + 1));
    draft_tokens.push_back(cur_tok);

#if !(defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL) && \
    !(defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL)
    // Host reference path keeps simple snapshot+replay rollback.
    snapshot_gdp_state();
#endif
    const int32_t base_pos = active_pos();

    // Feed cur_tok through MTP using last trunk hidden state (from token at base_pos - 1) -> predicts next token!
    int32_t prev_tok = cur_tok;
    int32_t m_pos = std::max(0, base_pos - 1);
    bool use_trunk_h = true;
    for (int32_t d = 0; d < D_draft; ++d) {
      int32_t pred_tok = 0;
      if (!forward_mtp_one(prev_tok, m_pos, use_trunk_h, pred_tok, err)) return false;
      draft_tokens.push_back(pred_tok);
      prev_tok = pred_tok;
      m_pos += 1;
      use_trunk_h = false;
    }
    stats.mtp_proposed = D_draft;

    // 2. Verify all (1 + D_draft) tokens in ONE batched trunk forward pass (pre-baked AQL ring + per-token GDP trace!).
    std::vector<int32_t> verify_argmax;
    if (!forward_trunk_impl(draft_tokens, D_draft + 1, verify_argmax, nullptr, nullptr, err)) {
      return false;
    }

    // 3. Greedy acceptance check
    int32_t n_acc = 0;
    for (int32_t d = 0; d < D_draft; ++d) {
      if (verify_argmax[static_cast<size_t>(d)] == draft_tokens[static_cast<size_t>(d + 1)]) {
        emitted.push_back(draft_tokens[static_cast<size_t>(d + 1)]);
        n_acc++;
      } else {
        emitted.push_back(verify_argmax[static_cast<size_t>(d)]);
        break;
      }
    }
    if (n_acc == D_draft) {
      // All drafts accepted — also emit the bonus token from the last verified position!
      emitted.push_back(verify_argmax[static_cast<size_t>(D_draft)]);
    }

    // 4. Reconcile exact state:
    // Zero-replay GPU rollback: restore per-token traced GDP state for slot (n_keep - 1),
    // copy post-output_norm hidden state row (n_keep - 1) into trunk_last_h, and rewind cur_pos!
    const int32_t n_keep = 1 + n_acc;
    if (n_keep < D_draft + 1) {
#if defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL
      auto& sl = slots_[static_cast<size_t>(active_slot_)];
      if (!restore_gdp_from_trace(sl, n_keep - 1, err)) return false;
      const int32_t D = arch_.dim;
      const float* final_h_ptr =
          reinterpret_cast<const float*>(scratch_buf_.cpu_bytes() + sc_.norm1_f32_off);
      std::memcpy(sl.trunk_last_h.data(),
                  final_h_ptr + static_cast<size_t>(n_keep - 1) * D,
                  static_cast<size_t>(D) * sizeof(float));
      sl.cur_pos = base_pos + n_keep;
#elif defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL
      auto& sl = mslots_[static_cast<size_t>(active_slot_)];
      if (!restore_gdp_from_trace_metal(sl, n_keep - 1, err)) return false;
      const int32_t D = arch_.dim;
      const float* final_h_ptr =
          reinterpret_cast<const float*>(m_scratch_buf_.host_bytes() + sc_.norm1_f32_off);
      std::memcpy(sl.trunk_last_h.data(),
                  final_h_ptr + static_cast<size_t>(n_keep - 1) * D,
                  static_cast<size_t>(D) * sizeof(float));
      sl.cur_pos = base_pos + n_keep;
#else
      restore_gdp_state();
      set_active_pos(base_pos);
      std::vector<int32_t> dummy_am;
      std::span<const int32_t> keep_span(draft_tokens.data(), static_cast<size_t>(n_keep));
      if (!forward_trunk_impl(keep_span, 0, dummy_am, nullptr, nullptr, err)) return false;
#endif
    }
    set_active_mtp_pos(std::max(0, active_pos() - 1));
    stats.mtp_accepted = n_acc;
    stats.tokens_emitted = static_cast<int32_t>(emitted.size());
    stats.wall_ms = std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - t0)
                        .count();
    return true;
  }

  // Batched multi-slot 1-token decode: reads ALL model weights ONCE across all B active
  // slots (mixed context lengths up to 1,048,576, elastic demand-backed KV + lazy GDP!).
  // If out_logits != nullptr, copies each row's full vocab logits for exact temperature/top_p sampling.
  bool forward_decode_slots(
      std::span<const int32_t> slot_ids,
      std::span<const int32_t> tokens,
      std::vector<int32_t>& out_argmax,
      std::vector<std::vector<float>>* out_logits,
      std::string& err) {
    if (!model_loaded_) {
      err = "NemoChonk model not loaded";
      return false;
    }
    if (slot_ids.empty() || slot_ids.size() != tokens.size()) {
      err = "forward_decode_slots requires non-empty matching slot_ids and tokens";
      return false;
    }
    const int32_t B = static_cast<int32_t>(slot_ids.size());
    if (B > max_slots()) {
      err = "forward_decode_slots batch exceeds max_slots";
      return false;
    }
    for (int32_t i = 0; i < B; ++i) {
      if (slot_ids[static_cast<size_t>(i)] < 0 || slot_ids[static_cast<size_t>(i)] >= max_slots()) {
        err = "forward_decode_slots invalid slot id";
        return false;
      }
      if (slot_pos(slot_ids[static_cast<size_t>(i)]) + 1 > opts_.max_ctx) {
        err = "NemoChonk context length exceeded max_ctx";
        return false;
      }
    }
#if defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL
    return forward_slots_aql(slot_ids, tokens, out_argmax, out_logits, err);
#elif defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL
    return forward_slots_metal(slot_ids, tokens, out_argmax, out_logits, err);
#else
    out_argmax.resize(static_cast<size_t>(B));
    if (out_logits) out_logits->resize(static_cast<size_t>(B));
    const int32_t prev = active_slot_;
    for (int32_t i = 0; i < B; ++i) {
      select_slot(slot_ids[static_cast<size_t>(i)]);
      std::vector<int32_t> am;
      std::vector<float> lg;
      const int32_t one[1] = {tokens[static_cast<size_t>(i)]};
      if (!forward_trunk_impl(one, 1, am, out_logits ? &lg : nullptr, nullptr, err)) {
        select_slot(prev);
        return false;
      }
      out_argmax[static_cast<size_t>(i)] = am[0];
      if (out_logits) (*out_logits)[static_cast<size_t>(i)] = std::move(lg);
      set_active_mtp_pos(std::max(0, active_pos() - 1));
    }
    select_slot(prev);
    return true;
#endif
  }

 private:
  enum class MatKind : int32_t { None = 0, Q8Soa = 1, BF16 = 2, F16 = 3, F32 = 4 };

  struct DevMatrix {
    MatKind kind = MatKind::None;
    uint64_t va = 0;        // Q8_0: W_qs; BF16/F16/F32: raw weights
    uint64_t sc_va = 0;     // Q8_0: W_d
    uint64_t bf16_va = 0;   // F32 matrices: BF16 shadow for M>=16 WMMA prefill
    int32_t sc_stride = 0;  // Q8_0: d_row_stride
    int32_t rows = 0;       // N_out
    int32_t cols = 0;       // K_in
  };

  struct DevMxfp4Exps {
    uint64_t qs_va = 0;
    uint64_t sc_va = 0;
    size_t qs_exp_stride = 0;
    size_t sc_exp_stride = 0;
    int32_t sc_row_stride = 0;
    int32_t rows = 0;
    int32_t cols = 0;
  };

  struct DevBlock {
    bool is_mtp = false;
    bool is_gdp = false;
    bool has_dsa_indexer = false;
    bool has_dense_ffn = false;
    bool has_moe = false;
    bool has_wide_residual = false;
    bool has_shortcut_moe = false;
    int32_t gdp_idx = -1;
    int32_t dsa_idx = -1;

    uint64_t hc_attn_read = 0, hc_attn_write = 0, hc_attn_mix = 0;
    uint64_t hc_ffn_read = 0, hc_ffn_write = 0, hc_ffn_mix = 0;
    uint64_t hc_moe_read = 0;
    uint64_t attn_norm = 0, ffn_norm = 0, ffn_pre_exp_norm = 0;

    DevMatrix attn_q, attn_k, attn_v, attn_out;

    // GDP
    uint64_t ssm_conv1d = 0, ssm_a = 0, ssm_dt_bias = 0, ssm_norm = 0;
    DevMatrix ssm_alpha, ssm_beta, attn_gate;

    // DSA indexer
    uint64_t idx_q_norm_w = 0, idx_q_norm_b = 0;
    uint64_t idx_k_norm_w = 0, idx_k_norm_b = 0;
    DevMatrix idx_q_b, idx_k, idx_proj;

    // Dense FFN
    DevMatrix ffn_up, ffn_down;

    // Latent MXFP4 MoE
    DevMatrix ffn_gate_inp, ffn_latent_down, ffn_latent_up;
    DevMatrix ffn_up_shexp, ffn_down_shexp;
    uint64_t ffn_exp_probs_b = 0, ffn_routed_norm = 0;
    DevMxfp4Exps ffn_up_exps, ffn_down_exps;

    // MTP
    DevMatrix nextn_eh_proj;
    uint64_t nextn_enorm = 0, nextn_hnorm = 0, nextn_shared_head_norm = 0;
  };

  static inline size_t align_up(size_t v, size_t a) noexcept {
    return (v + (a - 1u)) & ~(a - 1u);
  }

  static inline float f16_to_f32_host(uint16_t h) noexcept {
    const uint32_t s = (static_cast<uint32_t>(h) & 0x8000u) << 16u;
    uint32_t e = (h >> 10u) & 0x1fu;
    uint32_t m = h & 0x3ffu;
    uint32_t bits = 0;
    if (e == 0) {
      if (m == 0) bits = s;
      else {
        e = 1;
        while ((m & 0x400u) == 0) { m <<= 1u; e--; }
        m &= 0x3ffu;
        bits = s | ((e + 112u) << 23u) | (m << 13u);
      }
    } else if (e == 31) {
      bits = s | 0x7f800000u | (m << 13u);
    } else {
      bits = s | ((e + 112u) << 23u) | (m << 13u);
    }
    float f = 0.0f;
    std::memcpy(&f, &bits, 4);
    return f;
  }

  static inline float bf16_to_f32_host(uint16_t b) noexcept {
    const uint32_t u = static_cast<uint32_t>(b) << 16u;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
  }

  static inline uint16_t f32_to_bf16_host(float f) noexcept {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    if ((u & 0x7fffffffu) > 0x7f800000u) return static_cast<uint16_t>((u >> 16u) | 0x0040u);
    u += 0x7fffu + ((u >> 16u) & 1u);
    return static_cast<uint16_t>(u >> 16u);
  }

  // Convert any small vector tensor (F32 / BF16 / F16) into host F32 vector.
  static std::vector<float> tensor_to_f32_vec(const GgufTensorView& tv) {
    if (!tv.data) return {};
    size_t n = 1;
    for (uint32_t i = 0; i < tv.n_dims; ++i) n *= static_cast<size_t>(tv.ne[i]);
    std::vector<float> out(n);
    if (tv.format == VellumQuantFormat::F32) {
      std::memcpy(out.data(), tv.data, n * sizeof(float));
    } else if (tv.format == VellumQuantFormat::BF16) {
      const auto* p = reinterpret_cast<const uint16_t*>(tv.data);
      for (size_t i = 0; i < n; ++i) out[i] = bf16_to_f32_host(p[i]);
    } else if (tv.format == VellumQuantFormat::F16) {
      const auto* p = reinterpret_cast<const uint16_t*>(tv.data);
      for (size_t i = 0; i < n; ++i) out[i] = f16_to_f32_host(p[i]);
    } else {
      throw std::runtime_error("Unsupported small-tensor format for F32 conversion");
    }
    return out;
  }

  bool load_from_bundle(HearthGgufBundle bundle, std::string& err) {
    (void)err;
    auto weights = NemoChonkGgufLoader::bind(bundle);
    arch_ = weights.arch;

    n_gdp_layers_ = 0;
    n_dsa_layers_ = 0;
    for (const auto& blk : weights.blocks) {
      if (blk.is_gdp) n_gdp_layers_++;
      else n_dsa_layers_++;
    }

#if defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL
    if (!upload_weights_aql(weights, err)) return false;
    if (!alloc_runtime_state_aql(err)) return false;
#elif defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL
    if (!upload_weights_metal(weights, err)) return false;
    if (!alloc_runtime_state_metal(err)) return false;
#else
    host_bundle_ = std::make_unique<HearthGgufBundle>(std::move(bundle));
    host_weights_ = std::move(weights);
    alloc_runtime_state_host();
#endif
    reset_state();
    model_loaded_ = true;
    return true;
  }

#if defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL
  struct KernelTable {
    const catalyst::AqlKernelInfo* quant_x = nullptr;
    const catalyst::AqlKernelInfo* embed_streams = nullptr;
    const catalyst::AqlKernelInfo* wide_read_rms = nullptr;
    const catalyst::AqlKernelInfo* wide_write = nullptr;
    const catalyst::AqlKernelInfo* wide_write_read_rms = nullptr;
    const catalyst::AqlKernelInfo* rms_norm = nullptr;
    const catalyst::AqlKernelInfo* clamped_relu2 = nullptr;
    const catalyst::AqlKernelInfo* dense_gemv_any = nullptr;
    const catalyst::AqlKernelInfo* gdp_step = nullptr;
    const catalyst::AqlKernelInfo* gdp_prefill_conv = nullptr;
    const catalyst::AqlKernelInfo* gdp_prefill_recur = nullptr;
    const catalyst::AqlKernelInfo* gdp_norm_gate_quant = nullptr;
    const catalyst::AqlKernelInfo* layernorm = nullptr;
    const catalyst::AqlKernelInfo* dsa_scores = nullptr;
    const catalyst::AqlKernelInfo* dsa_scores_tile = nullptr;
    const catalyst::AqlKernelInfo* dsa_scores_slots = nullptr;
    const catalyst::AqlKernelInfo* dsa_topk_clear = nullptr;
    const catalyst::AqlKernelInfo* dsa_topk_hist = nullptr;
    const catalyst::AqlKernelInfo* dsa_topk_pick = nullptr;
    const catalyst::AqlKernelInfo* dsa_topk_emit = nullptr;
    const catalyst::AqlKernelInfo* gdp_step_slots = nullptr;
    const catalyst::AqlKernelInfo* mqa_kv_write = nullptr;
    const catalyst::AqlKernelInfo* mqa_kv_write_slots = nullptr;
    const catalyst::AqlKernelInfo* idx_k_write_slots = nullptr;
    const catalyst::AqlKernelInfo* mqa_attn = nullptr;
    const catalyst::AqlKernelInfo* mqa_prefill_tile4 = nullptr;
    const catalyst::AqlKernelInfo* mqa_wmma = nullptr;
    const catalyst::AqlKernelInfo* mqa_slots_wmma = nullptr;
    const catalyst::AqlKernelInfo* q8_iu8_wmma64 = nullptr;
    const catalyst::AqlKernelInfo* q8_gemv_m4 = nullptr;
    const catalyst::AqlKernelInfo* q8_multi_proj = nullptr;
    const catalyst::AqlKernelInfo* q8_multi_proj_m1 = nullptr;
    const catalyst::AqlKernelInfo* bf16_gemv_m4 = nullptr;
    const catalyst::AqlKernelInfo* router_topk = nullptr;
    const catalyst::AqlKernelInfo* moe_w1 = nullptr;
    const catalyst::AqlKernelInfo* moe_w2 = nullptr;
    const catalyst::AqlKernelInfo* moe_group_sort = nullptr;
    const catalyst::AqlKernelInfo* moe_w1_grouped = nullptr;
    const catalyst::AqlKernelInfo* moe_w2_grouped = nullptr;
    const catalyst::AqlKernelInfo* moe_reduce_topk = nullptr;
    const catalyst::AqlKernelInfo* moe_reduce_rmsnorm = nullptr;
    const catalyst::AqlKernelInfo* mtp_concat_norm = nullptr;
    const catalyst::AqlKernelInfo* add_f32 = nullptr;
    const catalyst::AqlKernelInfo* copy_f32 = nullptr;

    // Reused from hearth_aql_kernels.hpp (define once, compose everywhere!)
    const catalyst::AqlKernelInfo* q8_gemv_m1 = nullptr;
    const catalyst::AqlKernelInfo* q8_gemv_multi = nullptr;
    const catalyst::AqlKernelInfo* q8_wmma64 = nullptr;
    const catalyst::AqlKernelInfo* bf16_gemv_m1 = nullptr;
    const catalyst::AqlKernelInfo* bf16_gemv_multi = nullptr;
    const catalyst::AqlKernelInfo* bf16_wmma64 = nullptr;
    const catalyst::AqlKernelInfo* argmax_f32 = nullptr;
  };

  bool resolve_kernels(std::string& err) {
    auto find_sub = [&](std::string_view needle, const catalyst::AqlKernelInfo*& dst) -> bool {
      for (const auto& ki : hsaco_.parsed.kernels) {
        if (ki.name == needle ||
            (ki.name.size() > needle.size() && ki.name.compare(0, needle.size(), needle) == 0 &&
             ki.name[needle.size()] == '.')) {
          dst = &ki;
          return true;
        }
      }
      for (const auto& ki : hsaco_.parsed.kernels) {
        if (ki.name.find(needle) != std::string::npos) {
          dst = &ki;
          return true;
        }
      }
      err = "HSACO missing NemoChonk kernel matching: " + std::string(needle);
      return false;
    };
    return find_sub("k_nc_quant_x_q8_1_bf16", k_.quant_x) &&
           find_sub("k_nc_embed_init_streams", k_.embed_streams) &&
           find_sub("k_nc_wide_read_rms", k_.wide_read_rms) &&
           find_sub("k_nc_wide_write", k_.wide_write) &&
           find_sub("k_nc_wide_write_read_rms", k_.wide_write_read_rms) &&
           find_sub("k_nc_rms_norm_q8_bf16", k_.rms_norm) &&
           find_sub("k_nc_clamped_relu2_q8_bf16", k_.clamped_relu2) &&
           find_sub("k_nc_dense_gemv_any", k_.dense_gemv_any) &&
           find_sub("k_nc_gdp_conv_delta3_norm_gate", k_.gdp_step) &&
           find_sub("k_nc_gdp_prefill_conv_norm", k_.gdp_prefill_conv) &&
           find_sub("k_nc_gdp_prefill_recur", k_.gdp_prefill_recur) &&
           find_sub("k_nc_gdp_norm_gate_quant", k_.gdp_norm_gate_quant) &&
           find_sub("k_nc_layernorm_f32", k_.layernorm) &&
           find_sub("k_nc_dsa_indexer_scores", k_.dsa_scores) &&
           find_sub("k_nc_dsa_indexer_scores_tile", k_.dsa_scores_tile) &&
           find_sub("k_nc_dsa_indexer_scores_slots", k_.dsa_scores_slots) &&
           find_sub("k_nc_dsa_topk_clear", k_.dsa_topk_clear) &&
           find_sub("k_nc_dsa_topk_hist", k_.dsa_topk_hist) &&
           find_sub("k_nc_dsa_topk_pick", k_.dsa_topk_pick) &&
           find_sub("k_nc_dsa_topk_emit", k_.dsa_topk_emit) &&
           find_sub("k_nc_gdp_step_slots", k_.gdp_step_slots) &&
           find_sub("k_nc_mqa256_kv_write", k_.mqa_kv_write) &&
           find_sub("k_nc_mqa256_kv_write_slots", k_.mqa_kv_write_slots) &&
           find_sub("k_nc_idx_k_write_slots", k_.idx_k_write_slots) &&
           find_sub("k_nc_sparse_mqa256_attn", k_.mqa_attn) &&
           find_sub("k_nc_mqa256_prefill_tile4", k_.mqa_prefill_tile4) &&
           find_sub("k_nc_mqa256_prefill_wmma", k_.mqa_wmma) &&
           find_sub("k_nc_mqa256_slots_wmma", k_.mqa_slots_wmma) &&
           find_sub("k_nc_q8_iu8_wmma64", k_.q8_iu8_wmma64) &&
           find_sub("k_nc_q8_gemv_m4", k_.q8_gemv_m4) &&
           find_sub("k_nc_q8_multi_proj", k_.q8_multi_proj) &&
           find_sub("k_nc_q8_multi_proj_m1", k_.q8_multi_proj_m1) &&
           find_sub("k_nc_bf16_gemv_m4", k_.bf16_gemv_m4) &&
           find_sub("k_nc_router_sigmoid_bias_topk", k_.router_topk) &&
           find_sub("k_nc_mxfp4_moe_w1_crelu2", k_.moe_w1) &&
           find_sub("k_nc_mxfp4_moe_w2_accum", k_.moe_w2) &&
           find_sub("k_nc_moe_group_sort", k_.moe_group_sort) &&
           find_sub("k_nc_mxfp4_moe_w1_grouped", k_.moe_w1_grouped) &&
           find_sub("k_nc_mxfp4_moe_w2_grouped", k_.moe_w2_grouped) &&
           find_sub("k_nc_moe_reduce_topk", k_.moe_reduce_topk) &&
           find_sub("k_nc_moe_reduce_rmsnorm", k_.moe_reduce_rmsnorm) &&
           find_sub("k_nc_mtp_concat_norm", k_.mtp_concat_norm) &&
           find_sub("k_nc_add_f32", k_.add_f32) &&
           find_sub("k_nc_copy_f32", k_.copy_f32) &&
           find_sub("k_hearth_q8_0_gemv_m1", k_.q8_gemv_m1) &&
           find_sub("k_hearth_q8_0_gemv_multi", k_.q8_gemv_multi) &&
           find_sub("k_hearth_q8_0_wmma64", k_.q8_wmma64) &&
           find_sub("k_hearth_bf16_gemv_m1", k_.bf16_gemv_m1) &&
           find_sub("k_hearth_bf16_gemv_multi", k_.bf16_gemv_multi) &&
           find_sub("k_hearth_bf16_wmma64", k_.bf16_wmma64) &&
           find_sub("k_hearth_argmax_f32", k_.argmax_f32);
  }

  bool upload_weights_aql(const NemoChonkModelWeights& w, std::string& err) {
    enum class CopyKind { Raw, VecF32, Q8Soa, Mxfp4Soa, F32ToBf16 };
    struct Item {
      CopyKind kind = CopyKind::Raw;
      const uint8_t* src = nullptr;
      size_t src_bytes = 0;
      std::vector<float> vec_f32;
      size_t bytes = 0;
      uint64_t* dst_va = nullptr;
      uint64_t* dst_sc_va = nullptr;
      size_t sc_off = 0;
      size_t n_rows = 0;
      size_t nblk = 0;
      size_t sc_row_stride = 0;
    };

    std::vector<Item> items;
    items.reserve(2048);

    auto add_raw = [&](const GgufTensorView& tv, uint64_t* dst_va) {
      if (!tv.data) return;
      Item it{};
      it.kind = CopyKind::Raw;
      it.src = tv.data;
      it.src_bytes = tv.n_bytes;
      it.bytes = tv.n_bytes;
      it.dst_va = dst_va;
      items.push_back(std::move(it));
    };

    auto add_f32_vec = [&](const GgufTensorView& tv, uint64_t* dst_va) {
      if (!tv.data) return;
      Item it{};
      it.kind = CopyKind::VecF32;
      it.vec_f32 = tensor_to_f32_vec(tv);
      it.bytes = it.vec_f32.size() * sizeof(float);
      it.dst_va = dst_va;
      items.push_back(std::move(it));
    };

    auto add_matrix = [&](const GgufTensorView& tv, DevMatrix& dm) {
      if (!tv.data) return;
      dm.cols = static_cast<int32_t>(tv.ne[0]);
      dm.rows = static_cast<int32_t>(tv.ne[1]);
      if (tv.format == VellumQuantFormat::Q8_0) {
        dm.kind = MatKind::Q8Soa;
        const size_t nblk = static_cast<size_t>(dm.cols) / 32u;
        const size_t sc_stride = align_up(nblk, 8u);
        dm.sc_stride = static_cast<int32_t>(sc_stride);
        const size_t qs_bytes = static_cast<size_t>(dm.rows) * nblk * 32u;
        const size_t sc_off = align_up(qs_bytes, 256u);
        const size_t sc_bytes = static_cast<size_t>(dm.rows) * sc_stride * sizeof(uint16_t);
        Item it{};
        it.kind = CopyKind::Q8Soa;
        it.src = tv.data;
        it.src_bytes = tv.n_bytes;
        it.bytes = sc_off + sc_bytes;
        it.dst_va = &dm.va;
        it.dst_sc_va = &dm.sc_va;
        it.sc_off = sc_off;
        it.n_rows = static_cast<size_t>(dm.rows);
        it.nblk = nblk;
        it.sc_row_stride = sc_stride;
        items.push_back(std::move(it));
      } else if (tv.format == VellumQuantFormat::BF16) {
        dm.kind = MatKind::BF16;
        add_raw(tv, &dm.va);
      } else if (tv.format == VellumQuantFormat::F16) {
        dm.kind = MatKind::F16;
        add_raw(tv, &dm.va);
      } else if (tv.format == VellumQuantFormat::F32) {
        dm.kind = MatKind::F32;
        add_raw(tv, &dm.va);
        // Also upload a BF16 shadow for M>=16 hardware WMMA64 prefill (keeps exact F32 for decode!).
        if ((dm.cols & 31) == 0 && dm.rows >= 16) {
          Item bf{};
          bf.kind = CopyKind::F32ToBf16;
          bf.src = tv.data;
          bf.src_bytes = tv.n_bytes;
          bf.bytes = static_cast<size_t>(dm.rows) * static_cast<size_t>(dm.cols) * sizeof(uint16_t);
          bf.dst_va = &dm.bf16_va;
          bf.n_rows = static_cast<size_t>(dm.rows) * static_cast<size_t>(dm.cols);
          items.push_back(std::move(bf));
        }
      } else {
        throw std::runtime_error("Unsupported matrix format in NemoChonk GGUF");
      }
    };

    auto add_mxfp4_exps = [&](const GgufTensorView& tv, DevMxfp4Exps& de) {
      if (!tv.data) return;
      de.cols = static_cast<int32_t>(tv.ne[0]);
      de.rows = static_cast<int32_t>(tv.ne[1]);
      const size_t n_exp = static_cast<size_t>(tv.ne[2]);
      const size_t nblk = static_cast<size_t>(de.cols) / 32u;
      const size_t sc_stride = align_up(nblk, 16u);
      de.sc_row_stride = static_cast<int32_t>(sc_stride);
      de.qs_exp_stride = static_cast<size_t>(de.rows) * nblk * 16u;
      de.sc_exp_stride = static_cast<size_t>(de.rows) * sc_stride;
      const size_t total_rows = n_exp * static_cast<size_t>(de.rows);
      const size_t qs_bytes = total_rows * nblk * 16u;
      const size_t sc_off = align_up(qs_bytes, 256u);
      const size_t sc_bytes = total_rows * sc_stride;
      Item it{};
      it.kind = CopyKind::Mxfp4Soa;
      it.src = tv.data;
      it.src_bytes = tv.n_bytes;
      it.bytes = sc_off + sc_bytes;
      it.dst_va = &de.qs_va;
      it.dst_sc_va = &de.sc_va;
      it.sc_off = sc_off;
      it.n_rows = total_rows;
      it.nblk = nblk;
      it.sc_row_stride = sc_stride;
      items.push_back(std::move(it));
    };

    // Embeddings & head
    embed_fmt_ = (w.token_embd.format == VellumQuantFormat::Q8_0) ? 0
               : (w.token_embd.format == VellumQuantFormat::BF16) ? 1
               : (w.token_embd.format == VellumQuantFormat::F16)  ? 2 : 3;
    add_raw(w.token_embd, &dev_token_embd_);
    add_f32_vec(w.hc_head_read, &dev_hc_head_read_);
    add_f32_vec(w.output_norm, &dev_output_norm_);
    add_matrix(w.output_weight, dev_output_w_);

    dev_blocks_.resize(w.blocks.size());
    int32_t gdp_cur = 0, dsa_cur = 0;
    for (size_t i = 0; i < w.blocks.size(); ++i) {
      const auto& sb = w.blocks[i];
      auto& db = dev_blocks_[i];
      db.is_mtp = sb.is_mtp;
      db.is_gdp = sb.is_gdp;
      db.has_dsa_indexer = sb.has_dsa_indexer;
      db.has_dense_ffn = sb.has_dense_ffn;
      db.has_moe = sb.has_moe;
      db.has_wide_residual = sb.has_wide_residual;
      db.has_shortcut_moe = sb.has_shortcut_moe;
      if (sb.is_gdp) db.gdp_idx = gdp_cur++;
      else db.dsa_idx = dsa_cur++;

      add_f32_vec(sb.hc_attn_read, &db.hc_attn_read);
      add_f32_vec(sb.hc_attn_write, &db.hc_attn_write);
      add_f32_vec(sb.hc_attn_mix, &db.hc_attn_mix);
      add_f32_vec(sb.hc_ffn_read, &db.hc_ffn_read);
      add_f32_vec(sb.hc_ffn_write, &db.hc_ffn_write);
      add_f32_vec(sb.hc_ffn_mix, &db.hc_ffn_mix);
      add_f32_vec(sb.hc_moe_read, &db.hc_moe_read);

      add_f32_vec(sb.attn_norm, &db.attn_norm);
      add_f32_vec(sb.ffn_norm, &db.ffn_norm);
      add_f32_vec(sb.ffn_pre_exp_norm, &db.ffn_pre_exp_norm);

      add_matrix(sb.attn_q, db.attn_q);
      add_matrix(sb.attn_k, db.attn_k);
      add_matrix(sb.attn_v, db.attn_v);
      add_matrix(sb.attn_out, db.attn_out);

      if (sb.is_gdp) {
        add_f32_vec(sb.ssm_conv1d, &db.ssm_conv1d);
        add_f32_vec(sb.ssm_a, &db.ssm_a);
        add_f32_vec(sb.ssm_dt_bias, &db.ssm_dt_bias);
        add_f32_vec(sb.ssm_norm, &db.ssm_norm);
        add_matrix(sb.ssm_alpha, db.ssm_alpha);
        add_matrix(sb.ssm_beta, db.ssm_beta);
        add_matrix(sb.attn_gate, db.attn_gate);
      } else if (sb.has_dsa_indexer) {
        add_f32_vec(sb.idx_q_norm_w, &db.idx_q_norm_w);
        add_f32_vec(sb.idx_q_norm_b, &db.idx_q_norm_b);
        add_f32_vec(sb.idx_k_norm_w, &db.idx_k_norm_w);
        add_f32_vec(sb.idx_k_norm_b, &db.idx_k_norm_b);
        add_matrix(sb.idx_q_b, db.idx_q_b);
        add_matrix(sb.idx_k, db.idx_k);
        add_matrix(sb.idx_proj, db.idx_proj);
      }

      if (sb.has_dense_ffn) {
        add_matrix(sb.ffn_up, db.ffn_up);
        add_matrix(sb.ffn_down, db.ffn_down);
      }
      if (sb.has_moe) {
        add_matrix(sb.ffn_gate_inp, db.ffn_gate_inp);
        add_f32_vec(sb.ffn_exp_probs_b, &db.ffn_exp_probs_b);
        add_matrix(sb.ffn_latent_down, db.ffn_latent_down);
        add_f32_vec(sb.ffn_routed_norm, &db.ffn_routed_norm);
        add_matrix(sb.ffn_latent_up, db.ffn_latent_up);
        add_matrix(sb.ffn_up_shexp, db.ffn_up_shexp);
        add_matrix(sb.ffn_down_shexp, db.ffn_down_shexp);
        add_mxfp4_exps(sb.ffn_up_exps, db.ffn_up_exps);
        add_mxfp4_exps(sb.ffn_down_exps, db.ffn_down_exps);
      }
      if (sb.is_mtp) {
        add_matrix(sb.nextn_eh_proj, db.nextn_eh_proj);
        add_f32_vec(sb.nextn_enorm, &db.nextn_enorm);
        add_f32_vec(sb.nextn_hnorm, &db.nextn_hnorm);
        add_f32_vec(sb.nextn_shared_head_norm, &db.nextn_shared_head_norm);
      }
    }

    // Allocate 2 GiB UMA slabs & pack with 8 parallel threads + MADV_DONTNEED!
    constexpr size_t kSlabCap = 2ull << 30;
    constexpr size_t kAlign = 256u;
    size_t idx = 0;
    while (idx < items.size()) {
      size_t slab_sz = 0;
      size_t end = idx;
      while (end < items.size()) {
        const size_t nxt = align_up(slab_sz, kAlign) + items[end].bytes;
        if (end > idx && nxt > kSlabCap) break;
        slab_sz = nxt;
        ++end;
      }
      catalyst::KfdBuffer slab{};
      if (!kfd_->alloc_coherent_uma(std::max<size_t>(4096u, slab_sz), 2ull << 20, slab, err)) {
        return false;
      }
      std::vector<size_t> offs(end - idx);
      size_t off = 0;
      for (size_t i = idx; i < end; ++i) {
        off = align_up(off, kAlign);
        offs[i - idx] = off;
        *items[i].dst_va = slab.va + off;
        if (items[i].dst_sc_va) *items[i].dst_sc_va = slab.va + off + items[i].sc_off;
        off += items[i].bytes;
      }

      auto copy_one = [&](size_t local_i) {
        const auto& it = items[idx + local_i];
        uint8_t* dst = slab.cpu_bytes() + offs[local_i];
        if (it.kind == CopyKind::Raw) {
          std::memcpy(dst, it.src, it.bytes);
        } else if (it.kind == CopyKind::VecF32) {
          std::memcpy(dst, it.vec_f32.data(), it.bytes);
        } else if (it.kind == CopyKind::Q8Soa) {
          uint8_t* dqs = dst;
          uint16_t* dd = reinterpret_cast<uint16_t*>(dst + it.sc_off);
          const uint8_t* s = it.src;
          for (size_t r = 0; r < it.n_rows; ++r) {
            uint8_t* rq = dqs + r * it.nblk * 32u;
            uint16_t* rd = dd + r * it.sc_row_stride;
            for (size_t b = 0; b < it.nblk; ++b) {
              std::memcpy(&rd[b], s, 2u);
              std::memcpy(rq + b * 32u, s + 2u, 32u);
              s += 34u;
            }
            if (it.sc_row_stride > it.nblk) {
              std::memset(rd + it.nblk, 0, (it.sc_row_stride - it.nblk) * sizeof(uint16_t));
            }
          }
        } else if (it.kind == CopyKind::Mxfp4Soa) {
          uint8_t* dqs = dst;
          uint8_t* dsc = dst + it.sc_off;
          const uint8_t* s = it.src;
          for (size_t r = 0; r < it.n_rows; ++r) {
            uint8_t* rq = dqs + r * it.nblk * 16u;
            uint8_t* rs = dsc + r * it.sc_row_stride;
            for (size_t b = 0; b < it.nblk; ++b) {
              rs[b] = s[0];
              std::memcpy(rq + b * 16u, s + 1u, 16u);
              s += 17u;
            }
            if (it.sc_row_stride > it.nblk) {
              std::memset(rs + it.nblk, 0, it.sc_row_stride - it.nblk);
            }
          }
        } else if (it.kind == CopyKind::F32ToBf16) {
          const auto* src_f = reinterpret_cast<const float*>(it.src);
          auto* dst_b = reinterpret_cast<uint16_t*>(dst);
          for (size_t e = 0; e < it.n_rows; ++e) dst_b[e] = f32_to_bf16_host(src_f[e]);
        }
#if defined(__linux__)
        if (it.src && it.src_bytes >= 65536u) {
          const uintptr_t p0 = (reinterpret_cast<uintptr_t>(it.src) + 4095u) & ~uintptr_t(4095u);
          const uintptr_t p1 = (reinterpret_cast<uintptr_t>(it.src) + it.src_bytes) & ~uintptr_t(4095u);
          if (p1 > p0) (void)::madvise(reinterpret_cast<void*>(p0), p1 - p0, MADV_DONTNEED);
        }
#endif
      };

      const size_t n_it = end - idx;
      const size_t n_thr = std::min<size_t>(8u, n_it);
      if (n_thr <= 1u || slab_sz < (16ull << 20)) {
        for (size_t i = 0; i < n_it; ++i) copy_one(i);
      } else {
        std::atomic<size_t> next_i{0};
        std::vector<std::thread> workers;
        workers.reserve(n_thr);
        for (size_t t = 0; t < n_thr; ++t) {
          workers.emplace_back([&]() {
            for (;;) {
              const size_t i = next_i.fetch_add(1u, std::memory_order_relaxed);
              if (i >= n_it) break;
              copy_one(i);
            }
          });
        }
        for (auto& th : workers) th.join();
      }
      weight_slabs_.push_back(std::move(slab));
      idx = end;
    }
    return true;
  }

  static constexpr size_t kMaxIdxScoresBytes = 64ull << 20;  // cap lazy indexer scores at 64 MiB even at 1M ctx
  static constexpr int32_t kMaxTopkTileRows = 128;

  struct BakedTrunkPlan {
    bool valid = false;
    catalyst::KfdBuffer ka_buf{};
    std::vector<catalyst::AqlKernelDispatchPacket> pkts;
    std::vector<size_t> pos0_patch_offs;
  };

  struct SlotState {
    int32_t cur_pos = 0;
    int32_t mtp_pos = 0;
    int32_t mtp_valid_start = 0;
    std::vector<float> trunk_last_h;
    std::vector<float> mtp_last_h;
    catalyst::KfdBuffer gdp_ssm_buf{};
    catalyst::KfdBuffer gdp_conv_buf{};
    catalyst::KfdBuffer dsa_k_buf{};
    catalyst::KfdBuffer dsa_v_buf{};
    catalyst::KfdBuffer dsa_idx_k_buf{};
    catalyst::KvBands dsa_kv_bands{};
    catalyst::KvBands dsa_idx_bands{};
    size_t dsa_backed_pages = 0;
    bool ckpt_valid = false;
    int32_t ckpt_pos = 0;
    std::vector<uint8_t> ckpt_ssm;
    std::vector<uint8_t> ckpt_conv;
    std::vector<float> ckpt_trunk_h;
    BakedTrunkPlan baked_plans[5];
    BakedTrunkPlan baked_mtp_plans[2];
  };

  void invalidate_slot_baked_plans(SlotState& sl, bool free_ka = false) noexcept {
    for (auto& bp : sl.baked_plans) {
      if (free_ka && kfd_) kfd_->free_buffer(bp.ka_buf);
      bp.pkts.clear();
      bp.pos0_patch_offs.clear();
      bp.valid = false;
    }
    for (auto& bp : sl.baked_mtp_plans) {
      if (free_ka && kfd_) kfd_->free_buffer(bp.ka_buf);
      bp.pkts.clear();
      bp.pos0_patch_offs.clear();
      bp.valid = false;
    }
  }

  int32_t active_pos() const noexcept {
    return (!slots_.empty() && active_slot_ >= 0 && static_cast<size_t>(active_slot_) < slots_.size())
               ? slots_[static_cast<size_t>(active_slot_)].cur_pos
               : 0;
  }
  int32_t active_mtp_pos() const noexcept {
    return (!slots_.empty() && active_slot_ >= 0 && static_cast<size_t>(active_slot_) < slots_.size())
               ? slots_[static_cast<size_t>(active_slot_)].mtp_pos
               : 0;
  }
  void set_active_pos(int32_t p) noexcept {
    if (!slots_.empty() && active_slot_ >= 0 && static_cast<size_t>(active_slot_) < slots_.size()) {
      slots_[static_cast<size_t>(active_slot_)].cur_pos = p;
    }
  }
  void set_active_mtp_pos(int32_t p) noexcept {
    if (!slots_.empty() && active_slot_ >= 0 && static_cast<size_t>(active_slot_) < slots_.size()) {
      slots_[static_cast<size_t>(active_slot_)].mtp_pos = p;
    }
  }
  void set_active_mtp_valid_start(int32_t p) noexcept {
    if (!slots_.empty() && active_slot_ >= 0 && static_cast<size_t>(active_slot_) < slots_.size()) {
      slots_[static_cast<size_t>(active_slot_)].mtp_valid_start = p;
    }
  }

  bool ensure_slot_gdp_backed(SlotState& sl, std::string& err) {
    if (n_gdp_layers_ <= 0) return true;
    if (sl.gdp_ssm_buf.size > 0 && sl.gdp_conv_buf.size > 0) return true;
    const size_t ssm_total = static_cast<size_t>(n_gdp_layers_) * gdp_ssm_layer_bytes_;
    const size_t conv_total = static_cast<size_t>(n_gdp_layers_) * gdp_conv_layer_bytes_;
    if (sl.gdp_ssm_buf.size == 0) {
      if (!kfd_->alloc_coherent_uma(ssm_total, 2ull << 20, sl.gdp_ssm_buf, err)) return false;
      std::memset(sl.gdp_ssm_buf.cpu_ptr, 0, sl.gdp_ssm_buf.size);
    }
    if (sl.gdp_conv_buf.size == 0) {
      if (!kfd_->alloc_coherent_uma(conv_total, 2ull << 20, sl.gdp_conv_buf, err)) {
        kfd_->free_buffer(sl.gdp_ssm_buf);
        return false;
      }
      std::memset(sl.gdp_conv_buf.cpu_ptr, 0, sl.gdp_conv_buf.size);
    }
    return true;
  }

  bool alloc_runtime_state_aql(std::string& err) {
    const size_t gdp_ssm_layer = static_cast<size_t>(arch_.gdp_n_v_heads) *
                                 arch_.gdp_v_head_dim * arch_.gdp_qk_head_dim * sizeof(float);
    const size_t conv_dim = static_cast<size_t>(arch_.gdp_n_qk_heads) * arch_.gdp_qk_head_dim *
                                (1u + static_cast<size_t>(arch_.gdp_num_householder)) +
                            static_cast<size_t>(arch_.gdp_n_v_heads) * arch_.gdp_v_head_dim *
                                static_cast<size_t>(arch_.gdp_num_householder);
    const size_t gdp_conv_layer = static_cast<size_t>(arch_.gdp_conv_k - 1) * conv_dim * sizeof(float);
    gdp_ssm_layer_bytes_ = gdp_ssm_layer;
    gdp_conv_layer_bytes_ = gdp_conv_layer;

    if (n_gdp_layers_ > 0 && has_mtp()) {
      const size_t ssm_total = static_cast<size_t>(n_gdp_layers_) * gdp_ssm_layer;
      const size_t conv_total = static_cast<size_t>(n_gdp_layers_) * gdp_conv_layer;
      if (!kfd_->alloc_coherent_uma(ssm_total * 4u, 2ull << 20, gdp_ssm_trace_buf_, err)) return false;
      if (!kfd_->alloc_coherent_uma(conv_total * 4u, 2ull << 20, gdp_conv_trace_buf_, err)) return false;
    }

    const int32_t n_slots = std::max<int32_t>(1, opts_.max_slots);
    slots_.clear();
    for (int32_t si = 0; si < n_slots; ++si) slots_.emplace_back();
    elastic_kv_active_ = (n_dsa_layers_ > 0 && opts_.elastic_kv);
    if (n_dsa_layers_ > 0) {
      const size_t kv_row_bytes = static_cast<size_t>(arch_.head_dim) * sizeof(uint16_t);
      const size_t idx_row_bytes = static_cast<size_t>(arch_.dsa_head_dim) * sizeof(uint16_t);
      if (opts_.elastic_kv) {
        size_t page_toks = 1;
        while ((page_toks * kv_row_bytes) % 4096u != 0u ||
               (page_toks * idx_row_bytes) % 4096u != 0u) {
          ++page_toks;
        }
        kv_page_tokens_ = page_toks;
        const size_t kv_page_bytes = kv_page_tokens_ * kv_row_bytes;
        const size_t idx_page_bytes = kv_page_tokens_ * idx_row_bytes;
        dsa_kv_pages_ = (static_cast<size_t>(opts_.max_ctx) + kv_page_tokens_ - 1u) / kv_page_tokens_;
        dsa_kv_layer_bytes_ = dsa_kv_pages_ * kv_page_bytes;
        dsa_idx_layer_bytes_ = dsa_kv_pages_ * idx_page_bytes;
        const size_t band_pages = std::max<size_t>(1u, 4096u / kv_page_tokens_);
        for (int32_t si = 0; si < n_slots; ++si) {
          auto& sl = slots_[static_cast<size_t>(si)];
          if (!sl.dsa_kv_bands.init(*kfd_, sl.dsa_k_buf, sl.dsa_v_buf, static_cast<size_t>(n_dsa_layers_),
                                    dsa_kv_pages_, kv_page_bytes, err, band_pages)) {
            return false;
          }
          if (!sl.dsa_idx_bands.init(*kfd_, sl.dsa_idx_k_buf, static_cast<size_t>(n_dsa_layers_),
                                     dsa_kv_pages_, idx_page_bytes, err, band_pages)) {
            sl.dsa_kv_bands.shutdown();
            kfd_->free_buffer(sl.dsa_k_buf);
            kfd_->free_buffer(sl.dsa_v_buf);
            return false;
          }
          sl.dsa_backed_pages = 0;
        }
      } else {
        dsa_kv_layer_bytes_ = static_cast<size_t>(opts_.max_ctx) * kv_row_bytes;
        dsa_idx_layer_bytes_ = static_cast<size_t>(opts_.max_ctx) * idx_row_bytes;
        const size_t kv_total = static_cast<size_t>(n_dsa_layers_) * dsa_kv_layer_bytes_;
        const size_t idx_total = static_cast<size_t>(n_dsa_layers_) * dsa_idx_layer_bytes_;
        for (int32_t si = 0; si < n_slots; ++si) {
          auto& sl = slots_[static_cast<size_t>(si)];
          if (!kfd_->alloc_coherent_uma(kv_total, 2ull << 20, sl.dsa_k_buf, err)) return false;
          if (!kfd_->alloc_coherent_uma(kv_total, 2ull << 20, sl.dsa_v_buf, err)) return false;
          if (!kfd_->alloc_coherent_uma(idx_total, 2ull << 20, sl.dsa_idx_k_buf, err)) return false;
        }
      }
    }
    for (auto& sl : slots_) {
      sl.trunk_last_h.assign(static_cast<size_t>(arch_.dim), 0.0f);
      sl.mtp_last_h.assign(static_cast<size_t>(arch_.dim), 0.0f);
    }

    // Scratch buffers sized for max(max_batch, max_slots)
    const size_t M = static_cast<size_t>(std::max(opts_.max_batch, n_slots));
    const size_t D = static_cast<size_t>(arch_.dim);
    const size_t max_k = static_cast<size_t>(std::max({arch_.dense_ffn_dim, arch_.expert_hidden_dim, 2 * arch_.dim, 9216}));
    size_t off = 0;
    auto carve = [&](size_t bytes, size_t& out_off) {
      off = align_up(off, 256u);
      out_off = off;
      off += bytes;
    };
    carve(M * sizeof(int32_t), sc_.tok_off);
    carve(M * static_cast<size_t>(arch_.num_residuals) * D * sizeof(float), sc_.streams_off);
    carve(M * D * sizeof(float), sc_.norm1_f32_off);
    carve(M * max_k * sizeof(int8_t), sc_.x_qs_off);
    carve(M * (max_k / 32u) * sizeof(float), sc_.x_qd_off);
    carve(M * max_k * sizeof(uint16_t), sc_.x_bf16_off);
    carve(M * D * sizeof(float), sc_.norm2_f32_off);
    carve(M * D * sizeof(int8_t), sc_.x2_qs_off);
    carve(M * (D / 32u) * sizeof(float), sc_.x2_qd_off);
    carve(M * D * sizeof(uint16_t), sc_.x2_bf16_off);

    carve(M * 4096u * sizeof(float), sc_.q_off);
    carve(M * 9216u * sizeof(float), sc_.k_off);
    carve(M * 4608u * sizeof(float), sc_.v_off);
    carve(M * 256u * sizeof(float), sc_.decay_off);
    carve(M * 256u * sizeof(float), sc_.beta_off);
    carve(M * 1536u * sizeof(float), sc_.gate_off);
    carve(M * 4096u * sizeof(float), sc_.attn_out_off);
    carve(M * D * sizeof(float), sc_.upd1_off);
    carve(M * D * sizeof(float), sc_.upd2_off);

    // Dense FFN / Shared / Latent MoE scratch
    carve(M * static_cast<size_t>(arch_.dense_ffn_dim) * sizeof(float), sc_.ffn_h_off);
    carve(M * static_cast<size_t>(arch_.n_experts) * sizeof(float), sc_.router_logits_off);
    carve(M * static_cast<size_t>(arch_.top_k) * sizeof(int32_t), sc_.topk_ids_off);
    carve(M * static_cast<size_t>(arch_.top_k) * sizeof(float), sc_.topk_w_off);
    carve(M * static_cast<size_t>(arch_.moe_latent_dim) * sizeof(float), sc_.lat_in_off);
    moe_act_bytes_ = M * static_cast<size_t>(arch_.top_k) * static_cast<size_t>(arch_.expert_hidden_dim) * sizeof(float);
    carve(moe_act_bytes_, sc_.moe_act_off);
    carve(M * static_cast<size_t>(arch_.top_k) * static_cast<size_t>(arch_.moe_latent_dim) * sizeof(float), sc_.moe_lat_part_off);
    carve(M * static_cast<size_t>(arch_.moe_latent_dim) * sizeof(float), sc_.lat_out_off);
    carve((static_cast<size_t>(arch_.n_experts) + 1u) * sizeof(int32_t), sc_.moe_goff_off);
    carve(M * static_cast<size_t>(arch_.top_k) * sizeof(int32_t), sc_.moe_gm_off);
    carve(M * static_cast<size_t>(arch_.top_k) * sizeof(int32_t), sc_.moe_gslot_off);
    carve(M * static_cast<size_t>(arch_.top_k) * sizeof(float), sc_.moe_gw_off);

    // DSA indexer & GPU radix top-K scratch (idx_scores_buf_ is lazy and capped at 64 MiB!)
    carve(M * D * sizeof(float), sc_.idx_qnorm_off);
    carve(M * static_cast<size_t>(arch_.dsa_n_heads * arch_.dsa_head_dim) * sizeof(float), sc_.idx_q_off);
    carve(M * static_cast<size_t>(arch_.dsa_head_dim) * sizeof(float), sc_.idx_k_off);
    carve(M * static_cast<size_t>(arch_.dsa_n_heads) * sizeof(float), sc_.idx_w_off);
    carve(M * static_cast<size_t>(arch_.dsa_topk) * sizeof(int32_t), sc_.idx_topk_off);
    const size_t tk_rows = static_cast<size_t>(std::max<int32_t>(kMaxTopkTileRows, n_slots));
    carve(M * sizeof(int32_t), sc_.dsa_topk_seq_lens_off);
    carve(tk_rows * 8u * sizeof(uint32_t), sc_.dsa_topk_state_off);
    carve(tk_rows * 2048u * sizeof(uint32_t), sc_.dsa_topk_hist_off);

    // Per-slot device pointer tables for batched multi-slot decode (tiny: <12 KiB total!)
    const size_t ns = static_cast<size_t>(n_slots);
    const size_t ng = static_cast<size_t>(std::max(1, n_gdp_layers_));
    const size_t nd = static_cast<size_t>(std::max(1, n_dsa_layers_));
    carve(ng * ns * sizeof(uint64_t), sc_.slot_conv_ptrs_off);
    carve(ng * ns * sizeof(uint64_t), sc_.slot_ssm_ptrs_off);
    carve(nd * ns * sizeof(uint64_t), sc_.slot_k_ptrs_off);
    carve(nd * ns * sizeof(uint64_t), sc_.slot_v_ptrs_off);
    carve(nd * ns * sizeof(uint64_t), sc_.slot_idx_k_ptrs_off);
    carve(ns * sizeof(int32_t), sc_.slot_pos_arr_off);
    carve(ns * sizeof(int32_t), sc_.slot_topk_row_arr_off);
    carve(ns * sizeof(int32_t), sc_.slot_sparse_ids_off);
    carve(ns * sizeof(int32_t), sc_.slot_sparse_seq_lens_off);

    // Last hidden state (for MTP) + MTP scratch + argmax IDs
    carve(D * sizeof(float), sc_.trunk_last_h_off);
    carve(D * sizeof(float), sc_.mtp_last_h_off);
    carve(2u * D * sizeof(float), sc_.mtp_cat_off);
    carve(D * sizeof(float), sc_.mtp_res_off);
    carve(M * sizeof(int32_t), sc_.argmax_off);

    if (!kfd_->alloc_coherent_uma(align_up(off, 4096u), 2ull << 20, scratch_buf_, err)) return false;
    // Logits buffer for max(8, max_slots) rows (verify M<=4, or batched multi-slot sampling!)
    const size_t logit_rows_cap = std::max<size_t>(8u, ns);
    if (!kfd_->alloc_coherent_uma(logit_rows_cap * static_cast<size_t>(arch_.vocab_size) * sizeof(float),
                                  2ull << 20, logits_buf_, err)) {
      return false;
    }
    if (!kfd_->alloc_coherent_uma(4ull << 20, 2ull << 20, kernarg_buf_, err)) return false;
    return true;
  }

  bool restore_gdp_from_trace(SlotState& sl, int32_t keep_idx, std::string& err) {
    if (n_gdp_layers_ <= 0 || !gdp_ssm_trace_buf_.cpu_ptr || !sl.gdp_ssm_buf.va ||
        keep_idx < 0 || keep_idx >= 4) {
      return true;
    }
    uint8_t* ka_host = kernarg_buf_.cpu_bytes();
    const uint64_t ka_va = kernarg_buf_.va;
    size_t ka_off = 0;
    const auto hctx = kfd_->hidden_kernarg_context();
    std::vector<catalyst::AqlKernelDispatchPacket> pkts;
    pkts.reserve(static_cast<size_t>(n_gdp_layers_) * 2u);

    auto push_copy = [&](uint64_t src_va, uint64_t dst_va, size_t n_bytes) -> bool {
      const int32_t n_f32 = static_cast<int32_t>(n_bytes / sizeof(float));
      const uint32_t gx = static_cast<uint32_t>(((n_f32 + 3) / 4 + 255) / 256);
      const size_t align = std::max<size_t>(16u, k_.copy_f32->kernarg_segment_align);
      ka_off = align_up(ka_off, align);
      catalyst::KernargPacker kp(*k_.copy_f32, std::span<uint8_t>(ka_host + ka_off, k_.copy_f32->kernarg_segment_size));
      if (!kp.push_ptr(src_va, err) || !kp.push_ptr(dst_va, err) || !kp.push<int32_t>(n_f32, err) ||
          !kp.finalize(gx, 1, 1, 256, 1, 1, err, hctx)) {
        return false;
      }
      catalyst::AqlKernelDispatchPacket pkt{};
      if (!kfd_->make_dispatch_packet(hsaco_, *k_.copy_f32, ka_va + ka_off, gx, 1, 1, 256, 1, 1, pkt, err)) {
        return false;
      }
      pkts.push_back(pkt);
      ka_off += k_.copy_f32->kernarg_segment_size;
      return true;
    };

    for (int32_t g = 0; g < n_gdp_layers_; ++g) {
      const size_t ssm_slot = (static_cast<size_t>(g) * 4u + static_cast<size_t>(keep_idx)) * gdp_ssm_layer_bytes_;
      const size_t ssm_dst = static_cast<size_t>(g) * gdp_ssm_layer_bytes_;
      const size_t conv_slot = (static_cast<size_t>(g) * 4u + static_cast<size_t>(keep_idx)) * gdp_conv_layer_bytes_;
      const size_t conv_dst = static_cast<size_t>(g) * gdp_conv_layer_bytes_;
      if (!push_copy(gdp_ssm_trace_buf_.va + ssm_slot, sl.gdp_ssm_buf.va + ssm_dst, gdp_ssm_layer_bytes_) ||
          !push_copy(gdp_conv_trace_buf_.va + conv_slot, sl.gdp_conv_buf.va + conv_dst, gdp_conv_layer_bytes_)) {
        return false;
      }
    }
    return kfd_->submit_raw_burst(pkts, /*wait_completion=*/true, err);
  }

  bool ensure_dsa_kv_backed(SlotState& sl, int32_t needed_tokens, std::string& err) {
    if (!elastic_kv_active_ || n_dsa_layers_ <= 0 || needed_tokens <= 0) return true;
    const size_t need_pages =
        (static_cast<size_t>(needed_tokens) + kv_page_tokens_ - 1u) / kv_page_tokens_;
    if (need_pages > dsa_kv_pages_) {
      err = "NemoChonk elastic KV page outside reservation";
      return false;
    }
    while (sl.dsa_backed_pages < need_pages) {
      const size_t p = sl.dsa_backed_pages;
      if (!sl.dsa_kv_bands.acquire(p, err)) return false;
      if (!sl.dsa_idx_bands.acquire(p, err)) {
        sl.dsa_kv_bands.release(p);
        return false;
      }
      ++sl.dsa_backed_pages;
    }
    return true;
  }

  bool ensure_idx_scores_backed(size_t need_bytes, std::string& err) {
    if (need_bytes <= idx_scores_buf_.size && idx_scores_buf_.cpu_ptr) return true;
    kfd_->free_buffer(idx_scores_buf_);
    const size_t alloc_bytes = align_up(std::max<size_t>(4096u, need_bytes), 4096u);
    return kfd_->alloc_coherent_uma(alloc_bytes, 2ull << 20, idx_scores_buf_, err);
  }

  bool forward_trunk_chunk(
      std::span<const int32_t> tokens,
      int32_t n_logit_rows,
      std::vector<int32_t>& out_argmax,
      std::vector<float>* out_last_logits,
      std::vector<float>* out_all_h,
      std::string& err) {
    return forward_trunk_chunk_impl(tokens, n_logit_rows, out_argmax, out_last_logits, out_all_h,
                                    std::span<const int32_t>{}, nullptr, err);
  }

  bool forward_slots_aql(
      std::span<const int32_t> slot_ids,
      std::span<const int32_t> tokens,
      std::vector<int32_t>& out_argmax,
      std::vector<std::vector<float>>* out_logits,
      std::string& err) {
    return forward_trunk_chunk_impl(tokens, static_cast<int32_t>(tokens.size()), out_argmax,
                                    nullptr, nullptr, slot_ids, out_logits, err);
  }

  bool forward_trunk_chunk_impl(
      std::span<const int32_t> tokens,
      int32_t n_logit_rows,
      std::vector<int32_t>& out_argmax,
      std::vector<float>* out_last_logits,
      std::vector<float>* out_all_h,
      std::span<const int32_t> multi_slots,
      std::vector<std::vector<float>>* out_all_logits,
      std::string& err) {
    const bool is_multi = !multi_slots.empty();
    const int32_t M = static_cast<int32_t>(tokens.size());
    const int32_t D = arch_.dim;
    const int32_t S = arch_.num_residuals;
    auto& sl = slots_[static_cast<size_t>(active_slot_)];
    const int32_t pos0 = is_multi ? 0 : sl.cur_pos;
    int32_t n_sparse_slots = 0;
    int32_t max_sparse_seq = 0;

    if (is_multi) {
      const size_t ns = static_cast<size_t>(max_slots());
      auto* conv_ptrs = reinterpret_cast<uint64_t*>(scratch_buf_.cpu_bytes() + sc_.slot_conv_ptrs_off);
      auto* ssm_ptrs = reinterpret_cast<uint64_t*>(scratch_buf_.cpu_bytes() + sc_.slot_ssm_ptrs_off);
      auto* k_ptrs = reinterpret_cast<uint64_t*>(scratch_buf_.cpu_bytes() + sc_.slot_k_ptrs_off);
      auto* v_ptrs = reinterpret_cast<uint64_t*>(scratch_buf_.cpu_bytes() + sc_.slot_v_ptrs_off);
      auto* ik_ptrs = reinterpret_cast<uint64_t*>(scratch_buf_.cpu_bytes() + sc_.slot_idx_k_ptrs_off);
      auto* pos_arr = reinterpret_cast<int32_t*>(scratch_buf_.cpu_bytes() + sc_.slot_pos_arr_off);
      auto* tk_row = reinterpret_cast<int32_t*>(scratch_buf_.cpu_bytes() + sc_.slot_topk_row_arr_off);
      auto* sp_ids = reinterpret_cast<int32_t*>(scratch_buf_.cpu_bytes() + sc_.slot_sparse_ids_off);
      auto* sp_lens = reinterpret_cast<int32_t*>(scratch_buf_.cpu_bytes() + sc_.slot_sparse_seq_lens_off);
      for (int32_t i = 0; i < M; ++i) {
        auto& ms = slots_[static_cast<size_t>(multi_slots[static_cast<size_t>(i)])];
        if (!ensure_slot_gdp_backed(ms, err)) return false;
        if (!ensure_dsa_kv_backed(ms, ms.cur_pos + 1, err)) return false;
        pos_arr[i] = ms.cur_pos;
        const int32_t slen = ms.cur_pos + 1;
        if (slen > arch_.dsa_topk) {
          tk_row[i] = n_sparse_slots;
          sp_ids[n_sparse_slots] = i;
          sp_lens[n_sparse_slots] = slen;
          max_sparse_seq = std::max(max_sparse_seq, slen);
          ++n_sparse_slots;
        } else {
          tk_row[i] = -1;
        }
        for (int32_t g = 0; g < n_gdp_layers_; ++g) {
          conv_ptrs[static_cast<size_t>(g) * ns + i] =
              ms.gdp_conv_buf.va + static_cast<size_t>(g) * gdp_conv_layer_bytes_;
          ssm_ptrs[static_cast<size_t>(g) * ns + i] =
              ms.gdp_ssm_buf.va + static_cast<size_t>(g) * gdp_ssm_layer_bytes_;
        }
        for (int32_t d = 0; d < n_dsa_layers_; ++d) {
          k_ptrs[static_cast<size_t>(d) * ns + i] =
              ms.dsa_k_buf.va + static_cast<size_t>(d) * dsa_kv_layer_bytes_;
          v_ptrs[static_cast<size_t>(d) * ns + i] =
              ms.dsa_v_buf.va + static_cast<size_t>(d) * dsa_kv_layer_bytes_;
          ik_ptrs[static_cast<size_t>(d) * ns + i] =
              ms.dsa_idx_k_buf.va + static_cast<size_t>(d) * dsa_idx_layer_bytes_;
        }
      }
      if (n_sparse_slots > 0) {
        const size_t need_scores =
            static_cast<size_t>(n_sparse_slots) * static_cast<size_t>(max_sparse_seq) * sizeof(float);
        if (!ensure_idx_scores_backed(need_scores, err)) return false;
      }
    } else {
      if (!ensure_slot_gdp_backed(sl, err)) return false;
      if (!ensure_dsa_kv_backed(sl, pos0 + M, err)) return false;
      if (pos0 + M > arch_.dsa_topk) {
        const int32_t kv_stride = pos0 + M;
        const size_t row_bytes = static_cast<size_t>(kv_stride) * sizeof(float);
        const int32_t tile_rows = std::max<int32_t>(
            1, std::min<int32_t>(M, std::min<int32_t>(kMaxTopkTileRows,
                                                      static_cast<int32_t>(kMaxIdxScoresBytes / row_bytes))));
        if (!ensure_idx_scores_backed(static_cast<size_t>(tile_rows) * row_bytes, err)) return false;
        auto* seq_lens = reinterpret_cast<int32_t*>(scratch_buf_.cpu_bytes() + sc_.dsa_topk_seq_lens_off);
        for (int32_t m = 0; m < M; ++m) seq_lens[m] = pos0 + m + 1;
      }
    }

    std::memcpy(scratch_buf_.cpu_bytes() + sc_.tok_off, tokens.data(),
                static_cast<size_t>(M) * sizeof(int32_t));
    std::atomic_thread_fence(std::memory_order_release);

    // Fast-path Pre-Baked AQL Ring for single-slot M=1..4 decode / MTP verify (pos0 + M <= dsa_topk):
    const bool can_use_baked =
        (!is_multi && M >= 1 && M <= 4 && n_logit_rows == M && out_all_h == nullptr &&
         (pos0 + M) <= arch_.dsa_topk);
    if (can_use_baked && sl.baked_plans[M].valid) {
      auto& bp = sl.baked_plans[M];
      uint8_t* bk = bp.ka_buf.cpu_bytes();
      for (size_t off : bp.pos0_patch_offs) {
        std::memcpy(bk + off, &pos0, sizeof(int32_t));
      }
      std::atomic_thread_fence(std::memory_order_release);
      if (!kfd_->submit_raw_burst(bp.pkts, /*wait_completion=*/true, err)) return false;
      std::atomic_thread_fence(std::memory_order_acquire);

      const float* final_h_ptr = reinterpret_cast<const float*>(scratch_buf_.cpu_bytes() + sc_.norm1_f32_off);
      std::memcpy(sl.trunk_last_h.data(),
                  final_h_ptr + static_cast<size_t>(M - 1) * D,
                  static_cast<size_t>(D) * sizeof(float));
      out_argmax.resize(static_cast<size_t>(M));
      std::memcpy(out_argmax.data(), scratch_buf_.cpu_bytes() + sc_.argmax_off,
                  static_cast<size_t>(M) * sizeof(int32_t));
      if (out_last_logits) {
        out_last_logits->resize(static_cast<size_t>(arch_.vocab_size));
        const float* last_row = static_cast<const float*>(logits_buf_.cpu_ptr) +
                                static_cast<size_t>(M - 1) * arch_.vocab_size;
        std::memcpy(out_last_logits->data(), last_row,
                    static_cast<size_t>(arch_.vocab_size) * sizeof(float));
      }
      sl.cur_pos += M;
      return true;
    }

    const bool recording_baked = can_use_baked && !sl.baked_plans[M].valid;
    if (recording_baked) {
      if (!sl.baked_plans[M].ka_buf.cpu_ptr) {
        if (!kfd_->alloc_coherent_uma(1ull << 20, 2ull << 20, sl.baked_plans[M].ka_buf, err)) {
          return false;
        }
      }
      sl.baked_plans[M].pkts.clear();
      sl.baked_plans[M].pos0_patch_offs.clear();
    }

    uint8_t* ka_host = recording_baked ? sl.baked_plans[M].ka_buf.cpu_bytes() : kernarg_buf_.cpu_bytes();
    const uint64_t ka_va = recording_baked ? sl.baked_plans[M].ka_buf.va : kernarg_buf_.va;
    const size_t ka_cap = recording_baked ? sl.baked_plans[M].ka_buf.size : kernarg_buf_.size;
    size_t ka_off = 0;
    const auto hctx = kfd_->hidden_kernarg_context();
    auto sc_va = [&](size_t off) -> uint64_t { return scratch_buf_.va + off; };

    std::vector<catalyst::AqlKernelDispatchPacket> pkts;
    pkts.reserve(2048);

    auto flush_burst = [&]() -> bool {
      if (pkts.empty()) return true;
      if (recording_baked) {
        sl.baked_plans[M].pkts = pkts;
        sl.baked_plans[M].valid = true;
      }
      if (!kfd_->submit_raw_burst(pkts, /*wait_completion=*/true, err)) return false;
      pkts.clear();
      ka_off = 0;
      return true;
    };

    size_t last_emit_ka_off = 0;
    auto emit_impl = [&](const catalyst::AqlKernelInfo* ki,
                         uint32_t gx, uint32_t gy, uint32_t gz,
                         uint16_t bx, uint16_t by, uint16_t bz,
                         bool barrier,
                         auto&& pack_fn) -> bool {
      const size_t align = std::max<size_t>(16u, ki->kernarg_segment_align);
      ka_off = align_up(ka_off, align);
      if (ka_off + ki->kernarg_segment_size > ka_cap) {
        if (recording_baked) {
          err = "Pre-baked AQL kernarg slab overflow";
          return false;
        }
        if (!flush_burst()) return false;
        ka_off = align_up(ka_off, align);
      }
      last_emit_ka_off = ka_off;
      catalyst::KernargPacker kp(*ki, std::span<uint8_t>(ka_host + ka_off, ki->kernarg_segment_size));
      if (!pack_fn(kp)) return false;
      if (!kp.finalize(gx, gy, gz, bx, by, bz, err, hctx)) return false;
      catalyst::AqlKernelDispatchPacket pkt{};
      if (!kfd_->make_dispatch_packet(hsaco_, *ki, ka_va + ka_off, gx, gy, gz, bx, by, bz, pkt, err)) {
        return false;
      }
      if (!barrier) {
        pkt.header = catalyst::make_aql_header(
            catalyst::kAqlPacketTypeKernelDispatch, false,
            catalyst::kAqlFenceScopeAgent, catalyst::kAqlFenceScopeAgent);
      }
      pkts.push_back(pkt);
      ka_off += ki->kernarg_segment_size;
      return true;
    };
    auto emit = [&](const catalyst::AqlKernelInfo* ki,
                    uint32_t gx, uint32_t gy, uint32_t gz,
                    uint16_t bx, uint16_t by, uint16_t bz,
                    auto&& pack_fn) -> bool {
      return emit_impl(ki, gx, gy, gz, bx, by, bz, true, pack_fn);
    };
    auto emit_nb = [&](const catalyst::AqlKernelInfo* ki,
                       uint32_t gx, uint32_t gy, uint32_t gz,
                       uint16_t bx, uint16_t by, uint16_t bz,
                       auto&& pack_fn) -> bool {
      return emit_impl(ki, gx, gy, gz, bx, by, bz, false, pack_fn);
    };
    auto record_pos0_patch = [&](const catalyst::AqlKernelInfo* ki, size_t arg_idx) {
      if (recording_baked) {
        sl.baked_plans[M].pos0_patch_offs.push_back(
            last_emit_ka_off + static_cast<size_t>(ki->explicit_args[arg_idx].offset));
      }
    };

    auto emit_gpu_topk = [&](uint64_t seq_lens_va, int32_t n_rows, int32_t kv_stride) -> bool {
      const uint32_t n_splits = std::clamp<uint32_t>(
          static_cast<uint32_t>((kv_stride + 4095) / 4096), 1u, 64u);
      const uint64_t hist_va = sc_va(sc_.dsa_topk_hist_off);
      const uint64_t state_va = sc_va(sc_.dsa_topk_state_off);
      if (!emit(k_.dsa_topk_clear, static_cast<uint32_t>(n_rows), 1, 1, 256, 1, 1,
                [&](catalyst::KernargPacker& kp) {
                  return kp.push_ptr(hist_va, err) && kp.push_ptr(state_va, err) &&
                         kp.push<int32_t>(n_rows, err) && kp.push<int32_t>(arch_.dsa_topk, err);
                })) {
        return false;
      }
      for (int32_t pass = 0; pass < 3; ++pass) {
        if (!emit(k_.dsa_topk_hist, n_splits, static_cast<uint32_t>(n_rows), 1, 256, 1, 1,
                  [&](catalyst::KernargPacker& kp) {
                    return kp.push_ptr(idx_scores_buf_.va, err) && kp.push_ptr(seq_lens_va, err) &&
                           kp.push_ptr(hist_va, err) && kp.push_ptr(state_va, err) &&
                           kp.push<int32_t>(kv_stride, err) && kp.push<int32_t>(arch_.dsa_topk, err) &&
                           kp.push<int32_t>(pass, err);
                  }) ||
            !emit(k_.dsa_topk_pick, static_cast<uint32_t>(n_rows), 1, 1, 256, 1, 1,
                  [&](catalyst::KernargPacker& kp) {
                    return kp.push_ptr(hist_va, err) && kp.push_ptr(seq_lens_va, err) &&
                           kp.push_ptr(state_va, err) && kp.push<int32_t>(arch_.dsa_topk, err) &&
                           kp.push<int32_t>(pass, err);
                  })) {
          return false;
        }
      }
      return true;
    };

    auto emit_quant = [&](uint64_t x_va, uint64_t qs_va, uint64_t qd_va, uint64_t bf_va,
                          int32_t m_rows, int32_t K) -> bool {
      return emit(k_.quant_x, static_cast<uint32_t>(m_rows), 1, 1, 256, 1, 1,
                  [&](catalyst::KernargPacker& kp) {
                    return kp.push_ptr(x_va, err) && kp.push_ptr(qs_va, err) &&
                           kp.push_ptr(qd_va, err) && kp.push_ptr(bf_va, err) &&
                           kp.push<int32_t>(m_rows, err) && kp.push<int32_t>(K, err);
                  });
    };

    auto emit_linear = [&](const DevMatrix& mat,
                           uint64_t x_f32_va, uint64_t x_qs_va, uint64_t x_qd_va, uint64_t x_bf16_va,
                           uint64_t y_va, int32_t m_rows, int32_t add_res,
                           bool barrier = true) -> bool {
      const int32_t N = mat.rows;
      const int32_t K = mat.cols;
      if (mat.kind == MatKind::Q8Soa) {
        if (m_rows == 1) {
          return emit_impl(k_.q8_gemv_m1, static_cast<uint32_t>((N + 7) / 8), 1, 1, 128, 1, 1, barrier,
                           [&](catalyst::KernargPacker& kp) {
                             return kp.push_ptr(mat.va, err) && kp.push_ptr(mat.sc_va, err) &&
                                    kp.push<int32_t>(mat.sc_stride, err) && kp.push_ptr(0ull, err) &&
                                    kp.push_ptr(x_qs_va, err) && kp.push_ptr(x_qd_va, err) &&
                                    kp.push_ptr(y_va, err) && kp.push<int32_t>(N, err) &&
                                    kp.push<int32_t>(K, err) && kp.push<int32_t>(add_res, err);
                           });
        }
        if (m_rows <= 4) {
          return emit_impl(k_.q8_gemv_m4, static_cast<uint32_t>((N + 7) / 8), 1, 1, 128, 1, 1, barrier,
                           [&](catalyst::KernargPacker& kp) {
                             return kp.push_ptr(mat.va, err) && kp.push_ptr(mat.sc_va, err) &&
                                    kp.push<int32_t>(mat.sc_stride, err) &&
                                    kp.push_ptr(x_qs_va, err) && kp.push_ptr(x_qd_va, err) &&
                                    kp.push_ptr(y_va, err) && kp.push<int32_t>(m_rows, err) &&
                                    kp.push<int32_t>(N, err) && kp.push<int32_t>(K, err) &&
                                    kp.push<int32_t>(add_res, err);
                           });
        }
        if (m_rows <= 16) {
          return emit_impl(k_.q8_gemv_multi, static_cast<uint32_t>((N + 3) / 4), 1, 1, 128, 1, 1, barrier,
                           [&](catalyst::KernargPacker& kp) {
                             return kp.push_ptr(mat.va, err) && kp.push_ptr(mat.sc_va, err) &&
                                    kp.push<int32_t>(mat.sc_stride, err) && kp.push_ptr(0ull, err) &&
                                    kp.push_ptr(x_qs_va, err) && kp.push_ptr(x_qd_va, err) &&
                                    kp.push_ptr(y_va, err) && kp.push<int32_t>(m_rows, err) &&
                                    kp.push<int32_t>(N, err) && kp.push<int32_t>(K, err) &&
                                    kp.push<int32_t>(add_res, err);
                           });
        }
        return emit_impl(k_.q8_iu8_wmma64, static_cast<uint32_t>((N + 127) / 128),
                         static_cast<uint32_t>((m_rows + 63) / 64), 1, 256, 1, 1, barrier,
                         [&](catalyst::KernargPacker& kp) {
                           return kp.push_ptr(mat.va, err) && kp.push_ptr(mat.sc_va, err) &&
                                  kp.push<int32_t>(mat.sc_stride, err) &&
                                  kp.push_ptr(x_qs_va, err) && kp.push_ptr(x_qd_va, err) &&
                                  kp.push_ptr(y_va, err) && kp.push<int32_t>(m_rows, err) &&
                                  kp.push<int32_t>(N, err) && kp.push<int32_t>(K, err) &&
                                  kp.push<int32_t>(add_res, err);
                         });
      }
      if (mat.kind == MatKind::BF16) {
        if (m_rows == 1) {
          return emit_impl(k_.bf16_gemv_m1, static_cast<uint32_t>((N + 7) / 8), 1, 1, 128, 1, 1, barrier,
                           [&](catalyst::KernargPacker& kp) {
                             return kp.push_ptr(mat.va, err) && kp.push_ptr(0ull, err) &&
                                    kp.push_ptr(x_f32_va, err) && kp.push_ptr(y_va, err) &&
                                    kp.push<int32_t>(N, err) && kp.push<int32_t>(K, err) &&
                                    kp.push<int32_t>(add_res, err);
                           });
        }
        if (m_rows <= 16) {
          return emit_impl(k_.bf16_gemv_multi, static_cast<uint32_t>((N + 7) / 8),
                           static_cast<uint32_t>((m_rows + 7) / 8), 1, 128, 1, 1, barrier,
                           [&](catalyst::KernargPacker& kp) {
                             return kp.push_ptr(mat.va, err) && kp.push_ptr(0ull, err) &&
                                    kp.push_ptr(x_f32_va, err) && kp.push_ptr(y_va, err) &&
                                    kp.push<int32_t>(m_rows, err) && kp.push<int32_t>(N, err) &&
                                    kp.push<int32_t>(K, err) && kp.push<int32_t>(add_res, err);
                           });
        }
        return emit_impl(k_.bf16_wmma64, static_cast<uint32_t>((N + 63) / 64),
                         static_cast<uint32_t>((m_rows + 63) / 64), 1, 128, 1, 1, barrier,
                         [&](catalyst::KernargPacker& kp) {
                           return kp.push_ptr(mat.va, err) && kp.push_ptr(0ull, err) &&
                                  kp.push_ptr(x_bf16_va, err) && kp.push_ptr(y_va, err) &&
                                  kp.push<int32_t>(m_rows, err) && kp.push<int32_t>(N, err) &&
                                  kp.push<int32_t>(K, err) && kp.push<int32_t>(add_res, err);
                         });
      }
      if (mat.kind == MatKind::F32 && mat.bf16_va != 0) {
        if (m_rows <= 4) {
          return emit_impl(k_.bf16_gemv_m4, static_cast<uint32_t>((N + 3) / 4), 1, 1, 128, 1, 1, barrier,
                           [&](catalyst::KernargPacker& kp) {
                             return kp.push_ptr(mat.bf16_va, err) && kp.push_ptr(x_f32_va, err) &&
                                    kp.push_ptr(y_va, err) && kp.push<int32_t>(m_rows, err) &&
                                    kp.push<int32_t>(N, err) && kp.push<int32_t>(K, err) &&
                                    kp.push<int32_t>(add_res, err);
                           });
        }
        if (m_rows <= 16) {
          return emit_impl(k_.bf16_gemv_multi, static_cast<uint32_t>((N + 7) / 8),
                           static_cast<uint32_t>((m_rows + 7) / 8), 1, 128, 1, 1, barrier,
                           [&](catalyst::KernargPacker& kp) {
                             return kp.push_ptr(mat.bf16_va, err) && kp.push_ptr(0ull, err) &&
                                    kp.push_ptr(x_f32_va, err) && kp.push_ptr(y_va, err) &&
                                    kp.push<int32_t>(m_rows, err) && kp.push<int32_t>(N, err) &&
                                    kp.push<int32_t>(K, err) && kp.push<int32_t>(add_res, err);
                           });
        }
        if (x_bf16_va != 0) {
          return emit_impl(k_.bf16_wmma64, static_cast<uint32_t>((N + 63) / 64),
                           static_cast<uint32_t>((m_rows + 63) / 64), 1, 128, 1, 1, barrier,
                           [&](catalyst::KernargPacker& kp) {
                             return kp.push_ptr(mat.bf16_va, err) && kp.push_ptr(0ull, err) &&
                                    kp.push_ptr(x_bf16_va, err) && kp.push_ptr(y_va, err) &&
                                    kp.push<int32_t>(m_rows, err) && kp.push<int32_t>(N, err) &&
                                    kp.push<int32_t>(K, err) && kp.push<int32_t>(add_res, err);
                           });
        }
      }
      const int32_t wf = (mat.kind == MatKind::F32) ? 0 : 1;
      return emit_impl(k_.dense_gemv_any, static_cast<uint32_t>((N + 7) / 8),
                       static_cast<uint32_t>((m_rows + 3) / 4), 1, 128, 1, 1, barrier,
                       [&](catalyst::KernargPacker& kp) {
                         return kp.push_ptr(mat.va, err) && kp.push_ptr(x_f32_va, err) &&
                                kp.push_ptr(y_va, err) && kp.push<int32_t>(m_rows, err) &&
                                kp.push<int32_t>(N, err) && kp.push<int32_t>(K, err) &&
                                kp.push<int32_t>(wf, err) && kp.push<int32_t>(add_res, err);
                       });
    };

    auto try_emit_q8_multi = [&](const DevMatrix* mats[6], const uint64_t ys[6], int32_t n_mats,
                                 uint64_t x_qs_va, uint64_t x_qd_va, int32_t m_rows,
                                 bool& handled) -> bool {
      handled = false;
      if (m_rows > 4 || n_mats <= 1) return true;
      const int32_t sc_s = mats[0]->sc_stride;
      const int32_t K = mats[0]->cols;
      int32_t total_n = 0;
      for (int32_t i = 0; i < n_mats; ++i) {
        if (!mats[i] || mats[i]->kind != MatKind::Q8Soa || mats[i]->sc_stride != sc_s ||
            mats[i]->cols != K || (mats[i]->rows & 1) != 0) {
          return true;
        }
        total_n += mats[i]->rows;
      }
      handled = true;
      auto g_va = [&](int32_t i) -> uint64_t { return (i < n_mats) ? mats[i]->va : 0ull; };
      auto g_sc = [&](int32_t i) -> uint64_t { return (i < n_mats) ? mats[i]->sc_va : 0ull; };
      auto g_y  = [&](int32_t i) -> uint64_t { return (i < n_mats) ? ys[i] : 0ull; };
      auto g_n  = [&](int32_t i) -> int32_t  { return (i < n_mats) ? mats[i]->rows : 0; };
      if (m_rows == 1) {
        return emit(k_.q8_multi_proj_m1, static_cast<uint32_t>((total_n + 7) / 8), 1, 1, 128, 1, 1,
                    [&](catalyst::KernargPacker& kp) {
                      return kp.push_ptr(g_va(0), err) && kp.push_ptr(g_sc(0), err) && kp.push_ptr(g_y(0), err) && kp.push<int32_t>(g_n(0), err) &&
                             kp.push_ptr(g_va(1), err) && kp.push_ptr(g_sc(1), err) && kp.push_ptr(g_y(1), err) && kp.push<int32_t>(g_n(1), err) &&
                             kp.push_ptr(g_va(2), err) && kp.push_ptr(g_sc(2), err) && kp.push_ptr(g_y(2), err) && kp.push<int32_t>(g_n(2), err) &&
                             kp.push_ptr(g_va(3), err) && kp.push_ptr(g_sc(3), err) && kp.push_ptr(g_y(3), err) && kp.push<int32_t>(g_n(3), err) &&
                             kp.push_ptr(g_va(4), err) && kp.push_ptr(g_sc(4), err) && kp.push_ptr(g_y(4), err) && kp.push<int32_t>(g_n(4), err) &&
                             kp.push_ptr(g_va(5), err) && kp.push_ptr(g_sc(5), err) && kp.push_ptr(g_y(5), err) && kp.push<int32_t>(g_n(5), err) &&
                             kp.push<int32_t>(sc_s, err) && kp.push_ptr(x_qs_va, err) && kp.push_ptr(x_qd_va, err) &&
                             kp.push<int32_t>(K, err);
                    });
      }
      return emit(k_.q8_multi_proj, static_cast<uint32_t>((total_n + 7) / 8), 1, 1, 128, 1, 1,
                  [&](catalyst::KernargPacker& kp) {
                    return kp.push_ptr(g_va(0), err) && kp.push_ptr(g_sc(0), err) && kp.push_ptr(g_y(0), err) && kp.push<int32_t>(g_n(0), err) &&
                           kp.push_ptr(g_va(1), err) && kp.push_ptr(g_sc(1), err) && kp.push_ptr(g_y(1), err) && kp.push<int32_t>(g_n(1), err) &&
                           kp.push_ptr(g_va(2), err) && kp.push_ptr(g_sc(2), err) && kp.push_ptr(g_y(2), err) && kp.push<int32_t>(g_n(2), err) &&
                           kp.push_ptr(g_va(3), err) && kp.push_ptr(g_sc(3), err) && kp.push_ptr(g_y(3), err) && kp.push<int32_t>(g_n(3), err) &&
                           kp.push_ptr(g_va(4), err) && kp.push_ptr(g_sc(4), err) && kp.push_ptr(g_y(4), err) && kp.push<int32_t>(g_n(4), err) &&
                           kp.push_ptr(g_va(5), err) && kp.push_ptr(g_sc(5), err) && kp.push_ptr(g_y(5), err) && kp.push<int32_t>(g_n(5), err) &&
                           kp.push<int32_t>(sc_s, err) && kp.push_ptr(x_qs_va, err) && kp.push_ptr(x_qd_va, err) &&
                           kp.push<int32_t>(m_rows, err) && kp.push<int32_t>(K, err);
                  });
    };
    const bool record_gdp_trace =
        (!is_multi && has_mtp() && M >= 2 && M <= 4 && n_logit_rows == M && gdp_ssm_trace_buf_.cpu_ptr != nullptr);

    // 1. Embed & replicate to 3 streams
    if (!emit(k_.embed_streams, static_cast<uint32_t>(M), 1, 1, 256, 1, 1,
              [&](catalyst::KernargPacker& kp) {
                return kp.push_ptr(dev_token_embd_, err) &&
                       kp.push_ptr(sc_va(sc_.tok_off), err) &&
                       kp.push_ptr(sc_va(sc_.streams_off), err) &&
                       kp.push<int32_t>(M, err) && kp.push<int32_t>(D, err) &&
                       kp.push<int32_t>(S, err) && kp.push<int32_t>(embed_fmt_, err);
              })) {
      return false;
    }

    // 2. All 40 trunk blocks (with fused wide_write_read_rms deleting 79+ barriers!)
    bool next_attn_preloaded = false;
    bool final_head_preloaded = false;
    const int32_t n_final = out_all_h ? M : std::max(1, n_logit_rows);
    for (int32_t b = 0; b < arch_.n_blocks; ++b) {
      const auto& db = dev_blocks_[static_cast<size_t>(b)];
      const bool dual_shortcut = db.has_moe && db.has_shortcut_moe && (db.hc_moe_read != 0);
      // Shortcut MoE Dual-Stream Co-Schedule: for M<=4, the entire routed MoE branch reads
      // norm2/x2 computed BEFORE the mixer, so we overlap all 6 routed MoE stages concurrently
      // with the mixer & shared expert, hiding every 1-WG kernel & deleting 108 barriers/token!
      const bool use_shortcut_overlap =
          dual_shortcut && M <= 4 &&
          (db.is_gdp || !db.has_dsa_indexer || (!is_multi && (pos0 + M) <= arch_.dsa_topk));
      const int32_t L_ov = arch_.moe_latent_dim;
      const int32_t H_exp_ov = arch_.expert_hidden_dim;

      // Wide-residual read + RMSNorm for mixer (already done by previous block's fused wide_write_read_rms when b > 0!)
      const uint64_t x1_bf16_va = 0ull;  // Q8_0 GEMV/WMMA reads X_qs+X_d directly; no kernel reads x_bf16!
      const uint64_t x2_bf16_va = (M > 16) ? sc_va(sc_.x2_bf16_off) : 0ull;  // Only bf16_wmma64 router reads x2_bf16 at M>16!
      if (!next_attn_preloaded) {
        if (!emit(k_.wide_read_rms, static_cast<uint32_t>(M), 1, 1, 256, 1, 1,
                  [&](catalyst::KernargPacker& kp) {
                    return kp.push_ptr(sc_va(sc_.streams_off), err) &&
                           kp.push_ptr(db.hc_attn_read, err) &&
                           kp.push_ptr(db.attn_norm, err) &&
                           kp.push_ptr(sc_va(sc_.norm1_f32_off), err) &&
                           kp.push_ptr(sc_va(sc_.x_qs_off), err) &&
                           kp.push_ptr(sc_va(sc_.x_qd_off), err) &&
                           kp.push_ptr(x1_bf16_va, err) &&
                           kp.push_ptr(dual_shortcut ? db.hc_moe_read : 0ull, err) &&
                           kp.push_ptr(dual_shortcut ? db.ffn_pre_exp_norm : 0ull, err) &&
                           kp.push_ptr(dual_shortcut ? sc_va(sc_.norm2_f32_off) : 0ull, err) &&
                           kp.push_ptr(dual_shortcut ? sc_va(sc_.x2_qs_off) : 0ull, err) &&
                           kp.push_ptr(dual_shortcut ? sc_va(sc_.x2_qd_off) : 0ull, err) &&
                           kp.push_ptr(dual_shortcut ? x2_bf16_va : 0ull, err) &&
                           kp.push<int32_t>(M, err) && kp.push<int32_t>(D, err) &&
                           kp.push<int32_t>(S, err) && kp.push<float>(arch_.norm_eps, err);
                  })) {
          return false;
        }
      }
      next_attn_preloaded = false;

      if (db.is_gdp) {
        // GDP projections: 6-way fused Q8_0 GEMV for M<=4, else INT8 WMMA64!
        bool gdp_fused = false;
        const DevMatrix* gdp_mats[6] = {&db.attn_q, &db.attn_k, &db.attn_v,
                                        &db.ssm_alpha, &db.ssm_beta, &db.attn_gate};
        const uint64_t gdp_ys[6] = {sc_va(sc_.q_off), sc_va(sc_.k_off), sc_va(sc_.v_off),
                                    sc_va(sc_.decay_off), sc_va(sc_.beta_off), sc_va(sc_.gate_off)};
        if (!try_emit_q8_multi(gdp_mats, gdp_ys, 6, sc_va(sc_.x_qs_off), sc_va(sc_.x_qd_off), M, gdp_fused)) {
          return false;
        }
        if (!gdp_fused) {
          if (!emit_linear(db.attn_q, sc_va(sc_.norm1_f32_off), sc_va(sc_.x_qs_off),
                           sc_va(sc_.x_qd_off), sc_va(sc_.x_bf16_off), sc_va(sc_.q_off), M, 0, true) ||
              !emit_linear(db.attn_k, sc_va(sc_.norm1_f32_off), sc_va(sc_.x_qs_off),
                           sc_va(sc_.x_qd_off), sc_va(sc_.x_bf16_off), sc_va(sc_.k_off), M, 0, false) ||
              !emit_linear(db.attn_v, sc_va(sc_.norm1_f32_off), sc_va(sc_.x_qs_off),
                           sc_va(sc_.x_qd_off), sc_va(sc_.x_bf16_off), sc_va(sc_.v_off), M, 0, false) ||
              !emit_linear(db.ssm_alpha, sc_va(sc_.norm1_f32_off), sc_va(sc_.x_qs_off),
                           sc_va(sc_.x_qd_off), sc_va(sc_.x_bf16_off), sc_va(sc_.decay_off), M, 0, false) ||
              !emit_linear(db.ssm_beta, sc_va(sc_.norm1_f32_off), sc_va(sc_.x_qs_off),
                           sc_va(sc_.x_qd_off), sc_va(sc_.x_bf16_off), sc_va(sc_.beta_off), M, 0, false) ||
              !emit_linear(db.attn_gate, sc_va(sc_.norm1_f32_off), sc_va(sc_.x_qs_off),
                           sc_va(sc_.x_qd_off), sc_va(sc_.x_bf16_off), sc_va(sc_.gate_off), M, 0, false)) {
            return false;
          }
        }
        if (use_shortcut_overlap) {
          // Stage 1 overlap: router + lat_dn run concurrently with gdp_proj!
          if (!emit_linear(db.ffn_gate_inp, sc_va(sc_.norm2_f32_off), sc_va(sc_.x2_qs_off),
                           sc_va(sc_.x2_qd_off), sc_va(sc_.x2_bf16_off), sc_va(sc_.router_logits_off), M, 0, false) ||
              !emit_linear(db.ffn_latent_down, sc_va(sc_.norm2_f32_off), sc_va(sc_.x2_qs_off),
                           sc_va(sc_.x2_qd_off), sc_va(sc_.x2_bf16_off), sc_va(sc_.lat_in_off), M, 0, false)) {
            return false;
          }
        }
        // Parallel Barrier-Free 96-WG GDP Prefill (M>=16) OR Multi-Slot Batched GDP OR Fused 24-WG GDP + Q8 Quant!
        const size_t ns_ptrs = static_cast<size_t>(max_slots());
        const uint64_t ssm_va = sl.gdp_ssm_buf.va + static_cast<size_t>(db.gdp_idx) * gdp_ssm_layer_bytes_;
        const uint64_t conv_va = sl.gdp_conv_buf.va + static_cast<size_t>(db.gdp_idx) * gdp_conv_layer_bytes_;
        const int32_t q_dim_gdp = arch_.gdp_n_v_heads * 128;
        const int32_t k_dim_gdp = arch_.gdp_num_householder * arch_.gdp_n_v_heads * 128;
        const int32_t v_dim_gdp = arch_.gdp_num_householder * arch_.gdp_n_v_heads * 64;
        const size_t total_conv_bytes =
            static_cast<size_t>(M) * static_cast<size_t>(q_dim_gdp + k_dim_gdp + v_dim_gdp) * sizeof(uint16_t);
        const bool use_parallel_gdp =
            (!is_multi && M >= 16 && !record_gdp_trace && arch_.gdp_num_householder <= 4 && total_conv_bytes <= moe_act_bytes_);
        if (is_multi) {
          const uint64_t c_ptrs_va = sc_va(sc_.slot_conv_ptrs_off) + static_cast<size_t>(db.gdp_idx) * ns_ptrs * sizeof(uint64_t);
          const uint64_t s_ptrs_va = sc_va(sc_.slot_ssm_ptrs_off) + static_cast<size_t>(db.gdp_idx) * ns_ptrs * sizeof(uint64_t);
          if (!emit(k_.gdp_step_slots, static_cast<uint32_t>(arch_.gdp_n_v_heads),
                    static_cast<uint32_t>(M), 1, 256, 1, 1,
                    [&](catalyst::KernargPacker& kp) {
                      return kp.push_ptr(sc_va(sc_.q_off), err) &&
                             kp.push_ptr(sc_va(sc_.k_off), err) &&
                             kp.push_ptr(sc_va(sc_.v_off), err) &&
                             kp.push_ptr(sc_va(sc_.decay_off), err) &&
                             kp.push_ptr(sc_va(sc_.beta_off), err) &&
                             kp.push_ptr(sc_va(sc_.gate_off), err) &&
                             kp.push_ptr(db.ssm_conv1d, err) &&
                             kp.push_ptr(db.ssm_a, err) &&
                             kp.push_ptr(db.ssm_dt_bias, err) &&
                             kp.push_ptr(db.ssm_norm, err) &&
                             kp.push_ptr(c_ptrs_va, err) &&
                             kp.push_ptr(s_ptrs_va, err) &&
                             kp.push_ptr(sc_va(sc_.attn_out_off), err) &&
                             kp.push_ptr(sc_va(sc_.x_qs_off), err) &&
                             kp.push_ptr(sc_va(sc_.x_qd_off), err) &&
                             kp.push<int32_t>(M, err) &&
                             kp.push<int32_t>(arch_.gdp_n_v_heads, err) &&
                             kp.push<int32_t>(arch_.gdp_num_householder, err) &&
                             kp.push<int32_t>(arch_.gdp_has_decay_min ? 1 : 0, err) &&
                             kp.push<float>(arch_.gdp_decay_min, err) &&
                             kp.push<float>(arch_.norm_eps, err);
                    })) {
            return false;
          }
          if (use_shortcut_overlap) {
            if (!emit_nb(k_.router_topk, static_cast<uint32_t>(M), 1, 1, 256, 1, 1,
                         [&](catalyst::KernargPacker& kp) {
                           return kp.push_ptr(sc_va(sc_.router_logits_off), err) &&
                                  kp.push_ptr(db.ffn_exp_probs_b, err) &&
                                  kp.push_ptr(sc_va(sc_.topk_ids_off), err) &&
                                  kp.push_ptr(sc_va(sc_.topk_w_off), err) &&
                                  kp.push<int32_t>(M, err) && kp.push<int32_t>(arch_.n_experts, err) &&
                                  kp.push<int32_t>(arch_.top_k, err) &&
                                  kp.push<float>(arch_.routed_scale, err) &&
                                  kp.push<int32_t>(arch_.router_bias_in_score_space ? 1 : 0, err);
                         })) {
              return false;
            }
          }
        } else if (use_parallel_gdp) {
          const uint64_t q_conv_va = sc_va(sc_.moe_act_off);
          const uint64_t k_conv_va = q_conv_va + static_cast<size_t>(M) * q_dim_gdp * sizeof(uint16_t);
          const uint64_t v_conv_va = k_conv_va + static_cast<size_t>(M) * k_dim_gdp * sizeof(uint16_t);
          if (!emit(k_.gdp_prefill_conv, static_cast<uint32_t>(arch_.gdp_n_v_heads),
                    static_cast<uint32_t>((M + 15) / 16), 1, 128, 1, 1,
                    [&](catalyst::KernargPacker& kp) {
                      return kp.push_ptr(sc_va(sc_.q_off), err) &&
                             kp.push_ptr(sc_va(sc_.k_off), err) &&
                             kp.push_ptr(sc_va(sc_.v_off), err) &&
                             kp.push_ptr(db.ssm_conv1d, err) &&
                             kp.push_ptr(conv_va, err) &&
                             kp.push_ptr(q_conv_va, err) &&
                             kp.push_ptr(k_conv_va, err) &&
                             kp.push_ptr(v_conv_va, err) &&
                             kp.push<int32_t>(M, err) &&
                             kp.push<int32_t>(arch_.gdp_n_v_heads, err) &&
                             kp.push<int32_t>(arch_.gdp_num_householder, err);
                    }) ||
              !emit(k_.gdp_prefill_recur, static_cast<uint32_t>(arch_.gdp_n_v_heads), 4, 1, 128, 1, 1,
                    [&](catalyst::KernargPacker& kp) {
                      return kp.push_ptr(sc_va(sc_.q_off), err) &&
                             kp.push_ptr(sc_va(sc_.k_off), err) &&
                             kp.push_ptr(sc_va(sc_.v_off), err) &&
                             kp.push_ptr(q_conv_va, err) &&
                             kp.push_ptr(k_conv_va, err) &&
                             kp.push_ptr(v_conv_va, err) &&
                             kp.push_ptr(sc_va(sc_.decay_off), err) &&
                             kp.push_ptr(sc_va(sc_.beta_off), err) &&
                             kp.push_ptr(db.ssm_a, err) &&
                             kp.push_ptr(db.ssm_dt_bias, err) &&
                             kp.push_ptr(conv_va, err) &&
                             kp.push_ptr(ssm_va, err) &&
                             kp.push_ptr(sc_va(sc_.attn_out_off), err) &&
                             kp.push<int32_t>(M, err) &&
                             kp.push<int32_t>(arch_.gdp_n_v_heads, err) &&
                             kp.push<int32_t>(arch_.gdp_num_householder, err) &&
                             kp.push<int32_t>(arch_.gdp_has_decay_min ? 1 : 0, err) &&
                             kp.push<float>(arch_.gdp_decay_min, err);
                    }) ||
              !emit(k_.gdp_norm_gate_quant, static_cast<uint32_t>(arch_.gdp_n_v_heads),
                    static_cast<uint32_t>(M), 1, 64, 1, 1,
                    [&](catalyst::KernargPacker& kp) {
                      return kp.push_ptr(sc_va(sc_.attn_out_off), err) &&
                             kp.push_ptr(sc_va(sc_.gate_off), err) &&
                             kp.push_ptr(db.ssm_norm, err) &&
                             kp.push_ptr(sc_va(sc_.attn_out_off), err) &&
                             kp.push_ptr(sc_va(sc_.x_qs_off), err) &&
                             kp.push_ptr(sc_va(sc_.x_qd_off), err) &&
                             kp.push_ptr(0ull, err) &&
                             kp.push<int32_t>(M, err) &&
                             kp.push<int32_t>(arch_.gdp_n_v_heads, err) &&
                             kp.push<float>(arch_.norm_eps, err);
                    })) {
            return false;
          }
        } else {
          const uint64_t ssm_tr_va = record_gdp_trace
              ? (gdp_ssm_trace_buf_.va + static_cast<size_t>(db.gdp_idx) * 4u * gdp_ssm_layer_bytes_)
              : 0ull;
          const uint64_t conv_tr_va = record_gdp_trace
              ? (gdp_conv_trace_buf_.va + static_cast<size_t>(db.gdp_idx) * 4u * gdp_conv_layer_bytes_)
              : 0ull;
          if (!emit(k_.gdp_step, static_cast<uint32_t>(arch_.gdp_n_v_heads), 1, 1, 256, 1, 1,
                    [&](catalyst::KernargPacker& kp) {
                      return kp.push_ptr(sc_va(sc_.q_off), err) &&
                             kp.push_ptr(sc_va(sc_.k_off), err) &&
                             kp.push_ptr(sc_va(sc_.v_off), err) &&
                             kp.push_ptr(sc_va(sc_.decay_off), err) &&
                             kp.push_ptr(sc_va(sc_.beta_off), err) &&
                             kp.push_ptr(sc_va(sc_.gate_off), err) &&
                             kp.push_ptr(db.ssm_conv1d, err) &&
                             kp.push_ptr(db.ssm_a, err) &&
                             kp.push_ptr(db.ssm_dt_bias, err) &&
                             kp.push_ptr(db.ssm_norm, err) &&
                             kp.push_ptr(conv_va, err) &&
                             kp.push_ptr(ssm_va, err) &&
                             kp.push_ptr(sc_va(sc_.attn_out_off), err) &&
                             kp.push_ptr(sc_va(sc_.x_qs_off), err) &&
                             kp.push_ptr(sc_va(sc_.x_qd_off), err) &&
                             kp.push_ptr(0ull, err) &&
                             kp.push_ptr(ssm_tr_va, err) &&
                             kp.push_ptr(conv_tr_va, err) &&
                             kp.push<int32_t>(M, err) &&
                             kp.push<int32_t>(arch_.gdp_n_v_heads, err) &&
                             kp.push<int32_t>(arch_.gdp_num_householder, err) &&
                             kp.push<int32_t>(arch_.gdp_has_decay_min ? 1 : 0, err) &&
                             kp.push<float>(arch_.gdp_decay_min, err) &&
                             kp.push<float>(arch_.norm_eps, err);
                    })) {
              return false;
            }
            if (use_shortcut_overlap) {
              // Stage 2 overlap: 1-WG router_topk hides 100% inside 24-WG gdp_step!
              if (!emit_nb(k_.router_topk, static_cast<uint32_t>(M), 1, 1, 256, 1, 1,
                           [&](catalyst::KernargPacker& kp) {
                             return kp.push_ptr(sc_va(sc_.router_logits_off), err) &&
                                    kp.push_ptr(db.ffn_exp_probs_b, err) &&
                                    kp.push_ptr(sc_va(sc_.topk_ids_off), err) &&
                                    kp.push_ptr(sc_va(sc_.topk_w_off), err) &&
                                    kp.push<int32_t>(M, err) && kp.push<int32_t>(arch_.n_experts, err) &&
                                    kp.push<int32_t>(arch_.top_k, err) &&
                                    kp.push<float>(arch_.routed_scale, err) &&
                                    kp.push<int32_t>(arch_.router_bias_in_score_space ? 1 : 0, err);
                           })) {
                return false;
              }
            }
        }
        // Fused quant already populated x_qs/x_qd -> project directly via attn_out (wo: 1536 -> 3072)!
        if (!emit_linear(db.attn_out, sc_va(sc_.attn_out_off), sc_va(sc_.x_qs_off),
                         sc_va(sc_.x_qd_off), sc_va(sc_.x_bf16_off), sc_va(sc_.upd1_off), M, 0)) {
          return false;
        }
        if (use_shortcut_overlap) {
          // Stage 3 overlap: moe_w1 runs concurrently with gdp attn_out!
          if (!emit_nb(k_.moe_w1, static_cast<uint32_t>((H_exp_ov + 31) / 32),
                       static_cast<uint32_t>(arch_.top_k), static_cast<uint32_t>(M), 128, 1, 1,
                       [&](catalyst::KernargPacker& kp) {
                         return kp.push_ptr(db.ffn_up_exps.qs_va, err) &&
                                kp.push_ptr(db.ffn_up_exps.sc_va, err) &&
                                kp.push<uint64_t>(db.ffn_up_exps.qs_exp_stride, err) &&
                                kp.push<uint64_t>(db.ffn_up_exps.sc_exp_stride, err) &&
                                kp.push<int32_t>(db.ffn_up_exps.sc_row_stride, err) &&
                                kp.push_ptr(sc_va(sc_.lat_in_off), err) &&
                                kp.push_ptr(sc_va(sc_.topk_ids_off), err) &&
                                kp.push_ptr(sc_va(sc_.moe_act_off), err) &&
                                kp.push<int32_t>(M, err) && kp.push<int32_t>(arch_.top_k, err) &&
                                kp.push<int32_t>(H_exp_ov, err) && kp.push<int32_t>(L_ov, err) &&
                                kp.push<float>(arch_.clamp_scale, err);
                       })) {
            return false;
          }
        }
      } else {
        // DSA Sparse MQA-256: 4-way fused Q8_0 GEMV (Q,K,V,idx_k) for M<=4!
        bool dsa_fused = false;
        const DevMatrix* dsa_mats[6] = {&db.attn_q, &db.attn_k, &db.attn_v,
                                        db.has_dsa_indexer ? &db.idx_k : nullptr, nullptr, nullptr};
        const uint64_t dsa_ys[6] = {sc_va(sc_.q_off), sc_va(sc_.k_off), sc_va(sc_.v_off),
                                    sc_va(sc_.idx_k_off), 0ull, 0ull};
        if (!try_emit_q8_multi(dsa_mats, dsa_ys, db.has_dsa_indexer ? 4 : 3,
                               sc_va(sc_.x_qs_off), sc_va(sc_.x_qd_off), M, dsa_fused)) {
          return false;
        }
        if (!dsa_fused) {
          if (!emit_linear(db.attn_q, sc_va(sc_.norm1_f32_off), sc_va(sc_.x_qs_off),
                           sc_va(sc_.x_qd_off), sc_va(sc_.x_bf16_off), sc_va(sc_.q_off), M, 0, true) ||
              !emit_linear(db.attn_k, sc_va(sc_.norm1_f32_off), sc_va(sc_.x_qs_off),
                           sc_va(sc_.x_qd_off), sc_va(sc_.x_bf16_off), sc_va(sc_.k_off), M, 0, false) ||
              !emit_linear(db.attn_v, sc_va(sc_.norm1_f32_off), sc_va(sc_.x_qs_off),
                           sc_va(sc_.x_qd_off), sc_va(sc_.x_bf16_off), sc_va(sc_.v_off), M, 0, false)) {
            return false;
          }
          if (db.has_dsa_indexer) {
            if (!emit_linear(db.idx_k, sc_va(sc_.norm1_f32_off), sc_va(sc_.x_qs_off),
                             sc_va(sc_.x_qd_off), sc_va(sc_.x_bf16_off), sc_va(sc_.idx_k_off), M, 0, false)) {
              return false;
            }
          }
        }
        if (use_shortcut_overlap) {
          if (!emit_linear(db.ffn_gate_inp, sc_va(sc_.norm2_f32_off), sc_va(sc_.x2_qs_off),
                           sc_va(sc_.x2_qd_off), sc_va(sc_.x2_bf16_off), sc_va(sc_.router_logits_off), M, 0, false) ||
              !emit_linear(db.ffn_latent_down, sc_va(sc_.norm2_f32_off), sc_va(sc_.x2_qs_off),
                           sc_va(sc_.x2_qd_off), sc_va(sc_.x2_bf16_off), sc_va(sc_.lat_in_off), M, 0, false)) {
            return false;
          }
        }
        const size_t ns_ptrs = static_cast<size_t>(max_slots());
        const uint64_t k_ptrs_va = sc_va(sc_.slot_k_ptrs_off) + static_cast<size_t>(db.dsa_idx) * ns_ptrs * sizeof(uint64_t);
        const uint64_t v_ptrs_va = sc_va(sc_.slot_v_ptrs_off) + static_cast<size_t>(db.dsa_idx) * ns_ptrs * sizeof(uint64_t);
        const uint64_t ik_ptrs_va = sc_va(sc_.slot_idx_k_ptrs_off) + static_cast<size_t>(db.dsa_idx) * ns_ptrs * sizeof(uint64_t);
        const uint64_t k_cache_va = sl.dsa_k_buf.va + static_cast<size_t>(db.dsa_idx) * dsa_kv_layer_bytes_;
        const uint64_t v_cache_va = sl.dsa_v_buf.va + static_cast<size_t>(db.dsa_idx) * dsa_kv_layer_bytes_;
        if (is_multi) {
          if (!emit(k_.mqa_kv_write_slots, static_cast<uint32_t>(M), 1, 1, 256, 1, 1,
                    [&](catalyst::KernargPacker& kp) {
                      return kp.push_ptr(sc_va(sc_.k_off), err) &&
                             kp.push_ptr(sc_va(sc_.v_off), err) &&
                             kp.push_ptr(k_ptrs_va, err) &&
                             kp.push_ptr(v_ptrs_va, err) &&
                             kp.push_ptr(sc_va(sc_.slot_pos_arr_off), err) &&
                             kp.push<int32_t>(M, err);
                    })) {
            return false;
          }
        } else {
          if (!emit(k_.mqa_kv_write, static_cast<uint32_t>(M), 1, 1, 256, 1, 1,
                    [&](catalyst::KernargPacker& kp) {
                      return kp.push_ptr(sc_va(sc_.k_off), err) &&
                             kp.push_ptr(sc_va(sc_.v_off), err) &&
                             kp.push_ptr(k_cache_va, err) &&
                             kp.push_ptr(v_cache_va, err) &&
                             kp.push<int32_t>(pos0, err) && kp.push<int32_t>(M, err);
                    })) {
            return false;
          }
          record_pos0_patch(k_.mqa_kv_write, 4);
        }
        if (use_shortcut_overlap) {
          if (!emit_nb(k_.router_topk, static_cast<uint32_t>(M), 1, 1, 256, 1, 1,
                       [&](catalyst::KernargPacker& kp) {
                         return kp.push_ptr(sc_va(sc_.router_logits_off), err) &&
                                kp.push_ptr(db.ffn_exp_probs_b, err) &&
                                kp.push_ptr(sc_va(sc_.topk_ids_off), err) &&
                                kp.push_ptr(sc_va(sc_.topk_w_off), err) &&
                                kp.push<int32_t>(M, err) && kp.push<int32_t>(arch_.n_experts, err) &&
                                kp.push<int32_t>(arch_.top_k, err) &&
                                kp.push<float>(arch_.routed_scale, err) &&
                                kp.push<int32_t>(arch_.router_bias_in_score_space ? 1 : 0, err);
                       })) {
            return false;
          }
        }
        // Indexer K-cache maintenance (overlapped with mqa_kv_write!)
        uint64_t topk_va = 0ull;
        if (db.has_dsa_indexer) {
          const uint64_t idx_k_cache_va =
              sl.dsa_idx_k_buf.va + static_cast<size_t>(db.dsa_idx) * dsa_idx_layer_bytes_;
          if (is_multi) {
            if (!emit_nb(k_.idx_k_write_slots, static_cast<uint32_t>(M), 1, 1, 256, 1, 1,
                         [&](catalyst::KernargPacker& kp) {
                           return kp.push_ptr(sc_va(sc_.idx_k_off), err) &&
                                  kp.push_ptr(db.idx_k_norm_w, err) &&
                                  kp.push_ptr(db.idx_k_norm_b, err) &&
                                  kp.push_ptr(ik_ptrs_va, err) &&
                                  kp.push_ptr(sc_va(sc_.slot_pos_arr_off), err) &&
                                  kp.push<int32_t>(M, err) &&
                                  kp.push<int32_t>(arch_.dsa_head_dim, err) &&
                                  kp.push<float>(arch_.dsa_norm_eps, err);
                         })) {
              return false;
            }
          } else {
            if (!emit_nb(k_.layernorm, static_cast<uint32_t>(M), 1, 1, 256, 1, 1,
                         [&](catalyst::KernargPacker& kp) {
                           return kp.push_ptr(sc_va(sc_.idx_k_off), err) &&
                                  kp.push_ptr(db.idx_k_norm_w, err) &&
                                  kp.push_ptr(db.idx_k_norm_b, err) &&
                                  kp.push_ptr(0ull, err) &&
                                  kp.push_ptr(idx_k_cache_va, err) &&
                                  kp.push<int32_t>(pos0, err) && kp.push<int32_t>(M, err) &&
                                  kp.push<int32_t>(arch_.dsa_head_dim, err) &&
                                  kp.push<float>(arch_.dsa_norm_eps, err);
                         })) {
              return false;
            }
            record_pos0_patch(k_.layernorm, 5);
          }
          // 100% GPU-Resident Indexer Scoring + 3-Pass Radix Top-2048 (zero CPU flush, 64 MiB cap!)
          const bool need_sparse = is_multi ? (n_sparse_slots > 0) : (pos0 + M > arch_.dsa_topk);
          if (need_sparse) {
            const float w_scale = 1.0f / std::sqrt(static_cast<float>(arch_.dsa_head_dim * arch_.dsa_n_heads));
            if (!emit(k_.layernorm, static_cast<uint32_t>(M), 1, 1, 256, 1, 1,
                      [&](catalyst::KernargPacker& kp) {
                        return kp.push_ptr(sc_va(sc_.norm1_f32_off), err) &&
                               kp.push_ptr(db.idx_q_norm_w, err) &&
                               kp.push_ptr(db.idx_q_norm_b, err) &&
                               kp.push_ptr(sc_va(sc_.idx_qnorm_off), err) &&
                               kp.push_ptr(0ull, err) && kp.push<int32_t>(0, err) &&
                               kp.push<int32_t>(M, err) && kp.push<int32_t>(D, err) &&
                               kp.push<float>(arch_.dsa_norm_eps, err);
                      }) ||
                !emit_quant(sc_va(sc_.idx_qnorm_off), sc_va(sc_.x_qs_off), sc_va(sc_.x_qd_off),
                            sc_va(sc_.x_bf16_off), M, D) ||
                !emit_linear(db.idx_q_b, sc_va(sc_.idx_qnorm_off), sc_va(sc_.x_qs_off),
                             sc_va(sc_.x_qd_off), sc_va(sc_.x_bf16_off), sc_va(sc_.idx_q_off), M, 0) ||
                !emit_quant(sc_va(sc_.norm1_f32_off), sc_va(sc_.x_qs_off), sc_va(sc_.x_qd_off),
                            sc_va(sc_.x_bf16_off), M, D) ||
                !emit_linear(db.idx_proj, sc_va(sc_.norm1_f32_off), sc_va(sc_.x_qs_off),
                             sc_va(sc_.x_qd_off), sc_va(sc_.x_bf16_off), sc_va(sc_.idx_w_off), M, 0)) {
              return false;
            }
            if (is_multi) {
              const uint32_t t_groups = std::min<uint32_t>(
                  1024u, static_cast<uint32_t>((max_sparse_seq + 7) / 8));
              if (!emit(k_.dsa_scores_slots, t_groups, static_cast<uint32_t>(n_sparse_slots), 1, 256, 1, 1,
                        [&](catalyst::KernargPacker& kp) {
                          return kp.push_ptr(sc_va(sc_.idx_q_off), err) &&
                                 kp.push_ptr(sc_va(sc_.idx_w_off), err) &&
                                 kp.push_ptr(ik_ptrs_va, err) &&
                                 kp.push_ptr(sc_va(sc_.slot_pos_arr_off), err) &&
                                 kp.push_ptr(sc_va(sc_.slot_sparse_ids_off), err) &&
                                 kp.push_ptr(idx_scores_buf_.va, err) &&
                                 kp.push<int32_t>(n_sparse_slots, err) &&
                                 kp.push<int32_t>(max_sparse_seq, err) &&
                                 kp.push<float>(w_scale, err);
                        }) ||
                  !emit_gpu_topk(sc_va(sc_.slot_sparse_seq_lens_off), n_sparse_slots, max_sparse_seq) ||
                  !emit(k_.dsa_topk_emit, 1u, static_cast<uint32_t>(n_sparse_slots), 1, 256, 1, 1,
                        [&](catalyst::KernargPacker& kp) {
                          return kp.push_ptr(idx_scores_buf_.va, err) &&
                                 kp.push_ptr(sc_va(sc_.slot_sparse_seq_lens_off), err) &&
                                 kp.push_ptr(sc_va(sc_.dsa_topk_state_off), err) &&
                                 kp.push_ptr(sc_va(sc_.idx_topk_off), err) &&
                                 kp.push<int32_t>(max_sparse_seq, err) &&
                                 kp.push<int32_t>(arch_.dsa_topk, err);
                        })) {
                return false;
              }
            } else {
              const int32_t kv_stride = pos0 + M;
              const size_t row_bytes = static_cast<size_t>(kv_stride) * sizeof(float);
              const int32_t tile_rows = std::max<int32_t>(
                  1, std::min<int32_t>(M, std::min<int32_t>(kMaxTopkTileRows,
                                                            static_cast<int32_t>(kMaxIdxScoresBytes / row_bytes))));
              for (int32_t toff = 0; toff < M; toff += tile_rows) {
                const int32_t nt = std::min(tile_rows, M - toff);
                if (toff > 0 && !flush_burst()) return false;
                const int32_t tile_kv = pos0 + toff + nt;
                const uint32_t t_groups = std::min<uint32_t>(
                    1024u, static_cast<uint32_t>((tile_kv + 7) / 8));
                const uint64_t q_tile_va = sc_va(sc_.idx_q_off) + static_cast<size_t>(toff) * 512u * sizeof(float);
                const uint64_t w_tile_va = sc_va(sc_.idx_w_off) + static_cast<size_t>(toff) * 4u * sizeof(float);
                const uint64_t sl_tile_va = sc_va(sc_.dsa_topk_seq_lens_off) + static_cast<size_t>(toff) * sizeof(int32_t);
                const uint64_t tk_out_va = sc_va(sc_.idx_topk_off) +
                                           static_cast<size_t>(toff) * static_cast<size_t>(arch_.dsa_topk) * sizeof(int32_t);
                if (!emit(k_.dsa_scores_tile, t_groups, static_cast<uint32_t>((nt + 7) / 8), 1, 256, 1, 1,
                          [&](catalyst::KernargPacker& kp) {
                            return kp.push_ptr(q_tile_va, err) &&
                                   kp.push_ptr(w_tile_va, err) &&
                                   kp.push_ptr(idx_k_cache_va, err) &&
                                   kp.push_ptr(idx_scores_buf_.va, err) &&
                                   kp.push<int32_t>(nt, err) &&
                                   kp.push<int32_t>(pos0 + toff, err) &&
                                   kp.push<int32_t>(tile_kv, err) &&
                                   kp.push<float>(w_scale, err);
                          }) ||
                    !emit_gpu_topk(sl_tile_va, nt, tile_kv) ||
                    !emit(k_.dsa_topk_emit, 1u, static_cast<uint32_t>(nt), 1, 256, 1, 1,
                          [&](catalyst::KernargPacker& kp) {
                            return kp.push_ptr(idx_scores_buf_.va, err) &&
                                   kp.push_ptr(sl_tile_va, err) &&
                                   kp.push_ptr(sc_va(sc_.dsa_topk_state_off), err) &&
                                   kp.push_ptr(tk_out_va, err) &&
                                   kp.push<int32_t>(tile_kv, err) &&
                                   kp.push<int32_t>(arch_.dsa_topk, err);
                          })) {
                  return false;
                }
              }
            }
            topk_va = sc_va(sc_.idx_topk_off);
          }
        }
        // Sparse/Full MQA-256 Attention: Hardware FP16 WMMA FlashAttention (single-slot or multi-slot!)
        if (is_multi) {
          if (!emit(k_.mqa_slots_wmma, static_cast<uint32_t>(M), 1, 1, 128, 1, 1,
                    [&](catalyst::KernargPacker& kp) {
                      return kp.push_ptr(sc_va(sc_.q_off), err) &&
                             kp.push_ptr(k_ptrs_va, err) &&
                             kp.push_ptr(v_ptrs_va, err) &&
                             kp.push_ptr(sc_va(sc_.slot_pos_arr_off), err) &&
                             kp.push_ptr(topk_va, err) &&
                             kp.push_ptr(sc_va(sc_.slot_topk_row_arr_off), err) &&
                             kp.push_ptr(sc_va(sc_.attn_out_off), err) &&
                             kp.push<int32_t>(M, err) && kp.push<int32_t>(arch_.n_heads, err) &&
                             kp.push<int32_t>(arch_.dsa_topk, err);
                    })) {
            return false;
          }
        } else if (arch_.head_dim == 256 && arch_.n_heads <= 16) {
          if (!emit(k_.mqa_wmma, static_cast<uint32_t>(M), 1, 1, 128, 1, 1,
                    [&](catalyst::KernargPacker& kp) {
                      return kp.push_ptr(sc_va(sc_.q_off), err) &&
                             kp.push_ptr(k_cache_va, err) &&
                             kp.push_ptr(v_cache_va, err) &&
                             kp.push_ptr(topk_va, err) &&
                             kp.push_ptr(sc_va(sc_.attn_out_off), err) &&
                             kp.push<int32_t>(M, err) && kp.push<int32_t>(arch_.n_heads, err) &&
                             kp.push<int32_t>(pos0, err) && kp.push<int32_t>(arch_.dsa_topk, err);
                    })) {
            return false;
          }
          record_pos0_patch(k_.mqa_wmma, 7);
        } else {
          if (!emit(k_.mqa_attn, static_cast<uint32_t>(arch_.n_heads), static_cast<uint32_t>(M), 1,
                    256, 1, 1, [&](catalyst::KernargPacker& kp) {
                      return kp.push_ptr(sc_va(sc_.q_off), err) &&
                             kp.push_ptr(k_cache_va, err) &&
                             kp.push_ptr(v_cache_va, err) &&
                             kp.push_ptr(topk_va, err) &&
                             kp.push_ptr(sc_va(sc_.attn_out_off), err) &&
                             kp.push<int32_t>(M, err) && kp.push<int32_t>(arch_.n_heads, err) &&
                             kp.push<int32_t>(pos0, err) && kp.push<int32_t>(arch_.dsa_topk, err);
                    })) {
            return false;
          }
          record_pos0_patch(k_.mqa_attn, 7);
        }
        const int32_t qdim = arch_.n_heads * arch_.head_dim;
        if (!emit_quant(sc_va(sc_.attn_out_off), sc_va(sc_.x_qs_off), sc_va(sc_.x_qd_off),
                        sc_va(sc_.x_bf16_off), M, qdim) ||
            !emit_linear(db.attn_out, sc_va(sc_.attn_out_off), sc_va(sc_.x_qs_off),
                         sc_va(sc_.x_qd_off), sc_va(sc_.x_bf16_off), sc_va(sc_.upd1_off), M, 0)) {
          return false;
        }
        if (use_shortcut_overlap) {
          if (!emit_nb(k_.moe_w1, static_cast<uint32_t>((H_exp_ov + 31) / 32),
                       static_cast<uint32_t>(arch_.top_k), static_cast<uint32_t>(M), 128, 1, 1,
                       [&](catalyst::KernargPacker& kp) {
                         return kp.push_ptr(db.ffn_up_exps.qs_va, err) &&
                                kp.push_ptr(db.ffn_up_exps.sc_va, err) &&
                                kp.push<uint64_t>(db.ffn_up_exps.qs_exp_stride, err) &&
                                kp.push<uint64_t>(db.ffn_up_exps.sc_exp_stride, err) &&
                                kp.push<int32_t>(db.ffn_up_exps.sc_row_stride, err) &&
                                kp.push_ptr(sc_va(sc_.lat_in_off), err) &&
                                kp.push_ptr(sc_va(sc_.topk_ids_off), err) &&
                                kp.push_ptr(sc_va(sc_.moe_act_off), err) &&
                                kp.push<int32_t>(M, err) && kp.push<int32_t>(arch_.top_k, err) &&
                                kp.push<int32_t>(H_exp_ov, err) && kp.push<int32_t>(L_ov, err) &&
                                kp.push<float>(arch_.clamp_scale, err);
                       })) {
            return false;
          }
        }
      }

      // Fused mixer wide_write + FFN wide_read_rms in ONE launch!
      if (db.has_dense_ffn || db.has_moe) {
        if (!emit(k_.wide_write_read_rms, static_cast<uint32_t>(M), 1, 1, 256, 1, 1,
                  [&](catalyst::KernargPacker& kp) {
                    return kp.push_ptr(sc_va(sc_.streams_off), err) &&
                           kp.push_ptr(sc_va(sc_.upd1_off), err) &&
                           kp.push_ptr(0ull, err) &&
                           kp.push_ptr(db.hc_attn_write, err) &&
                           kp.push_ptr(db.hc_attn_mix, err) &&
                           kp.push_ptr(db.hc_ffn_read, err) &&
                           kp.push_ptr(db.ffn_norm, err) &&
                           kp.push_ptr(sc_va(sc_.norm1_f32_off), err) &&
                           kp.push_ptr(sc_va(sc_.x_qs_off), err) &&
                           kp.push_ptr(sc_va(sc_.x_qd_off), err) &&
                           kp.push_ptr(0ull, err) &&
                           kp.push_ptr(0ull, err) && kp.push_ptr(0ull, err) &&
                           kp.push_ptr(0ull, err) && kp.push_ptr(0ull, err) &&
                           kp.push_ptr(0ull, err) && kp.push_ptr(0ull, err) &&
                           kp.push<int32_t>(M, err) && kp.push<int32_t>(D, err) &&
                           kp.push<int32_t>(S, err) && kp.push<float>(arch_.norm_eps, err);
                  })) {
          return false;
        }
        if (use_shortcut_overlap) {
          // Stage 4 overlap: 1-WG wide_write_read_rms hides 100% inside 960-WG moe_w2!
          if (!emit_nb(k_.moe_w2, static_cast<uint32_t>((L_ov + 7) / 8),
                       static_cast<uint32_t>(arch_.top_k), static_cast<uint32_t>(M), 128, 1, 1,
                       [&](catalyst::KernargPacker& kp) {
                         return kp.push_ptr(db.ffn_down_exps.qs_va, err) &&
                                kp.push_ptr(db.ffn_down_exps.sc_va, err) &&
                                kp.push<uint64_t>(db.ffn_down_exps.qs_exp_stride, err) &&
                                kp.push<uint64_t>(db.ffn_down_exps.sc_exp_stride, err) &&
                                kp.push<int32_t>(db.ffn_down_exps.sc_row_stride, err) &&
                                kp.push_ptr(sc_va(sc_.moe_act_off), err) &&
                                kp.push_ptr(sc_va(sc_.topk_ids_off), err) &&
                                kp.push_ptr(sc_va(sc_.topk_w_off), err) &&
                                kp.push_ptr(sc_va(sc_.moe_lat_part_off), err) &&
                                kp.push<int32_t>(M, err) && kp.push<int32_t>(arch_.top_k, err) &&
                                kp.push<int32_t>(L_ov, err) && kp.push<int32_t>(H_exp_ov, err);
                       })) {
            return false;
          }
        }
      } else {
        if (!emit(k_.wide_write, static_cast<uint32_t>((D + 255) / 256), static_cast<uint32_t>(M), 1,
                  256, 1, 1, [&](catalyst::KernargPacker& kp) {
                    return kp.push_ptr(sc_va(sc_.streams_off), err) &&
                           kp.push_ptr(sc_va(sc_.upd1_off), err) &&
                           kp.push_ptr(0ull, err) &&
                           kp.push_ptr(db.hc_attn_write, err) &&
                           kp.push_ptr(db.hc_attn_mix, err) &&
                           kp.push<int32_t>(M, err) && kp.push<int32_t>(D, err) &&
                           kp.push<int32_t>(S, err);
                  })) {
          return false;
        }
      }

      // FFN sublayer (Dense OR Latent Shortcut MXFP4 MoE)
      auto emit_ffn_write_and_next = [&](uint64_t ffn_upd2_va) -> bool {
        if (b + 1 < arch_.n_blocks) {
          const auto& nb = dev_blocks_[static_cast<size_t>(b + 1)];
          const bool nxt_dual = nb.has_moe && nb.has_shortcut_moe && (nb.hc_moe_read != 0);
          next_attn_preloaded = true;
          return emit(k_.wide_write_read_rms, static_cast<uint32_t>(M), 1, 1, 256, 1, 1,
                      [&](catalyst::KernargPacker& kp) {
                        return kp.push_ptr(sc_va(sc_.streams_off), err) &&
                               kp.push_ptr(sc_va(sc_.upd1_off), err) &&
                               kp.push_ptr(ffn_upd2_va, err) &&
                               kp.push_ptr(db.hc_ffn_write, err) &&
                               kp.push_ptr(db.hc_ffn_mix, err) &&
                               kp.push_ptr(nb.hc_attn_read, err) &&
                               kp.push_ptr(nb.attn_norm, err) &&
                               kp.push_ptr(sc_va(sc_.norm1_f32_off), err) &&
                               kp.push_ptr(sc_va(sc_.x_qs_off), err) &&
                               kp.push_ptr(sc_va(sc_.x_qd_off), err) &&
                               kp.push_ptr(0ull, err) &&
                               kp.push_ptr(nxt_dual ? nb.hc_moe_read : 0ull, err) &&
                               kp.push_ptr(nxt_dual ? nb.ffn_pre_exp_norm : 0ull, err) &&
                               kp.push_ptr(nxt_dual ? sc_va(sc_.norm2_f32_off) : 0ull, err) &&
                               kp.push_ptr(nxt_dual ? sc_va(sc_.x2_qs_off) : 0ull, err) &&
                               kp.push_ptr(nxt_dual ? sc_va(sc_.x2_qd_off) : 0ull, err) &&
                               kp.push_ptr(nxt_dual ? x2_bf16_va : 0ull, err) &&
                               kp.push<int32_t>(M, err) && kp.push<int32_t>(D, err) &&
                               kp.push<int32_t>(S, err) && kp.push<float>(arch_.norm_eps, err);
                      });
        }
        if (n_final == M) {
          final_head_preloaded = true;
          return emit(k_.wide_write_read_rms, static_cast<uint32_t>(M), 1, 1, 256, 1, 1,
                      [&](catalyst::KernargPacker& kp) {
                        return kp.push_ptr(sc_va(sc_.streams_off), err) &&
                               kp.push_ptr(sc_va(sc_.upd1_off), err) &&
                               kp.push_ptr(ffn_upd2_va, err) &&
                               kp.push_ptr(db.hc_ffn_write, err) &&
                               kp.push_ptr(db.hc_ffn_mix, err) &&
                               kp.push_ptr(dev_hc_head_read_, err) &&
                               kp.push_ptr(dev_output_norm_, err) &&
                               kp.push_ptr(sc_va(sc_.norm1_f32_off), err) &&
                               kp.push_ptr(sc_va(sc_.x_qs_off), err) &&
                               kp.push_ptr(sc_va(sc_.x_qd_off), err) &&
                               kp.push_ptr(sc_va(sc_.x_bf16_off), err) &&
                               kp.push_ptr(0ull, err) && kp.push_ptr(0ull, err) &&
                               kp.push_ptr(0ull, err) && kp.push_ptr(0ull, err) &&
                               kp.push_ptr(0ull, err) && kp.push_ptr(0ull, err) &&
                               kp.push<int32_t>(M, err) && kp.push<int32_t>(D, err) &&
                               kp.push<int32_t>(S, err) && kp.push<float>(arch_.norm_eps, err);
                      });
        }
        return emit(k_.wide_write, static_cast<uint32_t>((D + 255) / 256), static_cast<uint32_t>(M), 1,
                    256, 1, 1, [&](catalyst::KernargPacker& kp) {
                      return kp.push_ptr(sc_va(sc_.streams_off), err) &&
                             kp.push_ptr(sc_va(sc_.upd1_off), err) &&
                             kp.push_ptr(ffn_upd2_va, err) &&
                             kp.push_ptr(db.hc_ffn_write, err) &&
                             kp.push_ptr(db.hc_ffn_mix, err) &&
                             kp.push<int32_t>(M, err) && kp.push<int32_t>(D, err) &&
                             kp.push<int32_t>(S, err);
                    });
      };

      if (db.has_dense_ffn || db.has_moe) {
        if (db.has_dense_ffn) {
          const int32_t H_ffn = db.ffn_up.rows;
          if (!emit_linear(db.ffn_up, sc_va(sc_.norm1_f32_off), sc_va(sc_.x_qs_off),
                           sc_va(sc_.x_qd_off), sc_va(sc_.x_bf16_off), sc_va(sc_.ffn_h_off), M, 0) ||
              !emit(k_.clamped_relu2, static_cast<uint32_t>(M), 1, 1, 256, 1, 1,
                    [&](catalyst::KernargPacker& kp) {
                      return kp.push_ptr(sc_va(sc_.ffn_h_off), err) &&
                             kp.push_ptr(sc_va(sc_.ffn_h_off), err) &&
                             kp.push_ptr(sc_va(sc_.x_qs_off), err) &&
                             kp.push_ptr(sc_va(sc_.x_qd_off), err) &&
                             kp.push_ptr(0ull, err) &&
                             kp.push<int32_t>(M, err) && kp.push<int32_t>(H_ffn, err) &&
                             kp.push<float>(arch_.clamp_scale, err);
                    }) ||
              !emit_linear(db.ffn_down, sc_va(sc_.ffn_h_off), sc_va(sc_.x_qs_off),
                           sc_va(sc_.x_qd_off), sc_va(sc_.x_bf16_off), sc_va(sc_.upd1_off), M, 0) ||
              !emit_ffn_write_and_next(0ull)) {
            return false;
          }
        } else if (db.has_moe && use_shortcut_overlap) {
          // Stages 5-8 of Shortcut MoE Dual-Stream Co-Schedule:
          // Stage 5: shexp_up (bar) + moe_reduce_rmsnorm -> x2_* (nb)
          // Stage 6: clamped_relu2 -> x_* (bar) + ffn_latent_up(x2_*) -> upd2 (nb)
          // Stage 7: shexp_down(x_*) -> upd1 (bar)
          // Stage 8: wide_write_read_rms(upd1 + upd2) -> next block (bar)
          const int32_t H_sh = db.ffn_up_shexp.rows;
          if (!emit_linear(db.ffn_up_shexp, sc_va(sc_.norm1_f32_off), sc_va(sc_.x_qs_off),
                           sc_va(sc_.x_qd_off), sc_va(sc_.x_bf16_off), sc_va(sc_.ffn_h_off), M, 0, true) ||
              !emit_nb(k_.moe_reduce_rmsnorm, static_cast<uint32_t>(M), 1, 1, 256, 1, 1,
                       [&](catalyst::KernargPacker& kp) {
                         return kp.push_ptr(sc_va(sc_.moe_lat_part_off), err) &&
                                kp.push_ptr(db.ffn_routed_norm, err) &&
                                kp.push_ptr(sc_va(sc_.lat_out_off), err) &&
                                kp.push_ptr(sc_va(sc_.x2_qs_off), err) &&
                                kp.push_ptr(sc_va(sc_.x2_qd_off), err) &&
                                kp.push_ptr(0ull, err) &&
                                kp.push<int32_t>(M, err) && kp.push<int32_t>(arch_.top_k, err) &&
                                kp.push<int32_t>(L_ov, err) && kp.push<float>(arch_.norm_eps, err);
                       }) ||
              !emit(k_.clamped_relu2, static_cast<uint32_t>(M), 1, 1, 256, 1, 1,
                    [&](catalyst::KernargPacker& kp) {
                      return kp.push_ptr(sc_va(sc_.ffn_h_off), err) &&
                             kp.push_ptr(sc_va(sc_.ffn_h_off), err) &&
                             kp.push_ptr(sc_va(sc_.x_qs_off), err) &&
                             kp.push_ptr(sc_va(sc_.x_qd_off), err) &&
                             kp.push_ptr(0ull, err) &&
                             kp.push<int32_t>(M, err) && kp.push<int32_t>(H_sh, err) &&
                             kp.push<float>(arch_.clamp_scale, err);
                    }) ||
              !emit_linear(db.ffn_latent_up, sc_va(sc_.lat_out_off), sc_va(sc_.x2_qs_off),
                           sc_va(sc_.x2_qd_off), sc_va(sc_.x2_bf16_off), sc_va(sc_.upd2_off), M, 0, false) ||
              !emit_linear(db.ffn_down_shexp, sc_va(sc_.ffn_h_off), sc_va(sc_.x_qs_off),
                           sc_va(sc_.x_qd_off), sc_va(sc_.x_bf16_off), sc_va(sc_.upd1_off), M, 0, true) ||
              !emit_ffn_write_and_next(sc_va(sc_.upd2_off))) {
            return false;
          }
        } else if (db.has_moe) {
          // Overlapped Group A: Shared up_proj (bar) + Router (nb) + Latent down_proj (nb)
          const int32_t H_sh = db.ffn_up_shexp.rows;
          const uint64_t r_f32 = dual_shortcut ? sc_va(sc_.norm2_f32_off) : sc_va(sc_.norm1_f32_off);
          const uint64_t r_qs = dual_shortcut ? sc_va(sc_.x2_qs_off) : sc_va(sc_.x_qs_off);
          const uint64_t r_qd = dual_shortcut ? sc_va(sc_.x2_qd_off) : sc_va(sc_.x_qd_off);
          const uint64_t r_bf = dual_shortcut ? sc_va(sc_.x2_bf16_off) : sc_va(sc_.x_bf16_off);
          const int32_t L = arch_.moe_latent_dim;
          const int32_t H_exp = arch_.expert_hidden_dim;
          if (!emit_linear(db.ffn_up_shexp, sc_va(sc_.norm1_f32_off), sc_va(sc_.x_qs_off),
                           sc_va(sc_.x_qd_off), sc_va(sc_.x_bf16_off), sc_va(sc_.ffn_h_off), M, 0, true) ||
              !emit_linear(db.ffn_gate_inp, r_f32, r_qs, r_qd, r_bf, sc_va(sc_.router_logits_off), M, 0, false) ||
              !emit_linear(db.ffn_latent_down, r_f32, r_qs, r_qd, r_bf, sc_va(sc_.lat_in_off), M, 0, false) ||
              // Overlapped Group B: Shared Clamped ReLU^2 (bar) + Router Top-K (nb)
              !emit(k_.clamped_relu2, static_cast<uint32_t>(M), 1, 1, 256, 1, 1,
                    [&](catalyst::KernargPacker& kp) {
                      return kp.push_ptr(sc_va(sc_.ffn_h_off), err) &&
                             kp.push_ptr(sc_va(sc_.ffn_h_off), err) &&
                             kp.push_ptr(sc_va(sc_.x_qs_off), err) &&
                             kp.push_ptr(sc_va(sc_.x_qd_off), err) &&
                             kp.push_ptr(0ull, err) &&
                             kp.push<int32_t>(M, err) && kp.push<int32_t>(H_sh, err) &&
                             kp.push<float>(arch_.clamp_scale, err);
                    }) ||
              !emit_nb(k_.router_topk, static_cast<uint32_t>(M), 1, 1, 256, 1, 1,
                       [&](catalyst::KernargPacker& kp) {
                         return kp.push_ptr(sc_va(sc_.router_logits_off), err) &&
                                kp.push_ptr(db.ffn_exp_probs_b, err) &&
                                kp.push_ptr(sc_va(sc_.topk_ids_off), err) &&
                                kp.push_ptr(sc_va(sc_.topk_w_off), err) &&
                                kp.push<int32_t>(M, err) && kp.push<int32_t>(arch_.n_experts, err) &&
                                kp.push<int32_t>(arch_.top_k, err) &&
                                kp.push<float>(arch_.routed_scale, err) &&
                                kp.push<int32_t>(arch_.router_bias_in_score_space ? 1 : 0, err);
                       }) ||
              // Overlapped Group C: Shared down_proj (bar) + MoE W1 / group_sort (nb)
              !emit_linear(db.ffn_down_shexp, sc_va(sc_.ffn_h_off), sc_va(sc_.x_qs_off),
                           sc_va(sc_.x_qd_off), sc_va(sc_.x_bf16_off), sc_va(sc_.upd1_off), M, 0, true)) {
            return false;
          }
          if (M >= 8) {
            // Prefill path: High-Occupancy 64-row/WG Hardware WMMA Expert-Grouped SOA MXFP4 MoE!
            if (!emit_nb(k_.moe_group_sort, 1, 1, 1, 256, 1, 1, [&](catalyst::KernargPacker& kp) {
                  return kp.push_ptr(sc_va(sc_.topk_ids_off), err) &&
                         kp.push_ptr(sc_va(sc_.topk_w_off), err) &&
                         kp.push_ptr(sc_va(sc_.moe_goff_off), err) &&
                         kp.push_ptr(sc_va(sc_.moe_gm_off), err) &&
                         kp.push_ptr(sc_va(sc_.moe_gslot_off), err) &&
                         kp.push_ptr(sc_va(sc_.moe_gw_off), err) &&
                         kp.push<int32_t>(M, err) && kp.push<int32_t>(arch_.n_experts, err) &&
                         kp.push<int32_t>(arch_.top_k, err);
                }) ||
                !emit(k_.moe_w1_grouped, static_cast<uint32_t>((H_exp + 63) / 64),
                      static_cast<uint32_t>(arch_.n_experts), 1, 128, 1, 1,
                      [&](catalyst::KernargPacker& kp) {
                        return kp.push_ptr(db.ffn_up_exps.qs_va, err) &&
                               kp.push_ptr(db.ffn_up_exps.sc_va, err) &&
                               kp.push<uint64_t>(db.ffn_up_exps.qs_exp_stride, err) &&
                               kp.push<uint64_t>(db.ffn_up_exps.sc_exp_stride, err) &&
                               kp.push<int32_t>(db.ffn_up_exps.sc_row_stride, err) &&
                               kp.push_ptr(sc_va(sc_.lat_in_off), err) &&
                               kp.push_ptr(sc_va(sc_.moe_goff_off), err) &&
                               kp.push_ptr(sc_va(sc_.moe_gm_off), err) &&
                               kp.push_ptr(sc_va(sc_.moe_gslot_off), err) &&
                               kp.push_ptr(sc_va(sc_.moe_act_off), err) &&
                               kp.push<int32_t>(arch_.top_k, err) &&
                               kp.push<int32_t>(H_exp, err) && kp.push<int32_t>(L, err) &&
                               kp.push<float>(arch_.clamp_scale, err);
                      }) ||
                !emit(k_.moe_w2_grouped, static_cast<uint32_t>((L + 63) / 64),
                      static_cast<uint32_t>(arch_.n_experts), 1, 128, 1, 1,
                      [&](catalyst::KernargPacker& kp) {
                        return kp.push_ptr(db.ffn_down_exps.qs_va, err) &&
                               kp.push_ptr(db.ffn_down_exps.sc_va, err) &&
                               kp.push<uint64_t>(db.ffn_down_exps.qs_exp_stride, err) &&
                               kp.push<uint64_t>(db.ffn_down_exps.sc_exp_stride, err) &&
                               kp.push<int32_t>(db.ffn_down_exps.sc_row_stride, err) &&
                               kp.push_ptr(sc_va(sc_.moe_act_off), err) &&
                               kp.push_ptr(sc_va(sc_.moe_goff_off), err) &&
                               kp.push_ptr(sc_va(sc_.moe_gm_off), err) &&
                               kp.push_ptr(sc_va(sc_.moe_gslot_off), err) &&
                               kp.push_ptr(sc_va(sc_.moe_gw_off), err) &&
                               kp.push_ptr(sc_va(sc_.moe_lat_part_off), err) &&
                               kp.push<int32_t>(arch_.top_k, err) &&
                               kp.push<int32_t>(L, err) && kp.push<int32_t>(H_exp, err);
                      })) {
              return false;
            }
          } else {
            // Decode path: High-Occupancy 32-row/WG W1 (-> pre-paired FP16) + 64-bit Staggered W2!
            if (!emit_nb(k_.moe_w1, static_cast<uint32_t>((H_exp + 31) / 32),
                         static_cast<uint32_t>(arch_.top_k), static_cast<uint32_t>(M), 128, 1, 1,
                         [&](catalyst::KernargPacker& kp) {
                           return kp.push_ptr(db.ffn_up_exps.qs_va, err) &&
                                  kp.push_ptr(db.ffn_up_exps.sc_va, err) &&
                                  kp.push<uint64_t>(db.ffn_up_exps.qs_exp_stride, err) &&
                                  kp.push<uint64_t>(db.ffn_up_exps.sc_exp_stride, err) &&
                                  kp.push<int32_t>(db.ffn_up_exps.sc_row_stride, err) &&
                                  kp.push_ptr(sc_va(sc_.lat_in_off), err) &&
                                  kp.push_ptr(sc_va(sc_.topk_ids_off), err) &&
                                  kp.push_ptr(sc_va(sc_.moe_act_off), err) &&
                                  kp.push<int32_t>(M, err) && kp.push<int32_t>(arch_.top_k, err) &&
                                  kp.push<int32_t>(H_exp, err) && kp.push<int32_t>(L, err) &&
                                  kp.push<float>(arch_.clamp_scale, err);
                         }) ||
                !emit(k_.moe_w2, static_cast<uint32_t>((L + 7) / 8),
                      static_cast<uint32_t>(arch_.top_k), static_cast<uint32_t>(M),
                      128, 1, 1, [&](catalyst::KernargPacker& kp) {
                        return kp.push_ptr(db.ffn_down_exps.qs_va, err) &&
                               kp.push_ptr(db.ffn_down_exps.sc_va, err) &&
                               kp.push<uint64_t>(db.ffn_down_exps.qs_exp_stride, err) &&
                               kp.push<uint64_t>(db.ffn_down_exps.sc_exp_stride, err) &&
                               kp.push<int32_t>(db.ffn_down_exps.sc_row_stride, err) &&
                               kp.push_ptr(sc_va(sc_.moe_act_off), err) &&
                               kp.push_ptr(sc_va(sc_.topk_ids_off), err) &&
                               kp.push_ptr(sc_va(sc_.topk_w_off), err) &&
                               kp.push_ptr(sc_va(sc_.moe_lat_part_off), err) &&
                               kp.push<int32_t>(M, err) && kp.push<int32_t>(arch_.top_k, err) &&
                               kp.push<int32_t>(L, err) && kp.push<int32_t>(H_exp, err);
                      })) {
              return false;
            }
          }
          // Fused MoE Top-K Reduce + Post-Expert Latent RMSNorm + Q8_1 -> up_proj (768 -> 3072) -> upd2
          if (!emit(k_.moe_reduce_rmsnorm, static_cast<uint32_t>(M), 1, 1, 256, 1, 1,
                    [&](catalyst::KernargPacker& kp) {
                      return kp.push_ptr(sc_va(sc_.moe_lat_part_off), err) &&
                             kp.push_ptr(db.ffn_routed_norm, err) &&
                             kp.push_ptr(sc_va(sc_.lat_out_off), err) &&
                             kp.push_ptr(sc_va(sc_.x_qs_off), err) &&
                             kp.push_ptr(sc_va(sc_.x_qd_off), err) &&
                             kp.push_ptr(0ull, err) &&
                             kp.push<int32_t>(M, err) && kp.push<int32_t>(arch_.top_k, err) &&
                             kp.push<int32_t>(L, err) && kp.push<float>(arch_.norm_eps, err);
                    }) ||
              !emit_linear(db.ffn_latent_up, sc_va(sc_.lat_out_off), sc_va(sc_.x_qs_off),
                           sc_va(sc_.x_qd_off), sc_va(sc_.x_bf16_off), sc_va(sc_.upd2_off), M, 0) ||
              !emit_ffn_write_and_next(sc_va(sc_.upd2_off))) {
            return false;
          }
        }
      }
    }

    // 3. Final wide-residual readout + output_norm (already done when fused with block 39!)
    const int32_t row_start = M - n_final;
    const uint64_t final_streams_va =
        sc_va(sc_.streams_off) + static_cast<size_t>(row_start) * S * D * sizeof(float);
    if (!final_head_preloaded) {
      if (!emit(k_.wide_read_rms, static_cast<uint32_t>(n_final), 1, 1, 256, 1, 1,
                [&](catalyst::KernargPacker& kp) {
                  return kp.push_ptr(final_streams_va, err) &&
                         kp.push_ptr(dev_hc_head_read_, err) &&
                         kp.push_ptr(dev_output_norm_, err) &&
                         kp.push_ptr(sc_va(sc_.norm1_f32_off), err) &&
                         kp.push_ptr(sc_va(sc_.x_qs_off), err) &&
                         kp.push_ptr(sc_va(sc_.x_qd_off), err) &&
                         kp.push_ptr(sc_va(sc_.x_bf16_off), err) &&
                         kp.push_ptr(0ull, err) && kp.push_ptr(0ull, err) &&
                         kp.push_ptr(0ull, err) && kp.push_ptr(0ull, err) &&
                         kp.push_ptr(0ull, err) && kp.push_ptr(0ull, err) &&
                         kp.push<int32_t>(n_final, err) && kp.push<int32_t>(D, err) &&
                         kp.push<int32_t>(S, err) && kp.push<float>(arch_.norm_eps, err);
                })) {
        return false;
      }
    }

    if (n_logit_rows > 0) {
      const int32_t logit_row_off = n_final - n_logit_rows;
      const uint64_t ln_f32 = sc_va(sc_.norm1_f32_off) + static_cast<size_t>(logit_row_off) * D * sizeof(float);
      const uint64_t ln_qs  = sc_va(sc_.x_qs_off) + static_cast<size_t>(logit_row_off) * D;
      const uint64_t ln_qd  = sc_va(sc_.x_qd_off) + static_cast<size_t>(logit_row_off) * (D / 32) * sizeof(float);
      const uint64_t ln_bf  = sc_va(sc_.x_bf16_off) + static_cast<size_t>(logit_row_off) * D * sizeof(uint16_t);
      if (!emit_linear(dev_output_w_, ln_f32, ln_qs, ln_qd, ln_bf, logits_buf_.va, n_logit_rows, 0) ||
          !emit(k_.argmax_f32, static_cast<uint32_t>(n_logit_rows), 1, 1, 256, 1, 1,
                [&](catalyst::KernargPacker& kp) {
                  return kp.push_ptr(logits_buf_.va, err) &&
                         kp.push_ptr(sc_va(sc_.argmax_off), err) &&
                         kp.push<int32_t>(n_logit_rows, err) &&
                         kp.push<int32_t>(arch_.vocab_size, err);
                })) {
        return false;
      }
    }

    if (!flush_burst()) return false;
    std::atomic_thread_fence(std::memory_order_acquire);

    // Save post-output_norm hidden states for MTP (per-slot on multi-slot batch!)
    const float* final_h_ptr = reinterpret_cast<const float*>(scratch_buf_.cpu_bytes() + sc_.norm1_f32_off);
    if (is_multi) {
      out_argmax.resize(static_cast<size_t>(M));
      std::memcpy(out_argmax.data(), scratch_buf_.cpu_bytes() + sc_.argmax_off,
                  static_cast<size_t>(M) * sizeof(int32_t));
      if (out_all_logits) out_all_logits->resize(static_cast<size_t>(M));
      for (int32_t i = 0; i < M; ++i) {
        auto& ms = slots_[static_cast<size_t>(multi_slots[static_cast<size_t>(i)])];
        std::memcpy(ms.trunk_last_h.data(),
                    final_h_ptr + static_cast<size_t>(i) * D,
                    static_cast<size_t>(D) * sizeof(float));
        if (out_all_logits) {
          auto& dst = (*out_all_logits)[static_cast<size_t>(i)];
          dst.resize(static_cast<size_t>(arch_.vocab_size));
          const float* row = static_cast<const float*>(logits_buf_.cpu_ptr) +
                             static_cast<size_t>(i) * arch_.vocab_size;
          std::memcpy(dst.data(), row, static_cast<size_t>(arch_.vocab_size) * sizeof(float));
        }
        ms.cur_pos += 1;
        ms.mtp_pos = std::max(0, ms.cur_pos - 1);
      }
      return true;
    }
    if (out_all_h) {
      out_all_h->insert(out_all_h->end(), final_h_ptr, final_h_ptr + static_cast<size_t>(M) * D);
    }
    std::memcpy(sl.trunk_last_h.data(),
                final_h_ptr + static_cast<size_t>(n_final - 1) * D,
                static_cast<size_t>(D) * sizeof(float));

    out_argmax.resize(static_cast<size_t>(n_logit_rows));
    if (n_logit_rows > 0) {
      std::memcpy(out_argmax.data(), scratch_buf_.cpu_bytes() + sc_.argmax_off,
                  static_cast<size_t>(n_logit_rows) * sizeof(int32_t));
      if (out_last_logits) {
        out_last_logits->resize(static_cast<size_t>(arch_.vocab_size));
        const float* last_row = static_cast<const float*>(logits_buf_.cpu_ptr) +
                                static_cast<size_t>(n_logit_rows - 1) * arch_.vocab_size;
        std::memcpy(out_last_logits->data(), last_row,
                    static_cast<size_t>(arch_.vocab_size) * sizeof(float));
      }
    }
    sl.cur_pos += M;
    return true;
  }

  // Built-in MTP (blk.40) single-token step: single-stream SparseMQA + Shortcut Latent MXFP4 MoE
  bool forward_mtp_one(
      int32_t tok_id, int32_t m_pos, bool from_trunk_h, int32_t& out_tok, std::string& err) {
    return forward_mtp_one_impl(tok_id, m_pos, from_trunk_h, nullptr, /*compute_logits=*/true, out_tok, err);
  }

  bool forward_mtp_one_ext(
      int32_t tok_id, int32_t m_pos, const float* ext_h, bool compute_logits, int32_t& out_tok, std::string& err) {
    return forward_mtp_one_impl(tok_id, m_pos, false, ext_h, compute_logits, out_tok, err);
  }

  bool forward_mtp_one_impl(
      int32_t tok_id, int32_t m_pos, bool from_trunk_h, const float* ext_h,
      bool compute_logits, int32_t& out_tok, std::string& err) {
    auto& sl = slots_[static_cast<size_t>(active_slot_)];
    if (!ensure_slot_gdp_backed(sl, err)) return false;
    if (!ensure_dsa_kv_backed(sl, m_pos + 1, err)) return false;
    const auto& db = dev_blocks_[static_cast<size_t>(arch_.n_blocks)];
    const int32_t D = arch_.dim;
    const int32_t L = arch_.moe_latent_dim;
    const int32_t H_exp = arch_.expert_hidden_dim;
    const int32_t H_sh = db.ffn_up_shexp.rows;

    *reinterpret_cast<int32_t*>(scratch_buf_.cpu_bytes() + sc_.tok_off) = tok_id;
    if (ext_h) {
      std::memcpy(scratch_buf_.cpu_bytes() + sc_.mtp_last_h_off, ext_h, static_cast<size_t>(D) * sizeof(float));
    } else if (from_trunk_h) {
      std::memcpy(scratch_buf_.cpu_bytes() + sc_.trunk_last_h_off, sl.trunk_last_h.data(), static_cast<size_t>(D) * sizeof(float));
    } else {
      std::memcpy(scratch_buf_.cpu_bytes() + sc_.mtp_last_h_off, sl.mtp_last_h.data(), static_cast<size_t>(D) * sizeof(float));
    }
    std::atomic_thread_fence(std::memory_order_release);

    const int32_t win_start = std::max<int32_t>(sl.mtp_valid_start, m_pos + 1 - arch_.dsa_topk);
    const int32_t rel_mpos = m_pos - win_start;
    const int32_t mtp_slot = from_trunk_h ? 1 : 0;
    const bool can_bake_mtp = (ext_h == nullptr && compute_logits && win_start == 0 && m_pos < arch_.dsa_topk);
    if (can_bake_mtp && sl.baked_mtp_plans[mtp_slot].valid) {
      auto& bp = sl.baked_mtp_plans[mtp_slot];
      uint8_t* bk = bp.ka_buf.cpu_bytes();
      for (size_t off : bp.pos0_patch_offs) {
        std::memcpy(bk + off, &m_pos, sizeof(int32_t));
      }
      std::atomic_thread_fence(std::memory_order_release);
      if (!kfd_->submit_raw_burst(bp.pkts, /*wait_completion=*/true, err)) return false;
      std::atomic_thread_fence(std::memory_order_acquire);
      std::memcpy(sl.mtp_last_h.data(), scratch_buf_.cpu_bytes() + sc_.mtp_last_h_off, static_cast<size_t>(D) * sizeof(float));
      out_tok = *reinterpret_cast<const int32_t*>(scratch_buf_.cpu_bytes() + sc_.argmax_off);
      return true;
    }

    const bool rec_mtp = can_bake_mtp && !sl.baked_mtp_plans[mtp_slot].valid;
    if (rec_mtp) {
      if (!sl.baked_mtp_plans[mtp_slot].ka_buf.cpu_ptr) {
        if (!kfd_->alloc_coherent_uma(65536u, 4096u, sl.baked_mtp_plans[mtp_slot].ka_buf, err)) {
          return false;
        }
      }
      sl.baked_mtp_plans[mtp_slot].pkts.clear();
      sl.baked_mtp_plans[mtp_slot].pos0_patch_offs.clear();
    }

    uint8_t* ka_host = rec_mtp ? sl.baked_mtp_plans[mtp_slot].ka_buf.cpu_bytes() : kernarg_buf_.cpu_bytes();
    const uint64_t ka_va = rec_mtp ? sl.baked_mtp_plans[mtp_slot].ka_buf.va : kernarg_buf_.va;
    size_t ka_off = 0;
    size_t last_mtp_ka_off = 0;
    const auto hctx = kfd_->hidden_kernarg_context();
    auto sc_va = [&](size_t off) -> uint64_t { return scratch_buf_.va + off; };
    std::vector<catalyst::AqlKernelDispatchPacket> pkts;
    pkts.reserve(64);

    auto emit_impl = [&](const catalyst::AqlKernelInfo* ki,
                         uint32_t gx, uint32_t gy, uint32_t gz,
                         uint16_t bx, uint16_t by, uint16_t bz,
                         bool barrier,
                         auto&& pack_fn) -> bool {
      const size_t align = std::max<size_t>(16u, ki->kernarg_segment_align);
      ka_off = align_up(ka_off, align);
      last_mtp_ka_off = ka_off;
      catalyst::KernargPacker kp(*ki, std::span<uint8_t>(ka_host + ka_off, ki->kernarg_segment_size));
      if (!pack_fn(kp)) return false;
      if (!kp.finalize(gx, gy, gz, bx, by, bz, err, hctx)) return false;
      catalyst::AqlKernelDispatchPacket pkt{};
      if (!kfd_->make_dispatch_packet(hsaco_, *ki, ka_va + ka_off, gx, gy, gz, bx, by, bz, pkt, err)) {
        return false;
      }
      (void)barrier;
      pkts.push_back(pkt);
      ka_off += ki->kernarg_segment_size;
      return true;
    };
    auto record_mpos_patch = [&](const catalyst::AqlKernelInfo* ki, size_t arg_idx) {
      if (rec_mtp) {
        sl.baked_mtp_plans[mtp_slot].pos0_patch_offs.push_back(
            last_mtp_ka_off + static_cast<size_t>(ki->explicit_args[arg_idx].offset));
      }
    };
    auto emit = [&](const catalyst::AqlKernelInfo* ki,
                    uint32_t gx, uint32_t gy, uint32_t gz,
                    uint16_t bx, uint16_t by, uint16_t bz,
                    auto&& pack_fn) -> bool {
      return emit_impl(ki, gx, gy, gz, bx, by, bz, true, pack_fn);
    };
    auto emit_nb = [&](const catalyst::AqlKernelInfo* ki,
                       uint32_t gx, uint32_t gy, uint32_t gz,
                       uint16_t bx, uint16_t by, uint16_t bz,
                       auto&& pack_fn) -> bool {
      return emit_impl(ki, gx, gy, gz, bx, by, bz, false, pack_fn);
    };

    auto emit_quant = [&](uint64_t x_va, uint64_t qs_va, uint64_t qd_va, uint64_t bf_va, int32_t K) -> bool {
      return emit(k_.quant_x, 1, 1, 1, 256, 1, 1, [&](catalyst::KernargPacker& kp) {
        return kp.push_ptr(x_va, err) && kp.push_ptr(qs_va, err) &&
               kp.push_ptr(qd_va, err) && kp.push_ptr(bf_va, err) &&
               kp.push<int32_t>(1, err) && kp.push<int32_t>(K, err);
      });
    };

    auto emit_lin1 = [&](const DevMatrix& mat, uint64_t xf, uint64_t xq, uint64_t xd, uint64_t y,
                         int32_t add_r, bool barrier = true) -> bool {
      if (mat.kind == MatKind::Q8Soa) {
        return emit_impl(k_.q8_gemv_m1, static_cast<uint32_t>((mat.rows + 7) / 8), 1, 1, 128, 1, 1, barrier,
                         [&](catalyst::KernargPacker& kp) {
                           return kp.push_ptr(mat.va, err) && kp.push_ptr(mat.sc_va, err) &&
                                  kp.push<int32_t>(mat.sc_stride, err) && kp.push_ptr(0ull, err) &&
                                  kp.push_ptr(xq, err) && kp.push_ptr(xd, err) &&
                                  kp.push_ptr(y, err) && kp.push<int32_t>(mat.rows, err) &&
                                  kp.push<int32_t>(mat.cols, err) && kp.push<int32_t>(add_r, err);
                         });
      }
      if (mat.kind == MatKind::BF16) {
        return emit_impl(k_.bf16_gemv_m1, static_cast<uint32_t>((mat.rows + 7) / 8), 1, 1, 128, 1, 1, barrier,
                         [&](catalyst::KernargPacker& kp) {
                           return kp.push_ptr(mat.va, err) && kp.push_ptr(0ull, err) &&
                                  kp.push_ptr(xf, err) && kp.push_ptr(y, err) &&
                                  kp.push<int32_t>(mat.rows, err) && kp.push<int32_t>(mat.cols, err) &&
                                  kp.push<int32_t>(add_r, err);
                         });
      }
      if (mat.kind == MatKind::F32 && mat.bf16_va != 0) {
        return emit_impl(k_.bf16_gemv_m4, static_cast<uint32_t>((mat.rows + 7) / 8), 1, 1, 128, 1, 1, barrier,
                         [&](catalyst::KernargPacker& kp) {
                           return kp.push_ptr(mat.bf16_va, err) && kp.push_ptr(xf, err) &&
                                  kp.push_ptr(y, err) && kp.push<int32_t>(1, err) &&
                                  kp.push<int32_t>(mat.rows, err) && kp.push<int32_t>(mat.cols, err) &&
                                  kp.push<int32_t>(add_r, err);
                         });
      }
      const int32_t wf = (mat.kind == MatKind::F32) ? 0 : 1;
      return emit_impl(k_.dense_gemv_any, static_cast<uint32_t>((mat.rows + 7) / 8), 1, 1, 128, 1, 1, barrier,
                       [&](catalyst::KernargPacker& kp) {
                         return kp.push_ptr(mat.va, err) && kp.push_ptr(xf, err) &&
                                kp.push_ptr(y, err) && kp.push<int32_t>(1, err) &&
                                kp.push<int32_t>(mat.rows, err) && kp.push<int32_t>(mat.cols, err) &&
                                kp.push<int32_t>(wf, err) && kp.push<int32_t>(add_r, err);
                       });
    };

    const uint64_t h_in_va = from_trunk_h ? sc_va(sc_.trunk_last_h_off) : sc_va(sc_.mtp_last_h_off);
    const uint64_t k_cache_va = sl.dsa_k_buf.va + static_cast<size_t>(db.dsa_idx) * dsa_kv_layer_bytes_;
    const uint64_t v_cache_va = sl.dsa_v_buf.va + static_cast<size_t>(db.dsa_idx) * dsa_kv_layer_bytes_;
    const uint64_t k_win_va = k_cache_va + static_cast<size_t>(win_start) * static_cast<size_t>(arch_.head_dim) * sizeof(uint16_t);
    const uint64_t v_win_va = v_cache_va + static_cast<size_t>(win_start) * static_cast<size_t>(arch_.head_dim) * sizeof(uint16_t);

    // 1. Embed tok_id (1 stream -> upd1_off), concat RMSNorm(emb, enorm) + RMSNorm(h, hnorm) -> eh_proj -> mtp_res_off
    if (!emit(k_.embed_streams, 1, 1, 1, 256, 1, 1, [&](catalyst::KernargPacker& kp) {
          return kp.push_ptr(dev_token_embd_, err) && kp.push_ptr(sc_va(sc_.tok_off), err) &&
                 kp.push_ptr(sc_va(sc_.upd1_off), err) && kp.push<int32_t>(1, err) &&
                 kp.push<int32_t>(D, err) && kp.push<int32_t>(1, err) && kp.push<int32_t>(embed_fmt_, err);
        }) ||
        !emit(k_.mtp_concat_norm, 1, 1, 1, 256, 1, 1, [&](catalyst::KernargPacker& kp) {
          return kp.push_ptr(sc_va(sc_.upd1_off), err) && kp.push_ptr(h_in_va, err) &&
                 kp.push_ptr(db.nextn_enorm, err) && kp.push_ptr(db.nextn_hnorm, err) &&
                 kp.push_ptr(sc_va(sc_.mtp_cat_off), err) && kp.push_ptr(sc_va(sc_.x_qs_off), err) &&
                 kp.push_ptr(sc_va(sc_.x_qd_off), err) && kp.push_ptr(sc_va(sc_.x_bf16_off), err) &&
                 kp.push<int32_t>(1, err) && kp.push<int32_t>(D, err) && kp.push<float>(arch_.norm_eps, err);
        }) ||
        !emit_lin1(db.nextn_eh_proj, sc_va(sc_.mtp_cat_off), sc_va(sc_.x_qs_off),
                   sc_va(sc_.x_qd_off), sc_va(sc_.mtp_res_off), 0) ||
        // 2. Pre-attn RMSNorm + optional shortcut_norm on mtp_res_off
        !emit(k_.rms_norm, 1, 1, 1, 256, 1, 1, [&](catalyst::KernargPacker& kp) {
          return kp.push_ptr(sc_va(sc_.mtp_res_off), err) && kp.push_ptr(0ull, err) &&
                 kp.push_ptr(0ull, err) && kp.push_ptr(db.attn_norm, err) &&
                 kp.push_ptr(sc_va(sc_.norm1_f32_off), err) && kp.push_ptr(sc_va(sc_.x_qs_off), err) &&
                 kp.push_ptr(sc_va(sc_.x_qd_off), err) && kp.push_ptr(sc_va(sc_.x_bf16_off), err) &&
                 kp.push<int32_t>(1, err) && kp.push<int32_t>(D, err) && kp.push<float>(arch_.norm_eps, err);
        })) {
      return false;
    }

    if (db.has_shortcut_moe) {
      if (!emit(k_.rms_norm, 1, 1, 1, 256, 1, 1, [&](catalyst::KernargPacker& kp) {
            return kp.push_ptr(sc_va(sc_.mtp_res_off), err) && kp.push_ptr(0ull, err) &&
                   kp.push_ptr(0ull, err) && kp.push_ptr(db.ffn_pre_exp_norm, err) &&
                   kp.push_ptr(sc_va(sc_.norm2_f32_off), err) && kp.push_ptr(sc_va(sc_.x2_qs_off), err) &&
                   kp.push_ptr(sc_va(sc_.x2_qd_off), err) && kp.push_ptr(sc_va(sc_.x2_bf16_off), err) &&
                   kp.push<int32_t>(1, err) && kp.push<int32_t>(D, err) && kp.push<float>(arch_.norm_eps, err);
          })) {
        return false;
      }
    }

    // 3. MQA-256 Attention (fused 3-way Q/K/V GEMV!)
    const int32_t qdim = arch_.n_heads * arch_.head_dim;
    const bool mtp_qkv_fused =
        (db.attn_q.kind == MatKind::Q8Soa && db.attn_k.kind == MatKind::Q8Soa &&
         db.attn_v.kind == MatKind::Q8Soa && db.attn_q.sc_stride == db.attn_k.sc_stride &&
         db.attn_q.sc_stride == db.attn_v.sc_stride && db.attn_q.cols == db.attn_k.cols &&
         db.attn_q.cols == db.attn_v.cols && ((db.attn_q.rows | db.attn_k.rows | db.attn_v.rows) & 1) == 0);
    if (mtp_qkv_fused) {
      const int32_t tot_qkv = db.attn_q.rows + db.attn_k.rows + db.attn_v.rows;
      if (!emit(k_.q8_multi_proj_m1, static_cast<uint32_t>((tot_qkv + 7) / 8), 1, 1, 128, 1, 1,
                [&](catalyst::KernargPacker& kp) {
                  return kp.push_ptr(db.attn_q.va, err) && kp.push_ptr(db.attn_q.sc_va, err) && kp.push_ptr(sc_va(sc_.q_off), err) && kp.push<int32_t>(db.attn_q.rows, err) &&
                         kp.push_ptr(db.attn_k.va, err) && kp.push_ptr(db.attn_k.sc_va, err) && kp.push_ptr(sc_va(sc_.k_off), err) && kp.push<int32_t>(db.attn_k.rows, err) &&
                         kp.push_ptr(db.attn_v.va, err) && kp.push_ptr(db.attn_v.sc_va, err) && kp.push_ptr(sc_va(sc_.v_off), err) && kp.push<int32_t>(db.attn_v.rows, err) &&
                         kp.push_ptr(0ull, err) && kp.push_ptr(0ull, err) && kp.push_ptr(0ull, err) && kp.push<int32_t>(0, err) &&
                         kp.push_ptr(0ull, err) && kp.push_ptr(0ull, err) && kp.push_ptr(0ull, err) && kp.push<int32_t>(0, err) &&
                         kp.push_ptr(0ull, err) && kp.push_ptr(0ull, err) && kp.push_ptr(0ull, err) && kp.push<int32_t>(0, err) &&
                         kp.push<int32_t>(db.attn_q.sc_stride, err) && kp.push_ptr(sc_va(sc_.x_qs_off), err) &&
                         kp.push_ptr(sc_va(sc_.x_qd_off), err) && kp.push<int32_t>(db.attn_q.cols, err);
                })) {
        return false;
      }
    } else if (!emit_lin1(db.attn_q, sc_va(sc_.norm1_f32_off), sc_va(sc_.x_qs_off), sc_va(sc_.x_qd_off), sc_va(sc_.q_off), 0, true) ||
               !emit_lin1(db.attn_k, sc_va(sc_.norm1_f32_off), sc_va(sc_.x_qs_off), sc_va(sc_.x_qd_off), sc_va(sc_.k_off), 0, false) ||
               !emit_lin1(db.attn_v, sc_va(sc_.norm1_f32_off), sc_va(sc_.x_qs_off), sc_va(sc_.x_qd_off), sc_va(sc_.v_off), 0, false)) {
      return false;
    }
    if (!emit(k_.mqa_kv_write, 1, 1, 1, 256, 1, 1, [&](catalyst::KernargPacker& kp) {
          return kp.push_ptr(sc_va(sc_.k_off), err) && kp.push_ptr(sc_va(sc_.v_off), err) &&
                 kp.push_ptr(k_cache_va, err) && kp.push_ptr(v_cache_va, err) &&
                 kp.push<int32_t>(m_pos, err) && kp.push<int32_t>(1, err);
        })) {
      return false;
    }
    record_mpos_patch(k_.mqa_kv_write, 4);
    if (arch_.head_dim == 256 && arch_.n_heads <= 16) {
      if (!emit(k_.mqa_wmma, 1, 1, 1, 128, 1, 1,
                [&](catalyst::KernargPacker& kp) {
                  return kp.push_ptr(sc_va(sc_.q_off), err) && kp.push_ptr(k_win_va, err) &&
                         kp.push_ptr(v_win_va, err) && kp.push_ptr(0ull, err) &&
                         kp.push_ptr(sc_va(sc_.attn_out_off), err) &&
                         kp.push<int32_t>(1, err) && kp.push<int32_t>(arch_.n_heads, err) &&
                         kp.push<int32_t>(rel_mpos, err) && kp.push<int32_t>(arch_.dsa_topk, err);
                })) {
        return false;
      }
      record_mpos_patch(k_.mqa_wmma, 7);
    } else {
      if (!emit(k_.mqa_attn, static_cast<uint32_t>(arch_.n_heads), 1, 1, 256, 1, 1,
                [&](catalyst::KernargPacker& kp) {
                  return kp.push_ptr(sc_va(sc_.q_off), err) && kp.push_ptr(k_win_va, err) &&
                         kp.push_ptr(v_win_va, err) && kp.push_ptr(0ull, err) &&
                         kp.push_ptr(sc_va(sc_.attn_out_off), err) &&
                         kp.push<int32_t>(1, err) && kp.push<int32_t>(arch_.n_heads, err) &&
                         kp.push<int32_t>(rel_mpos, err) && kp.push<int32_t>(arch_.dsa_topk, err);
                })) {
        return false;
      }
      record_mpos_patch(k_.mqa_attn, 7);
    }
    if (!emit_quant(sc_va(sc_.attn_out_off), sc_va(sc_.x_qs_off), sc_va(sc_.x_qd_off), sc_va(sc_.x_bf16_off), qdim) ||
        !emit_lin1(db.attn_out, sc_va(sc_.attn_out_off), sc_va(sc_.x_qs_off), sc_va(sc_.x_qd_off), sc_va(sc_.upd1_off), 0) ||
        // Residual add + post-attn RMSNorm -> norm1
        !emit(k_.rms_norm, 1, 1, 1, 256, 1, 1, [&](catalyst::KernargPacker& kp) {
          return kp.push_ptr(sc_va(sc_.mtp_res_off), err) && kp.push_ptr(sc_va(sc_.upd1_off), err) &&
                 kp.push_ptr(sc_va(sc_.mtp_res_off), err) && kp.push_ptr(db.ffn_norm, err) &&
                 kp.push_ptr(sc_va(sc_.norm1_f32_off), err) && kp.push_ptr(sc_va(sc_.x_qs_off), err) &&
                 kp.push_ptr(sc_va(sc_.x_qd_off), err) && kp.push_ptr(sc_va(sc_.x_bf16_off), err) &&
                 kp.push<int32_t>(1, err) && kp.push<int32_t>(D, err) && kp.push<float>(arch_.norm_eps, err);
        })) {
      return false;
    }

    // 4. Shared + Routed Latent MXFP4 MoE (overlapped!)
    const uint64_t r_f32 = db.has_shortcut_moe ? sc_va(sc_.norm2_f32_off) : sc_va(sc_.norm1_f32_off);
    const uint64_t r_qs = db.has_shortcut_moe ? sc_va(sc_.x2_qs_off) : sc_va(sc_.x_qs_off);
    const uint64_t r_qd = db.has_shortcut_moe ? sc_va(sc_.x2_qd_off) : sc_va(sc_.x_qd_off);
    if (!emit_lin1(db.ffn_up_shexp, sc_va(sc_.norm1_f32_off), sc_va(sc_.x_qs_off), sc_va(sc_.x_qd_off), sc_va(sc_.ffn_h_off), 0, true) ||
        !emit_lin1(db.ffn_gate_inp, r_f32, r_qs, r_qd, sc_va(sc_.router_logits_off), 0, false) ||
        !emit_lin1(db.ffn_latent_down, r_f32, r_qs, r_qd, sc_va(sc_.lat_in_off), 0, false) ||
        !emit(k_.clamped_relu2, 1, 1, 1, 256, 1, 1, [&](catalyst::KernargPacker& kp) {
          return kp.push_ptr(sc_va(sc_.ffn_h_off), err) && kp.push_ptr(sc_va(sc_.ffn_h_off), err) &&
                 kp.push_ptr(sc_va(sc_.x_qs_off), err) && kp.push_ptr(sc_va(sc_.x_qd_off), err) &&
                 kp.push_ptr(sc_va(sc_.x_bf16_off), err) && kp.push<int32_t>(1, err) &&
                 kp.push<int32_t>(H_sh, err) && kp.push<float>(arch_.clamp_scale, err);
        }) ||
        !emit_nb(k_.router_topk, 1, 1, 1, 256, 1, 1, [&](catalyst::KernargPacker& kp) {
          return kp.push_ptr(sc_va(sc_.router_logits_off), err) && kp.push_ptr(db.ffn_exp_probs_b, err) &&
                 kp.push_ptr(sc_va(sc_.topk_ids_off), err) && kp.push_ptr(sc_va(sc_.topk_w_off), err) &&
                 kp.push<int32_t>(1, err) && kp.push<int32_t>(arch_.n_experts, err) &&
                 kp.push<int32_t>(arch_.top_k, err) && kp.push<float>(arch_.routed_scale, err) &&
                 kp.push<int32_t>(arch_.router_bias_in_score_space ? 1 : 0, err);
        }) ||
        !emit_lin1(db.ffn_down_shexp, sc_va(sc_.ffn_h_off), sc_va(sc_.x_qs_off), sc_va(sc_.x_qd_off), sc_va(sc_.upd1_off), 0, true) ||
        !emit_nb(k_.moe_w1, static_cast<uint32_t>((H_exp + 31) / 32), static_cast<uint32_t>(arch_.top_k), 1, 128, 1, 1,
                 [&](catalyst::KernargPacker& kp) {
                   return kp.push_ptr(db.ffn_up_exps.qs_va, err) && kp.push_ptr(db.ffn_up_exps.sc_va, err) &&
                          kp.push<uint64_t>(db.ffn_up_exps.qs_exp_stride, err) &&
                          kp.push<uint64_t>(db.ffn_up_exps.sc_exp_stride, err) &&
                          kp.push<int32_t>(db.ffn_up_exps.sc_row_stride, err) &&
                          kp.push_ptr(sc_va(sc_.lat_in_off), err) && kp.push_ptr(sc_va(sc_.topk_ids_off), err) &&
                          kp.push_ptr(sc_va(sc_.moe_act_off), err) && kp.push<int32_t>(1, err) &&
                          kp.push<int32_t>(arch_.top_k, err) && kp.push<int32_t>(H_exp, err) &&
                          kp.push<int32_t>(L, err) && kp.push<float>(arch_.clamp_scale, err);
                 }) ||
        !emit(k_.moe_w2, static_cast<uint32_t>((L + 7) / 8), static_cast<uint32_t>(arch_.top_k), 1, 128, 1, 1,
              [&](catalyst::KernargPacker& kp) {
                return kp.push_ptr(db.ffn_down_exps.qs_va, err) && kp.push_ptr(db.ffn_down_exps.sc_va, err) &&
                       kp.push<uint64_t>(db.ffn_down_exps.qs_exp_stride, err) &&
                       kp.push<uint64_t>(db.ffn_down_exps.sc_exp_stride, err) &&
                       kp.push<int32_t>(db.ffn_down_exps.sc_row_stride, err) &&
                       kp.push_ptr(sc_va(sc_.moe_act_off), err) && kp.push_ptr(sc_va(sc_.topk_ids_off), err) &&
                       kp.push_ptr(sc_va(sc_.topk_w_off), err) && kp.push_ptr(sc_va(sc_.moe_lat_part_off), err) &&
                       kp.push<int32_t>(1, err) && kp.push<int32_t>(arch_.top_k, err) &&
                       kp.push<int32_t>(L, err) && kp.push<int32_t>(H_exp, err);
              }) ||
        !emit(k_.moe_reduce_rmsnorm, 1, 1, 1, 256, 1, 1, [&](catalyst::KernargPacker& kp) {
          return kp.push_ptr(sc_va(sc_.moe_lat_part_off), err) && kp.push_ptr(db.ffn_routed_norm, err) &&
                 kp.push_ptr(sc_va(sc_.lat_out_off), err) && kp.push_ptr(sc_va(sc_.x_qs_off), err) &&
                 kp.push_ptr(sc_va(sc_.x_qd_off), err) && kp.push_ptr(sc_va(sc_.x_bf16_off), err) &&
                 kp.push<int32_t>(1, err) && kp.push<int32_t>(arch_.top_k, err) &&
                 kp.push<int32_t>(L, err) && kp.push<float>(arch_.norm_eps, err);
        }) ||
        !emit_lin1(db.ffn_latent_up, sc_va(sc_.lat_out_off), sc_va(sc_.x_qs_off), sc_va(sc_.x_qd_off), sc_va(sc_.upd2_off), 0) ||
        !emit(k_.add_f32, static_cast<uint32_t>((D + 255) / 256), 1, 1, 256, 1, 1,
              [&](catalyst::KernargPacker& kp) {
                return kp.push_ptr(sc_va(sc_.upd1_off), err) && kp.push_ptr(sc_va(sc_.upd2_off), err) &&
                       kp.push_ptr(sc_va(sc_.upd1_off), err) && kp.push<int32_t>(D, err);
              }) ||
        // 5. Final MTP RMSNorm(mtp_res + ffn_out) -> mtp_last_h_off + shared LM head + argmax
        !emit(k_.rms_norm, 1, 1, 1, 256, 1, 1, [&](catalyst::KernargPacker& kp) {
          return kp.push_ptr(sc_va(sc_.mtp_res_off), err) && kp.push_ptr(sc_va(sc_.upd1_off), err) &&
                 kp.push_ptr(sc_va(sc_.mtp_res_off), err) && kp.push_ptr(db.nextn_shared_head_norm, err) &&
                 kp.push_ptr(sc_va(sc_.mtp_last_h_off), err) && kp.push_ptr(sc_va(sc_.x_qs_off), err) &&
                 kp.push_ptr(sc_va(sc_.x_qd_off), err) && kp.push_ptr(sc_va(sc_.x_bf16_off), err) &&
                 kp.push<int32_t>(1, err) && kp.push<int32_t>(D, err) && kp.push<float>(arch_.norm_eps, err);
        })) {
      return false;
    }

    if (compute_logits) {
      if (!emit_lin1(dev_output_w_, sc_va(sc_.mtp_last_h_off), sc_va(sc_.x_qs_off), sc_va(sc_.x_qd_off), logits_buf_.va, 0) ||
          !emit(k_.argmax_f32, 1, 1, 1, 256, 1, 1, [&](catalyst::KernargPacker& kp) {
            return kp.push_ptr(logits_buf_.va, err) && kp.push_ptr(sc_va(sc_.argmax_off), err) &&
                   kp.push<int32_t>(1, err) && kp.push<int32_t>(arch_.vocab_size, err);
          })) {
        return false;
      }
    }

    if (rec_mtp) {
      sl.baked_mtp_plans[mtp_slot].pkts = pkts;
      sl.baked_mtp_plans[mtp_slot].valid = true;
    }
    if (!kfd_->submit_raw_burst(pkts, /*wait_completion=*/true, err)) return false;
    std::atomic_thread_fence(std::memory_order_acquire);
    std::memcpy(sl.mtp_last_h.data(), scratch_buf_.cpu_bytes() + sc_.mtp_last_h_off, static_cast<size_t>(D) * sizeof(float));
    out_tok = compute_logits
                  ? *reinterpret_cast<const int32_t*>(scratch_buf_.cpu_bytes() + sc_.argmax_off)
                  : 0;
    return true;
  }

  struct ScratchOffsets {
    size_t tok_off = 0, streams_off = 0;
    size_t norm1_f32_off = 0, x_qs_off = 0, x_qd_off = 0, x_bf16_off = 0;
    size_t norm2_f32_off = 0, x2_qs_off = 0, x2_qd_off = 0, x2_bf16_off = 0;
    size_t q_off = 0, k_off = 0, v_off = 0, decay_off = 0, beta_off = 0, gate_off = 0;
    size_t attn_out_off = 0, upd1_off = 0, upd2_off = 0;
    size_t ffn_h_off = 0, router_logits_off = 0, topk_ids_off = 0, topk_w_off = 0;
    size_t lat_in_off = 0, moe_act_off = 0, moe_lat_part_off = 0, lat_out_off = 0;
    size_t moe_goff_off = 0, moe_gm_off = 0, moe_gslot_off = 0, moe_gw_off = 0;
    size_t idx_qnorm_off = 0, idx_q_off = 0, idx_k_off = 0, idx_w_off = 0;
    size_t idx_topk_off = 0;
    size_t dsa_topk_seq_lens_off = 0, dsa_topk_state_off = 0, dsa_topk_hist_off = 0;
    size_t slot_conv_ptrs_off = 0, slot_ssm_ptrs_off = 0;
    size_t slot_k_ptrs_off = 0, slot_v_ptrs_off = 0, slot_idx_k_ptrs_off = 0;
    size_t slot_pos_arr_off = 0, slot_topk_row_arr_off = 0;
    size_t slot_sparse_ids_off = 0, slot_sparse_seq_lens_off = 0;
    size_t trunk_last_h_off = 0, mtp_last_h_off = 0, mtp_cat_off = 0, mtp_res_off = 0;
    size_t argmax_off = 0;
  };

  size_t moe_act_bytes_ = 0;

  std::unique_ptr<catalyst::KfdRuntime> kfd_;
  catalyst::HsacoModule hsaco_{};
  KernelTable k_{};
  std::vector<catalyst::KfdBuffer> weight_slabs_;
  uint64_t dev_token_embd_ = 0, dev_hc_head_read_ = 0, dev_output_norm_ = 0;
  int32_t embed_fmt_ = 0;
  DevMatrix dev_output_w_{};
  std::vector<DevBlock> dev_blocks_;
  std::deque<SlotState> slots_;
  catalyst::KfdBuffer gdp_ssm_trace_buf_{}, gdp_conv_trace_buf_{};
  catalyst::KfdBuffer idx_scores_buf_{};
  bool elastic_kv_active_ = false;
  size_t kv_page_tokens_ = 16;
  size_t dsa_kv_pages_ = 0;
  catalyst::KfdBuffer scratch_buf_{}, logits_buf_{}, kernarg_buf_{};
  ScratchOffsets sc_{};
  size_t gdp_ssm_layer_bytes_ = 0, gdp_conv_layer_bytes_ = 0;
  size_t dsa_kv_layer_bytes_ = 0, dsa_idx_layer_bytes_ = 0;

#elif defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL
  struct MetalKernelTable {
    const catalyst_metal::MetalKernelInfo* quant_x = nullptr;
    const catalyst_metal::MetalKernelInfo* embed_streams = nullptr;
    const catalyst_metal::MetalKernelInfo* wide_read_rms = nullptr;
    const catalyst_metal::MetalKernelInfo* wide_write = nullptr;
    const catalyst_metal::MetalKernelInfo* wide_write_read_rms = nullptr;
    const catalyst_metal::MetalKernelInfo* rms_norm = nullptr;
    const catalyst_metal::MetalKernelInfo* clamped_relu2 = nullptr;
    const catalyst_metal::MetalKernelInfo* q8_gemv_m1 = nullptr;
    const catalyst_metal::MetalKernelInfo* q8_gemv_m4 = nullptr;
    const catalyst_metal::MetalKernelInfo* q8_multi_proj = nullptr;
    const catalyst_metal::MetalKernelInfo* q8_gemm_sg = nullptr;
    const catalyst_metal::MetalKernelInfo* dense_gemv_any = nullptr;
    const catalyst_metal::MetalKernelInfo* dense_gemm_sg = nullptr;
    const catalyst_metal::MetalKernelInfo* gdp_step = nullptr;
    const catalyst_metal::MetalKernelInfo* gdp_step_slots = nullptr;
    const catalyst_metal::MetalKernelInfo* gdp_prefill_conv = nullptr;
    const catalyst_metal::MetalKernelInfo* gdp_prefill_recur = nullptr;
    const catalyst_metal::MetalKernelInfo* gdp_norm_gate_quant = nullptr;
    const catalyst_metal::MetalKernelInfo* layernorm = nullptr;
    const catalyst_metal::MetalKernelInfo* mqa_kv_write = nullptr;
    const catalyst_metal::MetalKernelInfo* mqa_kv_write_slots = nullptr;
    const catalyst_metal::MetalKernelInfo* idx_k_write_slots = nullptr;
    const catalyst_metal::MetalKernelInfo* dsa_scores_tile = nullptr;
    const catalyst_metal::MetalKernelInfo* dsa_scores_slots = nullptr;
    const catalyst_metal::MetalKernelInfo* dsa_topk_clear = nullptr;
    const catalyst_metal::MetalKernelInfo* dsa_topk_hist = nullptr;
    const catalyst_metal::MetalKernelInfo* dsa_topk_pick = nullptr;
    const catalyst_metal::MetalKernelInfo* dsa_topk_emit = nullptr;
    const catalyst_metal::MetalKernelInfo* mqa_attn = nullptr;
    const catalyst_metal::MetalKernelInfo* mqa_slots_attn = nullptr;
    const catalyst_metal::MetalKernelInfo* router_topk = nullptr;
    const catalyst_metal::MetalKernelInfo* moe_w1 = nullptr;
    const catalyst_metal::MetalKernelInfo* moe_w2 = nullptr;
    const catalyst_metal::MetalKernelInfo* moe_group_sort = nullptr;
    const catalyst_metal::MetalKernelInfo* moe_w1_grouped = nullptr;
    const catalyst_metal::MetalKernelInfo* moe_w2_grouped = nullptr;
    const catalyst_metal::MetalKernelInfo* moe_reduce_rmsnorm = nullptr;
    const catalyst_metal::MetalKernelInfo* mtp_concat_norm = nullptr;
    const catalyst_metal::MetalKernelInfo* add_f32 = nullptr;
    const catalyst_metal::MetalKernelInfo* copy_f32 = nullptr;
    const catalyst_metal::MetalKernelInfo* argmax_f32 = nullptr;
  };

  bool resolve_metal_kernels(std::string& err) {
    return metal_mod_.resolve("k_ncm_quant_x_q8_1", mk_.quant_x, err) &&
           metal_mod_.resolve("k_ncm_embed_init_streams", mk_.embed_streams, err) &&
           metal_mod_.resolve("k_ncm_wide_read_rms", mk_.wide_read_rms, err) &&
           metal_mod_.resolve("k_ncm_wide_write", mk_.wide_write, err) &&
           metal_mod_.resolve("k_ncm_wide_write_read_rms", mk_.wide_write_read_rms, err) &&
           metal_mod_.resolve("k_ncm_rms_norm_q8", mk_.rms_norm, err) &&
           metal_mod_.resolve("k_ncm_clamped_relu2_q8", mk_.clamped_relu2, err) &&
           metal_mod_.resolve("k_ncm_q8_gemv_m1", mk_.q8_gemv_m1, err) &&
           metal_mod_.resolve("k_ncm_q8_gemv_m4", mk_.q8_gemv_m4, err) &&
           metal_mod_.resolve("k_ncm_q8_multi_proj", mk_.q8_multi_proj, err) &&
           metal_mod_.resolve("k_ncm_q8_gemm_sg", mk_.q8_gemm_sg, err) &&
           metal_mod_.resolve("k_ncm_dense_gemv_any", mk_.dense_gemv_any, err) &&
           metal_mod_.resolve("k_ncm_dense_gemm_sg", mk_.dense_gemm_sg, err) &&
           metal_mod_.resolve("k_ncm_gdp_conv_delta3_norm_gate", mk_.gdp_step, err) &&
           metal_mod_.resolve("k_ncm_gdp_step_slots", mk_.gdp_step_slots, err) &&
           metal_mod_.resolve("k_ncm_gdp_prefill_conv_norm", mk_.gdp_prefill_conv, err) &&
           metal_mod_.resolve("k_ncm_gdp_prefill_recur", mk_.gdp_prefill_recur, err) &&
           metal_mod_.resolve("k_ncm_gdp_norm_gate_quant", mk_.gdp_norm_gate_quant, err) &&
           metal_mod_.resolve("k_ncm_layernorm_f32", mk_.layernorm, err) &&
           metal_mod_.resolve("k_ncm_mqa256_kv_write", mk_.mqa_kv_write, err) &&
           metal_mod_.resolve("k_ncm_mqa256_kv_write_slots", mk_.mqa_kv_write_slots, err) &&
           metal_mod_.resolve("k_ncm_idx_k_write_slots", mk_.idx_k_write_slots, err) &&
           metal_mod_.resolve("k_ncm_dsa_indexer_scores_tile", mk_.dsa_scores_tile, err) &&
           metal_mod_.resolve("k_ncm_dsa_indexer_scores_slots", mk_.dsa_scores_slots, err) &&
           metal_mod_.resolve("k_ncm_dsa_topk_clear", mk_.dsa_topk_clear, err) &&
           metal_mod_.resolve("k_ncm_dsa_topk_hist", mk_.dsa_topk_hist, err) &&
           metal_mod_.resolve("k_ncm_dsa_topk_pick", mk_.dsa_topk_pick, err) &&
           metal_mod_.resolve("k_ncm_dsa_topk_emit", mk_.dsa_topk_emit, err) &&
           metal_mod_.resolve("k_ncm_mqa256_attn", mk_.mqa_attn, err) &&
           metal_mod_.resolve("k_ncm_mqa256_slots_attn", mk_.mqa_slots_attn, err) &&
           metal_mod_.resolve("k_ncm_router_sigmoid_bias_topk", mk_.router_topk, err) &&
           metal_mod_.resolve("k_ncm_mxfp4_moe_w1_crelu2", mk_.moe_w1, err) &&
           metal_mod_.resolve("k_ncm_mxfp4_moe_w2_accum", mk_.moe_w2, err) &&
           metal_mod_.resolve("k_ncm_moe_group_sort", mk_.moe_group_sort, err) &&
           metal_mod_.resolve("k_ncm_mxfp4_moe_w1_grouped", mk_.moe_w1_grouped, err) &&
           metal_mod_.resolve("k_ncm_mxfp4_moe_w2_grouped", mk_.moe_w2_grouped, err) &&
           metal_mod_.resolve("k_ncm_moe_reduce_rmsnorm", mk_.moe_reduce_rmsnorm, err) &&
           metal_mod_.resolve("k_ncm_mtp_concat_norm", mk_.mtp_concat_norm, err) &&
           metal_mod_.resolve("k_ncm_add_f32", mk_.add_f32, err) &&
           metal_mod_.resolve("k_ncm_copy_f32", mk_.copy_f32, err) &&
           metal_mod_.resolve("k_ncm_argmax_f32", mk_.argmax_f32, err);
  }

  bool upload_weights_metal(const NemoChonkModelWeights& w, std::string& err) {
    enum class CopyKind { Raw, VecF32, Q8Soa, Mxfp4Soa };
    struct Item {
      CopyKind kind = CopyKind::Raw;
      const uint8_t* src = nullptr;
      std::vector<float> vec_f32;
      size_t bytes = 0;
      uint64_t* dst_va = nullptr;
      uint64_t* dst_sc_va = nullptr;
      size_t sc_off = 0;
      size_t n_rows = 0;
      size_t nblk = 0;
      size_t sc_row_stride = 0;
    };

    std::vector<Item> items;
    items.reserve(2048);

    auto add_raw = [&](const GgufTensorView& tv, uint64_t* dst_va) {
      if (!tv.data) return;
      Item it{};
      it.kind = CopyKind::Raw;
      it.src = tv.data;
      it.bytes = tv.n_bytes;
      it.dst_va = dst_va;
      items.push_back(std::move(it));
    };
    auto add_f32_vec = [&](const GgufTensorView& tv, uint64_t* dst_va) {
      if (!tv.data) return;
      Item it{};
      it.kind = CopyKind::VecF32;
      it.vec_f32 = tensor_to_f32_vec(tv);
      it.bytes = it.vec_f32.size() * sizeof(float);
      it.dst_va = dst_va;
      items.push_back(std::move(it));
    };
    auto add_matrix = [&](const GgufTensorView& tv, DevMatrix& dm) {
      if (!tv.data) return;
      dm.cols = static_cast<int32_t>(tv.ne[0]);
      dm.rows = static_cast<int32_t>(tv.ne[1]);
      if (tv.format == VellumQuantFormat::Q8_0) {
        dm.kind = MatKind::Q8Soa;
        const size_t nblk = static_cast<size_t>(dm.cols) / 32u;
        const size_t sc_stride = align_up(nblk, 8u);
        dm.sc_stride = static_cast<int32_t>(sc_stride);
        const size_t qs_bytes = static_cast<size_t>(dm.rows) * nblk * 32u;
        const size_t sc_off = align_up(qs_bytes, 256u);
        const size_t sc_bytes = static_cast<size_t>(dm.rows) * sc_stride * sizeof(uint16_t);
        Item it{};
        it.kind = CopyKind::Q8Soa;
        it.src = tv.data;
        it.bytes = sc_off + sc_bytes;
        it.dst_va = &dm.va;
        it.dst_sc_va = &dm.sc_va;
        it.sc_off = sc_off;
        it.n_rows = static_cast<size_t>(dm.rows);
        it.nblk = nblk;
        it.sc_row_stride = sc_stride;
        items.push_back(std::move(it));
      } else if (tv.format == VellumQuantFormat::BF16) {
        dm.kind = MatKind::BF16;
        add_raw(tv, &dm.va);
      } else if (tv.format == VellumQuantFormat::F16) {
        dm.kind = MatKind::F16;
        add_raw(tv, &dm.va);
      } else if (tv.format == VellumQuantFormat::F32) {
        dm.kind = MatKind::F32;
        add_raw(tv, &dm.va);
      } else {
        throw std::runtime_error("Unsupported matrix format in NemoChonk GGUF");
      }
    };
    auto add_mxfp4_exps = [&](const GgufTensorView& tv, DevMxfp4Exps& de) {
      if (!tv.data) return;
      de.cols = static_cast<int32_t>(tv.ne[0]);
      de.rows = static_cast<int32_t>(tv.ne[1]);
      const size_t n_exp = static_cast<size_t>(tv.ne[2]);
      const size_t nblk = static_cast<size_t>(de.cols) / 32u;
      const size_t sc_stride = align_up(nblk, 16u);
      de.sc_row_stride = static_cast<int32_t>(sc_stride);
      de.qs_exp_stride = static_cast<size_t>(de.rows) * nblk * 16u;
      de.sc_exp_stride = static_cast<size_t>(de.rows) * sc_stride;
      const size_t total_rows = n_exp * static_cast<size_t>(de.rows);
      const size_t qs_bytes = total_rows * nblk * 16u;
      const size_t sc_off = align_up(qs_bytes, 256u);
      const size_t sc_bytes = total_rows * sc_stride;
      Item it{};
      it.kind = CopyKind::Mxfp4Soa;
      it.src = tv.data;
      it.bytes = sc_off + sc_bytes;
      it.dst_va = &de.qs_va;
      it.dst_sc_va = &de.sc_va;
      it.sc_off = sc_off;
      it.n_rows = total_rows;
      it.nblk = nblk;
      it.sc_row_stride = sc_stride;
      items.push_back(std::move(it));
    };

    embed_fmt_ = (w.token_embd.format == VellumQuantFormat::Q8_0) ? 0
               : (w.token_embd.format == VellumQuantFormat::BF16) ? 1
               : (w.token_embd.format == VellumQuantFormat::F16)  ? 2 : 3;
    add_raw(w.token_embd, &dev_token_embd_);
    add_f32_vec(w.hc_head_read, &dev_hc_head_read_);
    add_f32_vec(w.output_norm, &dev_output_norm_);
    add_matrix(w.output_weight, dev_output_w_);

    dev_blocks_.resize(w.blocks.size());
    int32_t gdp_cur = 0, dsa_cur = 0;
    for (size_t i = 0; i < w.blocks.size(); ++i) {
      const auto& sb = w.blocks[i];
      auto& db = dev_blocks_[i];
      db.is_mtp = sb.is_mtp;
      db.is_gdp = sb.is_gdp;
      db.has_dsa_indexer = sb.has_dsa_indexer;
      db.has_dense_ffn = sb.has_dense_ffn;
      db.has_moe = sb.has_moe;
      db.has_wide_residual = sb.has_wide_residual;
      db.has_shortcut_moe = sb.has_shortcut_moe;
      if (sb.is_gdp) db.gdp_idx = gdp_cur++;
      else db.dsa_idx = dsa_cur++;

      add_f32_vec(sb.hc_attn_read, &db.hc_attn_read);
      add_f32_vec(sb.hc_attn_write, &db.hc_attn_write);
      add_f32_vec(sb.hc_attn_mix, &db.hc_attn_mix);
      add_f32_vec(sb.hc_ffn_read, &db.hc_ffn_read);
      add_f32_vec(sb.hc_ffn_write, &db.hc_ffn_write);
      add_f32_vec(sb.hc_ffn_mix, &db.hc_ffn_mix);
      add_f32_vec(sb.hc_moe_read, &db.hc_moe_read);
      add_f32_vec(sb.attn_norm, &db.attn_norm);
      add_f32_vec(sb.ffn_norm, &db.ffn_norm);
      add_f32_vec(sb.ffn_pre_exp_norm, &db.ffn_pre_exp_norm);
      add_matrix(sb.attn_q, db.attn_q);
      add_matrix(sb.attn_k, db.attn_k);
      add_matrix(sb.attn_v, db.attn_v);
      add_matrix(sb.attn_out, db.attn_out);

      if (sb.is_gdp) {
        add_f32_vec(sb.ssm_conv1d, &db.ssm_conv1d);
        add_f32_vec(sb.ssm_a, &db.ssm_a);
        add_f32_vec(sb.ssm_dt_bias, &db.ssm_dt_bias);
        add_f32_vec(sb.ssm_norm, &db.ssm_norm);
        add_matrix(sb.ssm_alpha, db.ssm_alpha);
        add_matrix(sb.ssm_beta, db.ssm_beta);
        add_matrix(sb.attn_gate, db.attn_gate);
      } else if (sb.has_dsa_indexer) {
        add_f32_vec(sb.idx_q_norm_w, &db.idx_q_norm_w);
        add_f32_vec(sb.idx_q_norm_b, &db.idx_q_norm_b);
        add_f32_vec(sb.idx_k_norm_w, &db.idx_k_norm_w);
        add_f32_vec(sb.idx_k_norm_b, &db.idx_k_norm_b);
        add_matrix(sb.idx_q_b, db.idx_q_b);
        add_matrix(sb.idx_k, db.idx_k);
        add_matrix(sb.idx_proj, db.idx_proj);
      }
      if (sb.has_dense_ffn) {
        add_matrix(sb.ffn_up, db.ffn_up);
        add_matrix(sb.ffn_down, db.ffn_down);
      }
      if (sb.has_moe) {
        add_matrix(sb.ffn_gate_inp, db.ffn_gate_inp);
        add_f32_vec(sb.ffn_exp_probs_b, &db.ffn_exp_probs_b);
        add_matrix(sb.ffn_latent_down, db.ffn_latent_down);
        add_f32_vec(sb.ffn_routed_norm, &db.ffn_routed_norm);
        add_matrix(sb.ffn_latent_up, db.ffn_latent_up);
        add_matrix(sb.ffn_up_shexp, db.ffn_up_shexp);
        add_matrix(sb.ffn_down_shexp, db.ffn_down_shexp);
        add_mxfp4_exps(sb.ffn_up_exps, db.ffn_up_exps);
        add_mxfp4_exps(sb.ffn_down_exps, db.ffn_down_exps);
      }
      if (sb.is_mtp) {
        add_matrix(sb.nextn_eh_proj, db.nextn_eh_proj);
        add_f32_vec(sb.nextn_enorm, &db.nextn_enorm);
        add_f32_vec(sb.nextn_hnorm, &db.nextn_hnorm);
        add_f32_vec(sb.nextn_shared_head_norm, &db.nextn_shared_head_norm);
      }
    }

    const size_t max_buf = static_cast<size_t>(metal_dev_.max_buffer_bytes());
    const size_t slab_cap = (max_buf > 0u) ? std::min<size_t>(1ull << 30, max_buf / 2u) : (1ull << 30);
    constexpr size_t kAlign = 256u;
    size_t idx = 0;
    while (idx < items.size()) {
      size_t slab_sz = 0;
      size_t end = idx;
      while (end < items.size()) {
        const size_t nxt = align_up(slab_sz, kAlign) + items[end].bytes;
        if (end > idx && nxt > slab_cap) break;
        slab_sz = nxt;
        ++end;
      }
      catalyst_metal::MetalUmaAlloc slab{};
      if (!metal_dev_.alloc_shared(std::max<size_t>(4096u, slab_sz), slab, err)) return false;

      std::vector<size_t> offs(end - idx);
      size_t off = 0;
      for (size_t i = idx; i < end; ++i) {
        off = align_up(off, kAlign);
        offs[i - idx] = off;
        *items[i].dst_va = slab.gpu_addr + off;
        if (items[i].dst_sc_va) *items[i].dst_sc_va = slab.gpu_addr + off + items[i].sc_off;
        off += items[i].bytes;
      }

      auto copy_one = [&](size_t local_i) {
        const auto& it = items[idx + local_i];
        uint8_t* dst = slab.host_bytes() + offs[local_i];
        if (it.kind == CopyKind::Raw) {
          std::memcpy(dst, it.src, it.bytes);
        } else if (it.kind == CopyKind::VecF32) {
          std::memcpy(dst, it.vec_f32.data(), it.bytes);
        } else if (it.kind == CopyKind::Q8Soa) {
          uint8_t* dqs = dst;
          uint16_t* dd = reinterpret_cast<uint16_t*>(dst + it.sc_off);
          const uint8_t* s = it.src;
          for (size_t r = 0; r < it.n_rows; ++r) {
            uint8_t* rq = dqs + r * it.nblk * 32u;
            uint16_t* rd = dd + r * it.sc_row_stride;
            for (size_t b = 0; b < it.nblk; ++b) {
              std::memcpy(&rd[b], s, 2u);
              std::memcpy(rq + b * 32u, s + 2u, 32u);
              s += 34u;
            }
            if (it.sc_row_stride > it.nblk) {
              std::memset(rd + it.nblk, 0, (it.sc_row_stride - it.nblk) * sizeof(uint16_t));
            }
          }
        } else if (it.kind == CopyKind::Mxfp4Soa) {
          uint8_t* dqs = dst;
          uint8_t* dsc = dst + it.sc_off;
          const uint8_t* s = it.src;
          for (size_t r = 0; r < it.n_rows; ++r) {
            uint8_t* rq = dqs + r * it.nblk * 16u;
            uint8_t* rs = dsc + r * it.sc_row_stride;
            for (size_t b = 0; b < it.nblk; ++b) {
              rs[b] = s[0];
              std::memcpy(rq + b * 16u, s + 1u, 16u);
              s += 17u;
            }
            if (it.sc_row_stride > it.nblk) {
              std::memset(rs + it.nblk, 0, it.sc_row_stride - it.nblk);
            }
          }
        }
      };

      const size_t n_it = end - idx;
      const size_t n_thr = std::min<size_t>(8u, n_it);
      if (n_thr <= 1u || slab_sz < (16ull << 20)) {
        for (size_t i = 0; i < n_it; ++i) copy_one(i);
      } else {
        std::atomic<size_t> next_i{0};
        std::vector<std::thread> workers;
        workers.reserve(n_thr);
        for (size_t t = 0; t < n_thr; ++t) {
          workers.emplace_back([&]() {
            for (;;) {
              const size_t i = next_i.fetch_add(1u, std::memory_order_relaxed);
              if (i >= n_it) break;
              copy_one(i);
            }
          });
        }
        for (auto& th : workers) th.join();
      }
      m_weight_slabs_.push_back(slab);
      idx = end;
    }
    std::atomic_thread_fence(std::memory_order_release);
    return true;
  }

  static constexpr size_t kMetalMaxIdxScoresBytes = 64ull << 20;
  static constexpr int32_t kMetalMaxTopkTileRows = 128;

  struct MetalSlotState {
    int32_t cur_pos = 0;
    int32_t mtp_pos = 0;
    int32_t mtp_valid_start = 0;
    std::vector<float> trunk_last_h;
    std::vector<float> mtp_last_h;
    catalyst_metal::MetalUmaAlloc gdp_ssm_buf{};
    catalyst_metal::MetalUmaAlloc gdp_conv_buf{};
    catalyst_metal::MetalUmaAlloc chunk_ptrs_buf{};
    std::vector<catalyst_metal::MetalUmaAlloc> kv_chunks;
    bool ckpt_valid = false;
    int32_t ckpt_pos = 0;
    std::vector<uint8_t> ckpt_ssm;
    std::vector<uint8_t> ckpt_conv;
    std::vector<float> ckpt_trunk_h;
  };

  int32_t active_pos() const noexcept {
    return (!mslots_.empty() && active_slot_ >= 0 && static_cast<size_t>(active_slot_) < mslots_.size())
               ? mslots_[static_cast<size_t>(active_slot_)].cur_pos
               : 0;
  }
  int32_t active_mtp_pos() const noexcept {
    return (!mslots_.empty() && active_slot_ >= 0 && static_cast<size_t>(active_slot_) < mslots_.size())
               ? mslots_[static_cast<size_t>(active_slot_)].mtp_pos
               : 0;
  }
  void set_active_pos(int32_t p) noexcept {
    if (!mslots_.empty() && active_slot_ >= 0 && static_cast<size_t>(active_slot_) < mslots_.size()) {
      mslots_[static_cast<size_t>(active_slot_)].cur_pos = p;
    }
  }
  void set_active_mtp_pos(int32_t p) noexcept {
    if (!mslots_.empty() && active_slot_ >= 0 && static_cast<size_t>(active_slot_) < mslots_.size()) {
      mslots_[static_cast<size_t>(active_slot_)].mtp_pos = p;
    }
  }
  void set_active_mtp_valid_start(int32_t p) noexcept {
    if (!mslots_.empty() && active_slot_ >= 0 && static_cast<size_t>(active_slot_) < mslots_.size()) {
      mslots_[static_cast<size_t>(active_slot_)].mtp_valid_start = p;
    }
  }

  bool ensure_slot_gdp_backed_metal(MetalSlotState& sl, std::string& err) {
    if (n_gdp_layers_ <= 0) return true;
    if (sl.gdp_ssm_buf.size > 0 && sl.gdp_conv_buf.size > 0) return true;
    const size_t ssm_total = static_cast<size_t>(n_gdp_layers_) * gdp_ssm_layer_bytes_;
    const size_t conv_total = static_cast<size_t>(n_gdp_layers_) * gdp_conv_layer_bytes_;
    if (sl.gdp_ssm_buf.size == 0) {
      if (!metal_dev_.alloc_shared(ssm_total, sl.gdp_ssm_buf, err)) return false;
      std::memset(sl.gdp_ssm_buf.host_ptr, 0, sl.gdp_ssm_buf.size);
    }
    if (sl.gdp_conv_buf.size == 0) {
      if (!metal_dev_.alloc_shared(conv_total, sl.gdp_conv_buf, err)) {
        metal_dev_.free_shared(sl.gdp_ssm_buf);
        return false;
      }
      std::memset(sl.gdp_conv_buf.host_ptr, 0, sl.gdp_conv_buf.size);
    }
    return true;
  }

  bool ensure_gdp_trace_backed_metal(std::string& err) {
    if (n_gdp_layers_ <= 0 || !has_mtp()) return true;
    if (m_gdp_ssm_trace_buf_.size > 0 && m_gdp_conv_trace_buf_.size > 0) return true;
    const size_t ssm_total = static_cast<size_t>(n_gdp_layers_) * gdp_ssm_layer_bytes_ * 4u;
    const size_t conv_total = static_cast<size_t>(n_gdp_layers_) * gdp_conv_layer_bytes_ * 4u;
    if (m_gdp_ssm_trace_buf_.size == 0) {
      if (!metal_dev_.alloc_shared(ssm_total, m_gdp_ssm_trace_buf_, err)) return false;
    }
    if (m_gdp_conv_trace_buf_.size == 0) {
      if (!metal_dev_.alloc_shared(conv_total, m_gdp_conv_trace_buf_, err)) {
        metal_dev_.free_shared(m_gdp_ssm_trace_buf_);
        return false;
      }
    }
    return true;
  }

  bool ensure_dsa_kv_backed_metal(MetalSlotState& sl, int32_t needed_tokens, std::string& err) {
    if (n_dsa_layers_ <= 0 || needed_tokens <= 0) return true;
    const size_t need_chunks =
        (static_cast<size_t>(needed_tokens) + m_kv_chunk_tokens_ - 1u) / m_kv_chunk_tokens_;
    if (need_chunks > m_kv_max_chunks_) {
      err = "NemoChonk Metal elastic KV chunk outside max_ctx reservation";
      return false;
    }
    if (!sl.chunk_ptrs_buf.valid()) {
      if (!metal_dev_.alloc_shared(m_kv_max_chunks_ * sizeof(uint64_t), sl.chunk_ptrs_buf, err)) {
        return false;
      }
      std::memset(sl.chunk_ptrs_buf.host_ptr, 0, sl.chunk_ptrs_buf.size);
    }
    auto* ptrs = reinterpret_cast<uint64_t*>(sl.chunk_ptrs_buf.host_ptr);
    while (sl.kv_chunks.size() < need_chunks) {
      catalyst_metal::MetalUmaAlloc ch{};
      if (!metal_dev_.alloc_shared(m_chunk_total_bytes_, ch, err)) return false;
      ptrs[sl.kv_chunks.size()] = ch.gpu_addr;
      sl.kv_chunks.push_back(ch);
    }
    return true;
  }

  bool ensure_idx_scores_backed_metal(size_t need_bytes, std::string& err) {
    if (need_bytes <= m_idx_scores_buf_.size && m_idx_scores_buf_.host_ptr) return true;
    metal_dev_.free_shared(m_idx_scores_buf_);
    const size_t alloc_bytes = align_up(std::max<size_t>(4096u, need_bytes), 4096u);
    return metal_dev_.alloc_shared(alloc_bytes, m_idx_scores_buf_, err);
  }

  bool alloc_runtime_state_metal(std::string& err) {
    const size_t gdp_ssm_layer = static_cast<size_t>(arch_.gdp_n_v_heads) *
                                 arch_.gdp_v_head_dim * arch_.gdp_qk_head_dim * sizeof(float);
    const size_t conv_dim = static_cast<size_t>(arch_.gdp_n_qk_heads) * arch_.gdp_qk_head_dim *
                                (1u + static_cast<size_t>(arch_.gdp_num_householder)) +
                            static_cast<size_t>(arch_.gdp_n_v_heads) * arch_.gdp_v_head_dim *
                                static_cast<size_t>(arch_.gdp_num_householder);
    gdp_ssm_layer_bytes_ = gdp_ssm_layer;
    gdp_conv_layer_bytes_ = static_cast<size_t>(arch_.gdp_conv_k - 1) * conv_dim * sizeof(float);

    const int32_t n_slots = std::max<int32_t>(1, opts_.max_slots);
    mslots_.clear();
    for (int32_t si = 0; si < n_slots; ++si) mslots_.emplace_back();
    metal_elastic_kv_active_ = (n_dsa_layers_ > 0 && opts_.elastic_kv);

    if (n_dsa_layers_ > 0) {
      m_kv_chunk_tokens_ = (opts_.max_ctx <= 256) ? 16u : 4096u;
      m_kv_chunk_shift_ = (m_kv_chunk_tokens_ == 16u) ? 4 : 12;
      m_kv_chunk_mask_ = static_cast<int32_t>(m_kv_chunk_tokens_ - 1u);
      m_kv_max_chunks_ =
          (static_cast<size_t>(opts_.max_ctx) + m_kv_chunk_tokens_ - 1u) / m_kv_chunk_tokens_;
      m_kv_half_bytes_ = align_up(m_kv_chunk_tokens_ * static_cast<size_t>(arch_.head_dim) * sizeof(uint16_t), 256u);
      m_idx_half_bytes_ = align_up(m_kv_chunk_tokens_ * static_cast<size_t>(arch_.dsa_head_dim) * sizeof(uint16_t), 256u);
      m_chunk_layer_bytes_ = 2u * m_kv_half_bytes_ + m_idx_half_bytes_;
      m_chunk_total_bytes_ = static_cast<size_t>(n_dsa_layers_) * m_chunk_layer_bytes_;
      if (!opts_.elastic_kv) {
        for (int32_t si = 0; si < n_slots; ++si) {
          if (!ensure_dsa_kv_backed_metal(mslots_[static_cast<size_t>(si)], opts_.max_ctx, err)) {
            return false;
          }
        }
      }
    }
    for (auto& sl : mslots_) {
      sl.trunk_last_h.assign(static_cast<size_t>(arch_.dim), 0.0f);
      sl.mtp_last_h.assign(static_cast<size_t>(arch_.dim), 0.0f);
    }

    const size_t M = static_cast<size_t>(std::max(opts_.max_batch, n_slots));
    const size_t D = static_cast<size_t>(arch_.dim);
    const size_t max_k = static_cast<size_t>(std::max({arch_.dense_ffn_dim, arch_.expert_hidden_dim, 2 * arch_.dim, 9216}));
    size_t off = 0;
    auto carve = [&](size_t bytes, size_t& out_off) {
      off = align_up(off, 256u);
      out_off = off;
      off += bytes;
    };
    carve(M * sizeof(int32_t), sc_.tok_off);
    carve(M * static_cast<size_t>(arch_.num_residuals) * D * sizeof(float), sc_.streams_off);
    carve(M * D * sizeof(float), sc_.norm1_f32_off);
    carve(M * max_k * sizeof(int8_t), sc_.x_qs_off);
    carve(M * (max_k / 32u) * sizeof(float), sc_.x_qd_off);
    carve(M * D * sizeof(float), sc_.norm2_f32_off);
    carve(M * D * sizeof(int8_t), sc_.x2_qs_off);
    carve(M * (D / 32u) * sizeof(float), sc_.x2_qd_off);

    carve(M * 4096u * sizeof(float), sc_.q_off);
    carve(M * 9216u * sizeof(float), sc_.k_off);
    carve(M * 4608u * sizeof(float), sc_.v_off);
    carve(M * 256u * sizeof(float), sc_.decay_off);
    carve(M * 256u * sizeof(float), sc_.beta_off);
    carve(M * 1536u * sizeof(float), sc_.gate_off);
    carve(M * 4096u * sizeof(float), sc_.attn_out_off);
    carve(M * D * sizeof(float), sc_.upd1_off);
    carve(M * D * sizeof(float), sc_.upd2_off);

    carve(M * static_cast<size_t>(arch_.dense_ffn_dim) * sizeof(float), sc_.ffn_h_off);
    carve(M * static_cast<size_t>(arch_.n_experts) * sizeof(float), sc_.router_logits_off);
    carve(M * static_cast<size_t>(arch_.top_k) * sizeof(int32_t), sc_.topk_ids_off);
    carve(M * static_cast<size_t>(arch_.top_k) * sizeof(float), sc_.topk_w_off);
    carve(M * static_cast<size_t>(arch_.moe_latent_dim) * sizeof(float), sc_.lat_in_off);
    moe_act_bytes_ = M * static_cast<size_t>(arch_.top_k) * static_cast<size_t>(arch_.expert_hidden_dim) * sizeof(float);
    carve(moe_act_bytes_, sc_.moe_act_off);
    carve(M * static_cast<size_t>(arch_.top_k) * static_cast<size_t>(arch_.moe_latent_dim) * sizeof(float), sc_.moe_lat_part_off);
    carve(M * static_cast<size_t>(arch_.moe_latent_dim) * sizeof(float), sc_.lat_out_off);
    carve((static_cast<size_t>(arch_.n_experts) + 1u) * sizeof(int32_t), sc_.moe_goff_off);
    carve(M * static_cast<size_t>(arch_.top_k) * sizeof(int32_t), sc_.moe_gm_off);
    carve(M * static_cast<size_t>(arch_.top_k) * sizeof(int32_t), sc_.moe_gslot_off);
    carve(M * static_cast<size_t>(arch_.top_k) * sizeof(float), sc_.moe_gw_off);

    carve(M * D * sizeof(float), sc_.idx_qnorm_off);
    carve(M * static_cast<size_t>(arch_.dsa_n_heads * arch_.dsa_head_dim) * sizeof(float), sc_.idx_q_off);
    carve(M * static_cast<size_t>(arch_.dsa_head_dim) * sizeof(float), sc_.idx_k_off);
    carve(M * static_cast<size_t>(arch_.dsa_n_heads) * sizeof(float), sc_.idx_w_off);
    carve(M * static_cast<size_t>(arch_.dsa_topk) * sizeof(int32_t), sc_.idx_topk_off);
    const size_t tk_rows = static_cast<size_t>(std::max<int32_t>(kMetalMaxTopkTileRows, n_slots));
    carve(M * sizeof(int32_t), sc_.dsa_topk_seq_lens_off);
    carve(tk_rows * 8u * sizeof(uint32_t), sc_.dsa_topk_state_off);
    carve(tk_rows * 2048u * sizeof(uint32_t), sc_.dsa_topk_hist_off);

    const size_t ns = static_cast<size_t>(n_slots);
    const size_t ng = static_cast<size_t>(std::max(1, n_gdp_layers_));
    carve(ng * ns * sizeof(uint64_t), sc_.slot_conv_ptrs_off);
    carve(ng * ns * sizeof(uint64_t), sc_.slot_ssm_ptrs_off);
    carve(ns * sizeof(uint64_t), sc_.slot_k_ptrs_off);  // reused for slot_chunk_ptrs[B]
    carve(ns * sizeof(int32_t), sc_.slot_pos_arr_off);
    carve(ns * sizeof(int32_t), sc_.slot_topk_row_arr_off);
    carve(ns * sizeof(int32_t), sc_.slot_sparse_ids_off);
    carve(ns * sizeof(int32_t), sc_.slot_sparse_seq_lens_off);

    carve(D * sizeof(float), sc_.trunk_last_h_off);
    carve(D * sizeof(float), sc_.mtp_last_h_off);
    carve(2u * D * sizeof(float), sc_.mtp_cat_off);
    carve(D * sizeof(float), sc_.mtp_res_off);
    carve(M * sizeof(int32_t), sc_.argmax_off);

    if (!metal_dev_.alloc_shared(align_up(off, 4096u), m_scratch_buf_, err)) return false;
    const size_t logit_rows_cap = std::max<size_t>(8u, ns);
    if (!metal_dev_.alloc_shared(logit_rows_cap * static_cast<size_t>(arch_.vocab_size) * sizeof(float),
                                 m_logits_buf_, err)) {
      return false;
    }
    return true;
  }

  bool restore_gdp_from_trace_metal(MetalSlotState& sl, int32_t keep_idx, std::string& err) {
    if (n_gdp_layers_ <= 0 || !m_gdp_ssm_trace_buf_.host_ptr || !sl.gdp_ssm_buf.gpu_addr ||
        keep_idx < 0 || keep_idx >= 4) {
      return true;
    }
    catalyst_metal::MetalBurstBuilder burst(metal_dev_);
    if (!burst.begin(err)) return false;
    auto push_copy = [&](uint64_t src_va, uint64_t dst_va, size_t n_bytes) -> bool {
      const int32_t n_f32 = static_cast<int32_t>(n_bytes / sizeof(float));
      const uint32_t gx = static_cast<uint32_t>(((n_f32 + 3) / 4 + 255) / 256);
      return burst.push_args(*mk_.copy_f32, gx, 1u, 1u, 256u, 1u, 1u, true, err,
                             src_va, dst_va, n_f32);
    };
    for (int32_t g = 0; g < n_gdp_layers_; ++g) {
      const size_t ssm_slot = (static_cast<size_t>(g) * 4u + static_cast<size_t>(keep_idx)) * gdp_ssm_layer_bytes_;
      const size_t ssm_dst = static_cast<size_t>(g) * gdp_ssm_layer_bytes_;
      const size_t conv_slot = (static_cast<size_t>(g) * 4u + static_cast<size_t>(keep_idx)) * gdp_conv_layer_bytes_;
      const size_t conv_dst = static_cast<size_t>(g) * gdp_conv_layer_bytes_;
      if (!push_copy(m_gdp_ssm_trace_buf_.gpu_addr + ssm_slot, sl.gdp_ssm_buf.gpu_addr + ssm_dst, gdp_ssm_layer_bytes_) ||
          !push_copy(m_gdp_conv_trace_buf_.gpu_addr + conv_slot, sl.gdp_conv_buf.gpu_addr + conv_dst, gdp_conv_layer_bytes_)) {
        return false;
      }
    }
    return burst.submit_and_wait(err);
  }

  bool forward_trunk_chunk(
      std::span<const int32_t> tokens,
      int32_t n_logit_rows,
      std::vector<int32_t>& out_argmax,
      std::vector<float>* out_last_logits,
      std::vector<float>* out_all_h,
      std::string& err) {
    return forward_trunk_chunk_metal_impl(tokens, n_logit_rows, out_argmax, out_last_logits, out_all_h,
                                          std::span<const int32_t>{}, nullptr, err);
  }

  bool forward_slots_metal(
      std::span<const int32_t> slot_ids,
      std::span<const int32_t> tokens,
      std::vector<int32_t>& out_argmax,
      std::vector<std::vector<float>>* out_logits,
      std::string& err) {
    return forward_trunk_chunk_metal_impl(tokens, static_cast<int32_t>(tokens.size()), out_argmax,
                                          nullptr, nullptr, slot_ids, out_logits, err);
  }

  bool forward_trunk_chunk_metal_impl(
      std::span<const int32_t> tokens,
      int32_t n_logit_rows,
      std::vector<int32_t>& out_argmax,
      std::vector<float>* out_last_logits,
      std::vector<float>* out_all_h,
      std::span<const int32_t> multi_slots,
      std::vector<std::vector<float>>* out_all_logits,
      std::string& err) {
    const bool is_multi = !multi_slots.empty();
    const int32_t M = static_cast<int32_t>(tokens.size());
    const int32_t D = arch_.dim;
    const int32_t S = arch_.num_residuals;
    auto& sl = mslots_[static_cast<size_t>(active_slot_)];
    const int32_t pos0 = is_multi ? 0 : sl.cur_pos;
    int32_t n_sparse_slots = 0;
    int32_t max_sparse_seq = 0;

    const bool record_gdp_trace =
        (!is_multi && has_mtp() && M >= 2 && M <= 4 && n_logit_rows == M);
    if (record_gdp_trace && !ensure_gdp_trace_backed_metal(err)) return false;

    if (is_multi) {
      const size_t ns = static_cast<size_t>(max_slots());
      auto* conv_ptrs = reinterpret_cast<uint64_t*>(m_scratch_buf_.host_bytes() + sc_.slot_conv_ptrs_off);
      auto* ssm_ptrs = reinterpret_cast<uint64_t*>(m_scratch_buf_.host_bytes() + sc_.slot_ssm_ptrs_off);
      auto* chunk_arr = reinterpret_cast<uint64_t*>(m_scratch_buf_.host_bytes() + sc_.slot_k_ptrs_off);
      auto* pos_arr = reinterpret_cast<int32_t*>(m_scratch_buf_.host_bytes() + sc_.slot_pos_arr_off);
      auto* tk_row = reinterpret_cast<int32_t*>(m_scratch_buf_.host_bytes() + sc_.slot_topk_row_arr_off);
      auto* sp_ids = reinterpret_cast<int32_t*>(m_scratch_buf_.host_bytes() + sc_.slot_sparse_ids_off);
      auto* sp_lens = reinterpret_cast<int32_t*>(m_scratch_buf_.host_bytes() + sc_.slot_sparse_seq_lens_off);
      for (int32_t i = 0; i < M; ++i) {
        auto& ms = mslots_[static_cast<size_t>(multi_slots[static_cast<size_t>(i)])];
        if (!ensure_slot_gdp_backed_metal(ms, err)) return false;
        if (!ensure_dsa_kv_backed_metal(ms, ms.cur_pos + 1, err)) return false;
        pos_arr[i] = ms.cur_pos;
        chunk_arr[i] = ms.chunk_ptrs_buf.gpu_addr;
        const int32_t slen = ms.cur_pos + 1;
        if (slen > arch_.dsa_topk) {
          tk_row[i] = n_sparse_slots;
          sp_ids[n_sparse_slots] = i;
          sp_lens[n_sparse_slots] = slen;
          max_sparse_seq = std::max(max_sparse_seq, slen);
          ++n_sparse_slots;
        } else {
          tk_row[i] = -1;
        }
        for (int32_t g = 0; g < n_gdp_layers_; ++g) {
          conv_ptrs[static_cast<size_t>(g) * ns + i] =
              ms.gdp_conv_buf.gpu_addr + static_cast<size_t>(g) * gdp_conv_layer_bytes_;
          ssm_ptrs[static_cast<size_t>(g) * ns + i] =
              ms.gdp_ssm_buf.gpu_addr + static_cast<size_t>(g) * gdp_ssm_layer_bytes_;
        }
      }
      if (n_sparse_slots > 0) {
        const size_t need_scores =
            static_cast<size_t>(n_sparse_slots) * static_cast<size_t>(max_sparse_seq) * sizeof(float);
        if (!ensure_idx_scores_backed_metal(need_scores, err)) return false;
      }
    } else {
      if (!ensure_slot_gdp_backed_metal(sl, err)) return false;
      if (!ensure_dsa_kv_backed_metal(sl, pos0 + M, err)) return false;
      if (pos0 + M > arch_.dsa_topk) {
        const int32_t kv_stride = pos0 + M;
        const size_t row_bytes = static_cast<size_t>(kv_stride) * sizeof(float);
        const int32_t tile_rows = std::max<int32_t>(
            1, std::min<int32_t>(M, std::min<int32_t>(kMetalMaxTopkTileRows,
                                                      static_cast<int32_t>(kMetalMaxIdxScoresBytes / row_bytes))));
        if (!ensure_idx_scores_backed_metal(static_cast<size_t>(tile_rows) * row_bytes, err)) return false;
        auto* seq_lens = reinterpret_cast<int32_t*>(m_scratch_buf_.host_bytes() + sc_.dsa_topk_seq_lens_off);
        for (int32_t m = 0; m < M; ++m) seq_lens[m] = pos0 + m + 1;
      }
    }

    std::memcpy(m_scratch_buf_.host_bytes() + sc_.tok_off, tokens.data(),
                static_cast<size_t>(M) * sizeof(int32_t));
    std::atomic_thread_fence(std::memory_order_release);

    auto sc_va = [&](size_t off) -> uint64_t { return m_scratch_buf_.gpu_addr + off; };
    catalyst_metal::MetalBurstBuilder burst(metal_dev_);
    if (!burst.begin(err)) return false;

    auto emit_gpu_topk = [&](uint64_t seq_lens_va, int32_t n_rows, int32_t kv_stride) -> bool {
      const uint32_t n_splits = std::clamp<uint32_t>(
          static_cast<uint32_t>((kv_stride + 4095) / 4096), 1u, 64u);
      const uint64_t hist_va = sc_va(sc_.dsa_topk_hist_off);
      const uint64_t state_va = sc_va(sc_.dsa_topk_state_off);
      if (!burst.push_args(*mk_.dsa_topk_clear, static_cast<uint32_t>(n_rows), 1u, 1u, 256u, 1u, 1u, true, err,
                           hist_va, state_va, n_rows, arch_.dsa_topk)) {
        return false;
      }
      for (int32_t pass = 0; pass < 3; ++pass) {
        if (!burst.push_args(*mk_.dsa_topk_hist, n_splits, static_cast<uint32_t>(n_rows), 1u, 256u, 1u, 1u, true, err,
                             m_idx_scores_buf_.gpu_addr, seq_lens_va, hist_va, state_va,
                             kv_stride, arch_.dsa_topk, pass, static_cast<int32_t>(n_splits)) ||
            !burst.push_args(*mk_.dsa_topk_pick, static_cast<uint32_t>(n_rows), 1u, 1u, 256u, 1u, 1u, true, err,
                             hist_va, seq_lens_va, state_va, arch_.dsa_topk, pass)) {
          return false;
        }
      }
      return true;
    };

    auto emit_quant = [&](uint64_t x_va, uint64_t qs_va, uint64_t qd_va, int32_t m_rows, int32_t K) -> bool {
      return burst.push_args(*mk_.quant_x, static_cast<uint32_t>(m_rows), 1u, 1u, 256u, 1u, 1u, true, err,
                             x_va, qs_va, qd_va, m_rows, K);
    };

    auto emit_linear = [&](const DevMatrix& mat, uint64_t x_f32_va, uint64_t x_qs_va, uint64_t x_qd_va,
                           uint64_t y_va, int32_t m_rows, int32_t add_res) -> bool {
      const int32_t N = mat.rows;
      const int32_t K = mat.cols;
      if (mat.kind == MatKind::Q8Soa) {
        if (m_rows == 1) {
          return burst.push_args(*mk_.q8_gemv_m1, static_cast<uint32_t>((N + 7) / 8), 1u, 1u, 128u, 1u, 1u, true, err,
                                 mat.va, mat.sc_va, mat.sc_stride, x_qs_va, x_qd_va, y_va, m_rows, N, K, add_res);
        }
        if (m_rows <= 16) {
          return burst.push_args(*mk_.q8_gemv_m4, static_cast<uint32_t>((N + 7) / 8),
                                 static_cast<uint32_t>((m_rows + 3) / 4), 1u, 128u, 1u, 1u, true, err,
                                 mat.va, mat.sc_va, mat.sc_stride, x_qs_va, x_qd_va, y_va, m_rows, N, K, add_res);
        }
        return burst.push_args(*mk_.q8_gemm_sg, static_cast<uint32_t>((N + 63) / 64),
                               static_cast<uint32_t>((m_rows + 63) / 64), 1u, 256u, 1u, 1u, true, err,
                               mat.va, mat.sc_va, mat.sc_stride, x_qs_va, x_qd_va, y_va, m_rows, N, K, add_res);
      }
      const int32_t wf = (mat.kind == MatKind::F32) ? 0 : ((mat.kind == MatKind::F16) ? 1 : 2);
      if (m_rows <= 16) {
        return burst.push_args(*mk_.dense_gemv_any, static_cast<uint32_t>((N + 7) / 8),
                               static_cast<uint32_t>((m_rows + 3) / 4), 1u, 128u, 1u, 1u, true, err,
                               mat.va, x_f32_va, y_va, m_rows, N, K, wf, add_res);
      }
      return burst.push_args(*mk_.dense_gemm_sg, static_cast<uint32_t>((N + 63) / 64),
                             static_cast<uint32_t>((m_rows + 63) / 64), 1u, 256u, 1u, 1u, true, err,
                             mat.va, x_f32_va, y_va, m_rows, N, K, wf, add_res);
    };

    auto try_emit_q8_multi = [&](const DevMatrix* mats[6], const uint64_t ys[6], int32_t n_mats,
                                 uint64_t x_qs_va, uint64_t x_qd_va, int32_t m_rows,
                                 bool& handled) -> bool {
      handled = false;
      if (m_rows > 4 || n_mats <= 1) return true;
      const int32_t sc_s = mats[0]->sc_stride;
      const int32_t K = mats[0]->cols;
      int32_t total_n = 0;
      for (int32_t i = 0; i < n_mats; ++i) {
        if (!mats[i] || mats[i]->kind != MatKind::Q8Soa || mats[i]->sc_stride != sc_s ||
            mats[i]->cols != K || (mats[i]->rows & 1) != 0) {
          return true;
        }
        total_n += mats[i]->rows;
      }
      handled = true;
      auto g_va = [&](int32_t i) -> uint64_t { return (i < n_mats) ? mats[i]->va : 0ull; };
      auto g_sc = [&](int32_t i) -> uint64_t { return (i < n_mats) ? mats[i]->sc_va : 0ull; };
      auto g_y  = [&](int32_t i) -> uint64_t { return (i < n_mats) ? ys[i] : 0ull; };
      auto g_n  = [&](int32_t i) -> int32_t  { return (i < n_mats) ? mats[i]->rows : 0; };
      return burst.push_args(*mk_.q8_multi_proj, static_cast<uint32_t>((total_n + 7) / 8), 1u, 1u, 128u, 1u, 1u, true, err,
                             g_va(0), g_sc(0), g_y(0), g_n(0),
                             g_va(1), g_sc(1), g_y(1), g_n(1),
                             g_va(2), g_sc(2), g_y(2), g_n(2),
                             g_va(3), g_sc(3), g_y(3), g_n(3),
                             g_va(4), g_sc(4), g_y(4), g_n(4),
                             g_va(5), g_sc(5), g_y(5), g_n(5),
                             sc_s, x_qs_va, x_qd_va, m_rows, K);
    };

    // 1. Embed & replicate to 3 streams
    if (!burst.push_args(*mk_.embed_streams, static_cast<uint32_t>(M), 1u, 1u, 256u, 1u, 1u, true, err,
                         dev_token_embd_, sc_va(sc_.tok_off), sc_va(sc_.streams_off),
                         M, D, S, embed_fmt_)) {
      return false;
    }

    // 2. All trunk blocks
    bool next_attn_preloaded = false;
    bool final_head_preloaded = false;
    const int32_t n_final = out_all_h ? M : std::max(1, n_logit_rows);
    for (int32_t b = 0; b < arch_.n_blocks; ++b) {
      const auto& db = dev_blocks_[static_cast<size_t>(b)];
      const bool dual_shortcut = db.has_moe && db.has_shortcut_moe && (db.hc_moe_read != 0);

      if (!next_attn_preloaded) {
        if (!burst.push_args(*mk_.wide_read_rms, static_cast<uint32_t>(M), 1u, 1u, 256u, 1u, 1u, true, err,
                             sc_va(sc_.streams_off), db.hc_attn_read, db.attn_norm,
                             sc_va(sc_.norm1_f32_off), sc_va(sc_.x_qs_off), sc_va(sc_.x_qd_off),
                             dual_shortcut ? db.hc_moe_read : 0ull,
                             dual_shortcut ? db.ffn_pre_exp_norm : 0ull,
                             dual_shortcut ? sc_va(sc_.norm2_f32_off) : 0ull,
                             dual_shortcut ? sc_va(sc_.x2_qs_off) : 0ull,
                             dual_shortcut ? sc_va(sc_.x2_qd_off) : 0ull,
                             M, D, S, arch_.norm_eps)) {
          return false;
        }
      }
      next_attn_preloaded = false;

      if (db.is_gdp) {
        bool gdp_fused = false;
        const DevMatrix* gdp_mats[6] = {&db.attn_q, &db.attn_k, &db.attn_v,
                                        &db.ssm_alpha, &db.ssm_beta, &db.attn_gate};
        const uint64_t gdp_ys[6] = {sc_va(sc_.q_off), sc_va(sc_.k_off), sc_va(sc_.v_off),
                                    sc_va(sc_.decay_off), sc_va(sc_.beta_off), sc_va(sc_.gate_off)};
        if (!try_emit_q8_multi(gdp_mats, gdp_ys, 6, sc_va(sc_.x_qs_off), sc_va(sc_.x_qd_off), M, gdp_fused)) {
          return false;
        }
        if (!gdp_fused) {
          if (!emit_linear(db.attn_q, sc_va(sc_.norm1_f32_off), sc_va(sc_.x_qs_off), sc_va(sc_.x_qd_off), sc_va(sc_.q_off), M, 0) ||
              !emit_linear(db.attn_k, sc_va(sc_.norm1_f32_off), sc_va(sc_.x_qs_off), sc_va(sc_.x_qd_off), sc_va(sc_.k_off), M, 0) ||
              !emit_linear(db.attn_v, sc_va(sc_.norm1_f32_off), sc_va(sc_.x_qs_off), sc_va(sc_.x_qd_off), sc_va(sc_.v_off), M, 0) ||
              !emit_linear(db.ssm_alpha, sc_va(sc_.norm1_f32_off), sc_va(sc_.x_qs_off), sc_va(sc_.x_qd_off), sc_va(sc_.decay_off), M, 0) ||
              !emit_linear(db.ssm_beta, sc_va(sc_.norm1_f32_off), sc_va(sc_.x_qs_off), sc_va(sc_.x_qd_off), sc_va(sc_.beta_off), M, 0) ||
              !emit_linear(db.attn_gate, sc_va(sc_.norm1_f32_off), sc_va(sc_.x_qs_off), sc_va(sc_.x_qd_off), sc_va(sc_.gate_off), M, 0)) {
            return false;
          }
        }
        const size_t ns_ptrs = static_cast<size_t>(max_slots());
        const uint64_t ssm_va = sl.gdp_ssm_buf.gpu_addr + static_cast<size_t>(db.gdp_idx) * gdp_ssm_layer_bytes_;
        const uint64_t conv_va = sl.gdp_conv_buf.gpu_addr + static_cast<size_t>(db.gdp_idx) * gdp_conv_layer_bytes_;
        const int32_t q_dim_gdp = arch_.gdp_n_v_heads * 128;
        const int32_t k_dim_gdp = arch_.gdp_num_householder * arch_.gdp_n_v_heads * 128;
        const int32_t v_dim_gdp = arch_.gdp_num_householder * arch_.gdp_n_v_heads * 64;
        const size_t total_conv_bytes =
            static_cast<size_t>(M) * static_cast<size_t>(q_dim_gdp + k_dim_gdp + v_dim_gdp) * sizeof(uint16_t);
        const bool use_parallel_gdp =
            (!is_multi && M >= 16 && !record_gdp_trace && arch_.gdp_num_householder <= 4 &&
             total_conv_bytes <= moe_act_bytes_);
        if (is_multi) {
          const uint64_t c_ptrs_va = sc_va(sc_.slot_conv_ptrs_off) + static_cast<size_t>(db.gdp_idx) * ns_ptrs * sizeof(uint64_t);
          const uint64_t s_ptrs_va = sc_va(sc_.slot_ssm_ptrs_off) + static_cast<size_t>(db.gdp_idx) * ns_ptrs * sizeof(uint64_t);
          if (!burst.push_args(*mk_.gdp_step_slots, static_cast<uint32_t>(arch_.gdp_n_v_heads),
                               static_cast<uint32_t>(M), 1u, 256u, 1u, 1u, true, err,
                               sc_va(sc_.q_off), sc_va(sc_.k_off), sc_va(sc_.v_off),
                               sc_va(sc_.decay_off), sc_va(sc_.beta_off), sc_va(sc_.gate_off),
                               db.ssm_conv1d, db.ssm_a, db.ssm_dt_bias, db.ssm_norm,
                               c_ptrs_va, s_ptrs_va,
                               sc_va(sc_.attn_out_off), sc_va(sc_.x_qs_off), sc_va(sc_.x_qd_off),
                               M, arch_.gdp_n_v_heads, arch_.gdp_num_householder,
                               arch_.gdp_has_decay_min ? 1 : 0, arch_.gdp_decay_min, arch_.norm_eps)) {
            return false;
          }
        } else if (use_parallel_gdp) {
          const uint64_t q_conv_va = sc_va(sc_.moe_act_off);
          const uint64_t k_conv_va = q_conv_va + static_cast<size_t>(M) * q_dim_gdp * sizeof(uint16_t);
          const uint64_t v_conv_va = k_conv_va + static_cast<size_t>(M) * k_dim_gdp * sizeof(uint16_t);
          if (!burst.push_args(*mk_.gdp_prefill_conv, static_cast<uint32_t>(arch_.gdp_n_v_heads),
                               static_cast<uint32_t>((M + 15) / 16), 1u, 128u, 1u, 1u, true, err,
                               sc_va(sc_.q_off), sc_va(sc_.k_off), sc_va(sc_.v_off),
                               db.ssm_conv1d, conv_va, q_conv_va, k_conv_va, v_conv_va,
                               M, arch_.gdp_n_v_heads, arch_.gdp_num_householder) ||
              !burst.push_args(*mk_.gdp_prefill_recur, static_cast<uint32_t>(arch_.gdp_n_v_heads),
                               4u, 1u, 128u, 1u, 1u, true, err,
                               sc_va(sc_.q_off), sc_va(sc_.k_off), sc_va(sc_.v_off),
                               q_conv_va, k_conv_va, v_conv_va,
                               sc_va(sc_.decay_off), sc_va(sc_.beta_off), db.ssm_a, db.ssm_dt_bias,
                               conv_va, ssm_va, sc_va(sc_.attn_out_off),
                               M, arch_.gdp_n_v_heads, arch_.gdp_num_householder,
                               arch_.gdp_has_decay_min ? 1 : 0, arch_.gdp_decay_min) ||
              !burst.push_args(*mk_.gdp_norm_gate_quant, static_cast<uint32_t>(arch_.gdp_n_v_heads),
                               static_cast<uint32_t>(M), 1u, 64u, 1u, 1u, true, err,
                               sc_va(sc_.attn_out_off), sc_va(sc_.gate_off), db.ssm_norm,
                               sc_va(sc_.attn_out_off), sc_va(sc_.x_qs_off), sc_va(sc_.x_qd_off),
                               M, arch_.gdp_n_v_heads, arch_.norm_eps)) {
            return false;
          }
        } else {
          const uint64_t ssm_tr_va = record_gdp_trace
              ? (m_gdp_ssm_trace_buf_.gpu_addr + static_cast<size_t>(db.gdp_idx) * 4u * gdp_ssm_layer_bytes_)
              : 0ull;
          const uint64_t conv_tr_va = record_gdp_trace
              ? (m_gdp_conv_trace_buf_.gpu_addr + static_cast<size_t>(db.gdp_idx) * 4u * gdp_conv_layer_bytes_)
              : 0ull;
          if (!burst.push_args(*mk_.gdp_step, static_cast<uint32_t>(arch_.gdp_n_v_heads), 1u, 1u, 256u, 1u, 1u, true, err,
                               sc_va(sc_.q_off), sc_va(sc_.k_off), sc_va(sc_.v_off),
                               sc_va(sc_.decay_off), sc_va(sc_.beta_off), sc_va(sc_.gate_off),
                               db.ssm_conv1d, db.ssm_a, db.ssm_dt_bias, db.ssm_norm,
                               conv_va, ssm_va, sc_va(sc_.attn_out_off),
                               sc_va(sc_.x_qs_off), sc_va(sc_.x_qd_off),
                               ssm_tr_va, conv_tr_va,
                               M, arch_.gdp_n_v_heads, arch_.gdp_num_householder,
                               arch_.gdp_has_decay_min ? 1 : 0, arch_.gdp_decay_min, arch_.norm_eps)) {
            return false;
          }
        }
        if (!emit_linear(db.attn_out, sc_va(sc_.attn_out_off), sc_va(sc_.x_qs_off), sc_va(sc_.x_qd_off),
                         sc_va(sc_.upd1_off), M, 0)) {
          return false;
        }
      } else {
        // DSA Sparse MQA-256
        bool dsa_fused = false;
        const DevMatrix* dsa_mats[6] = {&db.attn_q, &db.attn_k, &db.attn_v,
                                        db.has_dsa_indexer ? &db.idx_k : nullptr, nullptr, nullptr};
        const uint64_t dsa_ys[6] = {sc_va(sc_.q_off), sc_va(sc_.k_off), sc_va(sc_.v_off),
                                    sc_va(sc_.idx_k_off), 0ull, 0ull};
        if (!try_emit_q8_multi(dsa_mats, dsa_ys, db.has_dsa_indexer ? 4 : 3,
                               sc_va(sc_.x_qs_off), sc_va(sc_.x_qd_off), M, dsa_fused)) {
          return false;
        }
        if (!dsa_fused) {
          if (!emit_linear(db.attn_q, sc_va(sc_.norm1_f32_off), sc_va(sc_.x_qs_off), sc_va(sc_.x_qd_off), sc_va(sc_.q_off), M, 0) ||
              !emit_linear(db.attn_k, sc_va(sc_.norm1_f32_off), sc_va(sc_.x_qs_off), sc_va(sc_.x_qd_off), sc_va(sc_.k_off), M, 0) ||
              !emit_linear(db.attn_v, sc_va(sc_.norm1_f32_off), sc_va(sc_.x_qs_off), sc_va(sc_.x_qd_off), sc_va(sc_.v_off), M, 0)) {
            return false;
          }
          if (db.has_dsa_indexer &&
              !emit_linear(db.idx_k, sc_va(sc_.norm1_f32_off), sc_va(sc_.x_qs_off), sc_va(sc_.x_qd_off), sc_va(sc_.idx_k_off), M, 0)) {
            return false;
          }
        }
        const uint64_t slot_c_ptrs_va = sc_va(sc_.slot_k_ptrs_off);
        if (is_multi) {
          if (!burst.push_args(*mk_.mqa_kv_write_slots, static_cast<uint32_t>(M), 1u, 1u, 256u, 1u, 1u, true, err,
                               sc_va(sc_.k_off), sc_va(sc_.v_off), slot_c_ptrs_va, sc_va(sc_.slot_pos_arr_off),
                               db.dsa_idx, m_chunk_layer_bytes_, m_kv_half_bytes_,
                               m_kv_chunk_shift_, m_kv_chunk_mask_, M)) {
            return false;
          }
        } else {
          if (!burst.push_args(*mk_.mqa_kv_write, static_cast<uint32_t>(M), 1u, 1u, 256u, 1u, 1u, true, err,
                               sc_va(sc_.k_off), sc_va(sc_.v_off), sl.chunk_ptrs_buf.gpu_addr,
                               db.dsa_idx, m_chunk_layer_bytes_, m_kv_half_bytes_,
                               m_kv_chunk_shift_, m_kv_chunk_mask_, pos0, M)) {
            return false;
          }
        }

        uint64_t topk_va = 0ull;
        if (db.has_dsa_indexer) {
          if (is_multi) {
            if (!burst.push_args(*mk_.idx_k_write_slots, static_cast<uint32_t>(M), 1u, 1u, 256u, 1u, 1u, true, err,
                                 sc_va(sc_.idx_k_off), db.idx_k_norm_w, db.idx_k_norm_b,
                                 slot_c_ptrs_va, sc_va(sc_.slot_pos_arr_off),
                                 db.dsa_idx, m_chunk_layer_bytes_, m_kv_half_bytes_,
                                 m_kv_chunk_shift_, m_kv_chunk_mask_, M, arch_.dsa_head_dim, arch_.dsa_norm_eps)) {
              return false;
            }
          } else {
            if (!burst.push_args(*mk_.layernorm, static_cast<uint32_t>(M), 1u, 1u, 256u, 1u, 1u, true, err,
                                 sc_va(sc_.idx_k_off), db.idx_k_norm_w, db.idx_k_norm_b, 0ull,
                                 sl.chunk_ptrs_buf.gpu_addr, db.dsa_idx, m_chunk_layer_bytes_, m_kv_half_bytes_,
                                 m_kv_chunk_shift_, m_kv_chunk_mask_, pos0, M, arch_.dsa_head_dim, arch_.dsa_norm_eps)) {
              return false;
            }
          }
          const bool need_sparse = is_multi ? (n_sparse_slots > 0) : (pos0 + M > arch_.dsa_topk);
          if (need_sparse) {
            const float w_scale = 1.0f / std::sqrt(static_cast<float>(arch_.dsa_head_dim * arch_.dsa_n_heads));
            if (!burst.push_args(*mk_.layernorm, static_cast<uint32_t>(M), 1u, 1u, 256u, 1u, 1u, true, err,
                                 sc_va(sc_.norm1_f32_off), db.idx_q_norm_w, db.idx_q_norm_b, sc_va(sc_.idx_qnorm_off),
                                 0ull, 0, size_t{0}, size_t{0}, 0, 0, 0, M, D, arch_.dsa_norm_eps) ||
                !emit_quant(sc_va(sc_.idx_qnorm_off), sc_va(sc_.x_qs_off), sc_va(sc_.x_qd_off), M, D) ||
                !emit_linear(db.idx_q_b, sc_va(sc_.idx_qnorm_off), sc_va(sc_.x_qs_off), sc_va(sc_.x_qd_off),
                             sc_va(sc_.idx_q_off), M, 0) ||
                !emit_quant(sc_va(sc_.norm1_f32_off), sc_va(sc_.x_qs_off), sc_va(sc_.x_qd_off), M, D) ||
                !emit_linear(db.idx_proj, sc_va(sc_.norm1_f32_off), sc_va(sc_.x_qs_off), sc_va(sc_.x_qd_off),
                             sc_va(sc_.idx_w_off), M, 0)) {
              return false;
            }
            if (is_multi) {
              const uint32_t t_groups = std::min<uint32_t>(1024u, static_cast<uint32_t>((max_sparse_seq + 7) / 8));
              if (!burst.push_args(*mk_.dsa_scores_slots, t_groups, static_cast<uint32_t>(n_sparse_slots), 1u, 256u, 1u, 1u, true, err,
                                   sc_va(sc_.idx_q_off), sc_va(sc_.idx_w_off), slot_c_ptrs_va,
                                   sc_va(sc_.slot_pos_arr_off), sc_va(sc_.slot_sparse_ids_off), m_idx_scores_buf_.gpu_addr,
                                   db.dsa_idx, m_chunk_layer_bytes_, m_kv_half_bytes_,
                                   m_kv_chunk_shift_, m_kv_chunk_mask_,
                                   n_sparse_slots, max_sparse_seq, w_scale, static_cast<int32_t>(t_groups)) ||
                  !emit_gpu_topk(sc_va(sc_.slot_sparse_seq_lens_off), n_sparse_slots, max_sparse_seq) ||
                  !burst.push_args(*mk_.dsa_topk_emit, 1u, static_cast<uint32_t>(n_sparse_slots), 1u, 256u, 1u, 1u, true, err,
                                   m_idx_scores_buf_.gpu_addr, sc_va(sc_.slot_sparse_seq_lens_off),
                                   sc_va(sc_.dsa_topk_state_off), sc_va(sc_.idx_topk_off),
                                   max_sparse_seq, arch_.dsa_topk)) {
                return false;
              }
            } else {
              const int32_t kv_stride = pos0 + M;
              const size_t row_bytes = static_cast<size_t>(kv_stride) * sizeof(float);
              const int32_t tile_rows = std::max<int32_t>(
                  1, std::min<int32_t>(M, std::min<int32_t>(kMetalMaxTopkTileRows,
                                                            static_cast<int32_t>(kMetalMaxIdxScoresBytes / row_bytes))));
              for (int32_t toff = 0; toff < M; toff += tile_rows) {
                const int32_t nt = std::min(tile_rows, M - toff);
                const int32_t tile_kv = pos0 + toff + nt;
                const uint32_t t_groups = std::min<uint32_t>(1024u, static_cast<uint32_t>((tile_kv + 7) / 8));
                const uint64_t q_tile_va = sc_va(sc_.idx_q_off) + static_cast<size_t>(toff) * 512u * sizeof(float);
                const uint64_t w_tile_va = sc_va(sc_.idx_w_off) + static_cast<size_t>(toff) * 4u * sizeof(float);
                const uint64_t sl_tile_va = sc_va(sc_.dsa_topk_seq_lens_off) + static_cast<size_t>(toff) * sizeof(int32_t);
                const uint64_t tk_out_va = sc_va(sc_.idx_topk_off) +
                                           static_cast<size_t>(toff) * static_cast<size_t>(arch_.dsa_topk) * sizeof(int32_t);
                if (!burst.push_args(*mk_.dsa_scores_tile, t_groups, static_cast<uint32_t>((nt + 7) / 8), 1u, 256u, 1u, 1u, true, err,
                                     q_tile_va, w_tile_va, sl.chunk_ptrs_buf.gpu_addr, m_idx_scores_buf_.gpu_addr,
                                     db.dsa_idx, m_chunk_layer_bytes_, m_kv_half_bytes_,
                                     m_kv_chunk_shift_, m_kv_chunk_mask_,
                                     nt, pos0 + toff, tile_kv, w_scale, static_cast<int32_t>(t_groups)) ||
                    !emit_gpu_topk(sl_tile_va, nt, tile_kv) ||
                    !burst.push_args(*mk_.dsa_topk_emit, 1u, static_cast<uint32_t>(nt), 1u, 256u, 1u, 1u, true, err,
                                     m_idx_scores_buf_.gpu_addr, sl_tile_va, sc_va(sc_.dsa_topk_state_off),
                                     tk_out_va, tile_kv, arch_.dsa_topk)) {
                  return false;
                }
              }
            }
            topk_va = sc_va(sc_.idx_topk_off);
          }
        }
        if (is_multi) {
          if (!burst.push_args(*mk_.mqa_slots_attn, static_cast<uint32_t>(M), 1u, 1u, 128u, 1u, 1u, true, err,
                               sc_va(sc_.q_off), slot_c_ptrs_va, sc_va(sc_.slot_pos_arr_off),
                               topk_va, sc_va(sc_.slot_topk_row_arr_off), sc_va(sc_.attn_out_off),
                               db.dsa_idx, m_chunk_layer_bytes_, m_kv_half_bytes_,
                               m_kv_chunk_shift_, m_kv_chunk_mask_, M, arch_.n_heads, arch_.dsa_topk)) {
            return false;
          }
        } else {
          if (!burst.push_args(*mk_.mqa_attn, static_cast<uint32_t>(M), 1u, 1u, 128u, 1u, 1u, true, err,
                               sc_va(sc_.q_off), sl.chunk_ptrs_buf.gpu_addr, topk_va, sc_va(sc_.attn_out_off),
                               db.dsa_idx, m_chunk_layer_bytes_, m_kv_half_bytes_,
                               m_kv_chunk_shift_, m_kv_chunk_mask_, M, arch_.n_heads, pos0, 0, arch_.dsa_topk)) {
            return false;
          }
        }
        const int32_t qdim = arch_.n_heads * arch_.head_dim;
        if (!emit_quant(sc_va(sc_.attn_out_off), sc_va(sc_.x_qs_off), sc_va(sc_.x_qd_off), M, qdim) ||
            !emit_linear(db.attn_out, sc_va(sc_.attn_out_off), sc_va(sc_.x_qs_off), sc_va(sc_.x_qd_off),
                         sc_va(sc_.upd1_off), M, 0)) {
          return false;
        }
      }

      if (db.has_dense_ffn || db.has_moe) {
        if (!burst.push_args(*mk_.wide_write_read_rms, static_cast<uint32_t>(M), 1u, 1u, 256u, 1u, 1u, true, err,
                             sc_va(sc_.streams_off), sc_va(sc_.upd1_off), 0ull,
                             db.hc_attn_write, db.hc_attn_mix, db.hc_ffn_read, db.ffn_norm,
                             sc_va(sc_.norm1_f32_off), sc_va(sc_.x_qs_off), sc_va(sc_.x_qd_off),
                             0ull, 0ull, 0ull, 0ull, 0ull,
                             M, D, S, arch_.norm_eps)) {
          return false;
        }
      } else {
        if (!burst.push_args(*mk_.wide_write, static_cast<uint32_t>((D + 255) / 256), static_cast<uint32_t>(M), 1u,
                             256u, 1u, 1u, true, err,
                             sc_va(sc_.streams_off), sc_va(sc_.upd1_off), 0ull,
                             db.hc_attn_write, db.hc_attn_mix, M, D, S)) {
          return false;
        }
      }

      auto emit_ffn_write_and_next = [&](uint64_t ffn_upd2_va) -> bool {
        if (b + 1 < arch_.n_blocks) {
          const auto& nb = dev_blocks_[static_cast<size_t>(b + 1)];
          const bool nxt_dual = nb.has_moe && nb.has_shortcut_moe && (nb.hc_moe_read != 0);
          next_attn_preloaded = true;
          return burst.push_args(*mk_.wide_write_read_rms, static_cast<uint32_t>(M), 1u, 1u, 256u, 1u, 1u, true, err,
                                 sc_va(sc_.streams_off), sc_va(sc_.upd1_off), ffn_upd2_va,
                                 db.hc_ffn_write, db.hc_ffn_mix, nb.hc_attn_read, nb.attn_norm,
                                 sc_va(sc_.norm1_f32_off), sc_va(sc_.x_qs_off), sc_va(sc_.x_qd_off),
                                 nxt_dual ? nb.hc_moe_read : 0ull,
                                 nxt_dual ? nb.ffn_pre_exp_norm : 0ull,
                                 nxt_dual ? sc_va(sc_.norm2_f32_off) : 0ull,
                                 nxt_dual ? sc_va(sc_.x2_qs_off) : 0ull,
                                 nxt_dual ? sc_va(sc_.x2_qd_off) : 0ull,
                                 M, D, S, arch_.norm_eps);
        }
        if (n_final == M) {
          final_head_preloaded = true;
          return burst.push_args(*mk_.wide_write_read_rms, static_cast<uint32_t>(M), 1u, 1u, 256u, 1u, 1u, true, err,
                                 sc_va(sc_.streams_off), sc_va(sc_.upd1_off), ffn_upd2_va,
                                 db.hc_ffn_write, db.hc_ffn_mix, dev_hc_head_read_, dev_output_norm_,
                                 sc_va(sc_.norm1_f32_off), sc_va(sc_.x_qs_off), sc_va(sc_.x_qd_off),
                                 0ull, 0ull, 0ull, 0ull, 0ull,
                                 M, D, S, arch_.norm_eps);
        }
        return burst.push_args(*mk_.wide_write, static_cast<uint32_t>((D + 255) / 256), static_cast<uint32_t>(M), 1u,
                               256u, 1u, 1u, true, err,
                               sc_va(sc_.streams_off), sc_va(sc_.upd1_off), ffn_upd2_va,
                               db.hc_ffn_write, db.hc_ffn_mix, M, D, S);
      };

      if (db.has_dense_ffn) {
        const int32_t H_ffn = db.ffn_up.rows;
        if (!emit_linear(db.ffn_up, sc_va(sc_.norm1_f32_off), sc_va(sc_.x_qs_off), sc_va(sc_.x_qd_off),
                         sc_va(sc_.ffn_h_off), M, 0) ||
            !burst.push_args(*mk_.clamped_relu2, static_cast<uint32_t>(M), 1u, 1u, 256u, 1u, 1u, true, err,
                             sc_va(sc_.ffn_h_off), sc_va(sc_.ffn_h_off), sc_va(sc_.x_qs_off), sc_va(sc_.x_qd_off),
                             M, H_ffn, arch_.clamp_scale) ||
            !emit_linear(db.ffn_down, sc_va(sc_.ffn_h_off), sc_va(sc_.x_qs_off), sc_va(sc_.x_qd_off),
                         sc_va(sc_.upd1_off), M, 0) ||
            !emit_ffn_write_and_next(0ull)) {
          return false;
        }
      } else if (db.has_moe) {
        const int32_t H_sh = db.ffn_up_shexp.rows;
        const uint64_t r_f32 = dual_shortcut ? sc_va(sc_.norm2_f32_off) : sc_va(sc_.norm1_f32_off);
        const uint64_t r_qs = dual_shortcut ? sc_va(sc_.x2_qs_off) : sc_va(sc_.x_qs_off);
        const uint64_t r_qd = dual_shortcut ? sc_va(sc_.x2_qd_off) : sc_va(sc_.x_qd_off);
        const int32_t L = arch_.moe_latent_dim;
        const int32_t H_exp = arch_.expert_hidden_dim;
        if (!emit_linear(db.ffn_up_shexp, sc_va(sc_.norm1_f32_off), sc_va(sc_.x_qs_off), sc_va(sc_.x_qd_off),
                         sc_va(sc_.ffn_h_off), M, 0) ||
            !emit_linear(db.ffn_gate_inp, r_f32, r_qs, r_qd, sc_va(sc_.router_logits_off), M, 0) ||
            !emit_linear(db.ffn_latent_down, r_f32, r_qs, r_qd, sc_va(sc_.lat_in_off), M, 0) ||
            !burst.push_args(*mk_.clamped_relu2, static_cast<uint32_t>(M), 1u, 1u, 256u, 1u, 1u, true, err,
                             sc_va(sc_.ffn_h_off), sc_va(sc_.ffn_h_off), sc_va(sc_.x_qs_off), sc_va(sc_.x_qd_off),
                             M, H_sh, arch_.clamp_scale) ||
            !burst.push_args(*mk_.router_topk, static_cast<uint32_t>(M), 1u, 1u, 256u, 1u, 1u, true, err,
                             sc_va(sc_.router_logits_off), db.ffn_exp_probs_b,
                             sc_va(sc_.topk_ids_off), sc_va(sc_.topk_w_off),
                             M, arch_.n_experts, arch_.top_k, arch_.routed_scale,
                             arch_.router_bias_in_score_space ? 1 : 0) ||
            !emit_linear(db.ffn_down_shexp, sc_va(sc_.ffn_h_off), sc_va(sc_.x_qs_off), sc_va(sc_.x_qd_off),
                         sc_va(sc_.upd1_off), M, 0)) {
          return false;
        }
        if (M >= 8) {
          if (!burst.push_args(*mk_.moe_group_sort, 1u, 1u, 1u, 256u, 1u, 1u, true, err,
                               sc_va(sc_.topk_ids_off), sc_va(sc_.topk_w_off),
                               sc_va(sc_.moe_goff_off), sc_va(sc_.moe_gm_off),
                               sc_va(sc_.moe_gslot_off), sc_va(sc_.moe_gw_off),
                               M, arch_.n_experts, arch_.top_k) ||
              !burst.push_args(*mk_.moe_w1_grouped, static_cast<uint32_t>((H_exp + 63) / 64),
                               static_cast<uint32_t>(arch_.n_experts), 1u, 256u, 1u, 1u, true, err,
                               db.ffn_up_exps.qs_va, db.ffn_up_exps.sc_va,
                               db.ffn_up_exps.qs_exp_stride, db.ffn_up_exps.sc_exp_stride,
                               db.ffn_up_exps.sc_row_stride,
                               sc_va(sc_.lat_in_off), sc_va(sc_.moe_goff_off),
                               sc_va(sc_.moe_gm_off), sc_va(sc_.moe_gslot_off), sc_va(sc_.moe_act_off),
                               arch_.top_k, H_exp, L, arch_.clamp_scale) ||
              !burst.push_args(*mk_.moe_w2_grouped, static_cast<uint32_t>((L + 63) / 64),
                               static_cast<uint32_t>(arch_.n_experts), 1u, 256u, 1u, 1u, true, err,
                               db.ffn_down_exps.qs_va, db.ffn_down_exps.sc_va,
                               db.ffn_down_exps.qs_exp_stride, db.ffn_down_exps.sc_exp_stride,
                               db.ffn_down_exps.sc_row_stride,
                               sc_va(sc_.moe_act_off), sc_va(sc_.moe_goff_off),
                               sc_va(sc_.moe_gm_off), sc_va(sc_.moe_gslot_off), sc_va(sc_.moe_gw_off),
                               sc_va(sc_.moe_lat_part_off), arch_.top_k, L, H_exp)) {
            return false;
          }
        } else {
          if (!burst.push_args(*mk_.moe_w1, static_cast<uint32_t>((H_exp + 31) / 32),
                               static_cast<uint32_t>(arch_.top_k), static_cast<uint32_t>(M),
                               128u, 1u, 1u, true, err,
                               db.ffn_up_exps.qs_va, db.ffn_up_exps.sc_va,
                               db.ffn_up_exps.qs_exp_stride, db.ffn_up_exps.sc_exp_stride,
                               db.ffn_up_exps.sc_row_stride,
                               sc_va(sc_.lat_in_off), sc_va(sc_.topk_ids_off), sc_va(sc_.moe_act_off),
                               M, arch_.top_k, H_exp, L, arch_.clamp_scale) ||
              !burst.push_args(*mk_.moe_w2, static_cast<uint32_t>((L + 7) / 8),
                               static_cast<uint32_t>(arch_.top_k), static_cast<uint32_t>(M),
                               128u, 1u, 1u, true, err,
                               db.ffn_down_exps.qs_va, db.ffn_down_exps.sc_va,
                               db.ffn_down_exps.qs_exp_stride, db.ffn_down_exps.sc_exp_stride,
                               db.ffn_down_exps.sc_row_stride,
                               sc_va(sc_.moe_act_off), sc_va(sc_.topk_ids_off), sc_va(sc_.topk_w_off),
                               sc_va(sc_.moe_lat_part_off), M, arch_.top_k, L, H_exp)) {
            return false;
          }
        }
        if (!burst.push_args(*mk_.moe_reduce_rmsnorm, static_cast<uint32_t>(M), 1u, 1u, 256u, 1u, 1u, true, err,
                             sc_va(sc_.moe_lat_part_off), db.ffn_routed_norm, sc_va(sc_.lat_out_off),
                             sc_va(sc_.x_qs_off), sc_va(sc_.x_qd_off),
                             M, arch_.top_k, L, arch_.norm_eps) ||
            !emit_linear(db.ffn_latent_up, sc_va(sc_.lat_out_off), sc_va(sc_.x_qs_off), sc_va(sc_.x_qd_off),
                         sc_va(sc_.upd2_off), M, 0) ||
            !emit_ffn_write_and_next(sc_va(sc_.upd2_off))) {
          return false;
        }
      }
    }

    // 3. Final wide-residual readout + output_norm
    const int32_t row_start = M - n_final;
    const uint64_t final_streams_va =
        sc_va(sc_.streams_off) + static_cast<size_t>(row_start) * S * D * sizeof(float);
    if (!final_head_preloaded) {
      if (!burst.push_args(*mk_.wide_read_rms, static_cast<uint32_t>(n_final), 1u, 1u, 256u, 1u, 1u, true, err,
                           final_streams_va, dev_hc_head_read_, dev_output_norm_,
                           sc_va(sc_.norm1_f32_off), sc_va(sc_.x_qs_off), sc_va(sc_.x_qd_off),
                           0ull, 0ull, 0ull, 0ull, 0ull,
                           n_final, D, S, arch_.norm_eps)) {
        return false;
      }
    }
    if (n_logit_rows > 0) {
      const int32_t logit_row_off = n_final - n_logit_rows;
      const uint64_t ln_f32 = sc_va(sc_.norm1_f32_off) + static_cast<size_t>(logit_row_off) * D * sizeof(float);
      const uint64_t ln_qs  = sc_va(sc_.x_qs_off) + static_cast<size_t>(logit_row_off) * D;
      const uint64_t ln_qd  = sc_va(sc_.x_qd_off) + static_cast<size_t>(logit_row_off) * (D / 32) * sizeof(float);
      if (!emit_linear(dev_output_w_, ln_f32, ln_qs, ln_qd, m_logits_buf_.gpu_addr, n_logit_rows, 0) ||
          !burst.push_args(*mk_.argmax_f32, static_cast<uint32_t>(n_logit_rows), 1u, 1u, 256u, 1u, 1u, true, err,
                           m_logits_buf_.gpu_addr, sc_va(sc_.argmax_off), n_logit_rows, arch_.vocab_size)) {
        return false;
      }
    }

    if (!burst.submit_and_wait(err)) return false;
    std::atomic_thread_fence(std::memory_order_acquire);

    const float* final_h_ptr = reinterpret_cast<const float*>(m_scratch_buf_.host_bytes() + sc_.norm1_f32_off);
    if (is_multi) {
      out_argmax.resize(static_cast<size_t>(M));
      std::memcpy(out_argmax.data(), m_scratch_buf_.host_bytes() + sc_.argmax_off,
                  static_cast<size_t>(M) * sizeof(int32_t));
      if (out_all_logits) out_all_logits->resize(static_cast<size_t>(M));
      for (int32_t i = 0; i < M; ++i) {
        auto& ms = mslots_[static_cast<size_t>(multi_slots[static_cast<size_t>(i)])];
        std::memcpy(ms.trunk_last_h.data(),
                    final_h_ptr + static_cast<size_t>(i) * D,
                    static_cast<size_t>(D) * sizeof(float));
        if (out_all_logits) {
          auto& dst = (*out_all_logits)[static_cast<size_t>(i)];
          dst.resize(static_cast<size_t>(arch_.vocab_size));
          const float* row = static_cast<const float*>(m_logits_buf_.host_ptr) +
                             static_cast<size_t>(i) * arch_.vocab_size;
          std::memcpy(dst.data(), row, static_cast<size_t>(arch_.vocab_size) * sizeof(float));
        }
        ms.cur_pos += 1;
        ms.mtp_pos = std::max(0, ms.cur_pos - 1);
      }
      return true;
    }
    if (out_all_h) {
      out_all_h->insert(out_all_h->end(), final_h_ptr, final_h_ptr + static_cast<size_t>(M) * D);
    }
    std::memcpy(sl.trunk_last_h.data(),
                final_h_ptr + static_cast<size_t>(n_final - 1) * D,
                static_cast<size_t>(D) * sizeof(float));
    out_argmax.resize(static_cast<size_t>(n_logit_rows));
    if (n_logit_rows > 0) {
      std::memcpy(out_argmax.data(), m_scratch_buf_.host_bytes() + sc_.argmax_off,
                  static_cast<size_t>(n_logit_rows) * sizeof(int32_t));
      if (out_last_logits) {
        out_last_logits->resize(static_cast<size_t>(arch_.vocab_size));
        const float* last_row = static_cast<const float*>(m_logits_buf_.host_ptr) +
                                static_cast<size_t>(n_logit_rows - 1) * arch_.vocab_size;
        std::memcpy(out_last_logits->data(), last_row,
                    static_cast<size_t>(arch_.vocab_size) * sizeof(float));
      }
    }
    sl.cur_pos += M;
    return true;
  }

  bool forward_mtp_one(
      int32_t tok_id, int32_t m_pos, bool from_trunk_h, int32_t& out_tok, std::string& err) {
    return forward_mtp_one_impl_metal(tok_id, m_pos, from_trunk_h, nullptr, true, out_tok, err);
  }

  bool forward_mtp_one_ext(
      int32_t tok_id, int32_t m_pos, const float* ext_h, bool compute_logits, int32_t& out_tok, std::string& err) {
    return forward_mtp_one_impl_metal(tok_id, m_pos, false, ext_h, compute_logits, out_tok, err);
  }

  bool forward_mtp_one_impl_metal(
      int32_t tok_id, int32_t m_pos, bool from_trunk_h, const float* ext_h,
      bool compute_logits, int32_t& out_tok, std::string& err) {
    auto& sl = mslots_[static_cast<size_t>(active_slot_)];
    if (!ensure_slot_gdp_backed_metal(sl, err)) return false;
    if (!ensure_dsa_kv_backed_metal(sl, m_pos + 1, err)) return false;
    const auto& db = dev_blocks_[static_cast<size_t>(arch_.n_blocks)];
    const int32_t D = arch_.dim;
    const int32_t L = arch_.moe_latent_dim;
    const int32_t H_exp = arch_.expert_hidden_dim;
    const int32_t H_sh = db.ffn_up_shexp.rows;

    *reinterpret_cast<int32_t*>(m_scratch_buf_.host_bytes() + sc_.tok_off) = tok_id;
    if (ext_h) {
      std::memcpy(m_scratch_buf_.host_bytes() + sc_.mtp_last_h_off, ext_h, static_cast<size_t>(D) * sizeof(float));
    } else if (from_trunk_h) {
      std::memcpy(m_scratch_buf_.host_bytes() + sc_.trunk_last_h_off, sl.trunk_last_h.data(), static_cast<size_t>(D) * sizeof(float));
    } else {
      std::memcpy(m_scratch_buf_.host_bytes() + sc_.mtp_last_h_off, sl.mtp_last_h.data(), static_cast<size_t>(D) * sizeof(float));
    }
    std::atomic_thread_fence(std::memory_order_release);

    const int32_t win_start = std::max<int32_t>(sl.mtp_valid_start, m_pos + 1 - arch_.dsa_topk);
    const uint64_t h_in_va = from_trunk_h ? (m_scratch_buf_.gpu_addr + sc_.trunk_last_h_off)
                                          : (m_scratch_buf_.gpu_addr + sc_.mtp_last_h_off);
    auto sc_va = [&](size_t off) -> uint64_t { return m_scratch_buf_.gpu_addr + off; };

    catalyst_metal::MetalBurstBuilder burst(metal_dev_);
    if (!burst.begin(err)) return false;

    auto emit_lin1 = [&](const DevMatrix& mat, uint64_t xf, uint64_t xq, uint64_t xd, uint64_t y,
                         int32_t add_r) -> bool {
      if (mat.kind == MatKind::Q8Soa) {
        return burst.push_args(*mk_.q8_gemv_m1, static_cast<uint32_t>((mat.rows + 7) / 8), 1u, 1u, 128u, 1u, 1u, true, err,
                               mat.va, mat.sc_va, mat.sc_stride, xq, xd, y, 1, mat.rows, mat.cols, add_r);
      }
      const int32_t wf = (mat.kind == MatKind::F32) ? 0 : ((mat.kind == MatKind::F16) ? 1 : 2);
      return burst.push_args(*mk_.dense_gemv_any, static_cast<uint32_t>((mat.rows + 7) / 8), 1u, 1u, 128u, 1u, 1u, true, err,
                             mat.va, xf, y, 1, mat.rows, mat.cols, wf, add_r);
    };

    if (!burst.push_args(*mk_.embed_streams, 1u, 1u, 1u, 256u, 1u, 1u, true, err,
                         dev_token_embd_, sc_va(sc_.tok_off), sc_va(sc_.upd1_off), 1, D, 1, embed_fmt_) ||
        !burst.push_args(*mk_.mtp_concat_norm, 1u, 1u, 1u, 256u, 1u, 1u, true, err,
                         sc_va(sc_.upd1_off), h_in_va, db.nextn_enorm, db.nextn_hnorm,
                         sc_va(sc_.mtp_cat_off), sc_va(sc_.x_qs_off), sc_va(sc_.x_qd_off),
                         1, D, arch_.norm_eps) ||
        !emit_lin1(db.nextn_eh_proj, sc_va(sc_.mtp_cat_off), sc_va(sc_.x_qs_off), sc_va(sc_.x_qd_off),
                   sc_va(sc_.mtp_res_off), 0) ||
        !burst.push_args(*mk_.rms_norm, 1u, 1u, 1u, 256u, 1u, 1u, true, err,
                         sc_va(sc_.mtp_res_off), 0ull, 0ull, db.attn_norm,
                         sc_va(sc_.norm1_f32_off), sc_va(sc_.x_qs_off), sc_va(sc_.x_qd_off),
                         1, D, arch_.norm_eps)) {
      return false;
    }
    if (db.has_shortcut_moe) {
      if (!burst.push_args(*mk_.rms_norm, 1u, 1u, 1u, 256u, 1u, 1u, true, err,
                           sc_va(sc_.mtp_res_off), 0ull, 0ull, db.ffn_pre_exp_norm,
                           sc_va(sc_.norm2_f32_off), sc_va(sc_.x2_qs_off), sc_va(sc_.x2_qd_off),
                           1, D, arch_.norm_eps)) {
        return false;
      }
    }

    const int32_t qdim = arch_.n_heads * arch_.head_dim;
    const bool mtp_qkv_fused =
        (db.attn_q.kind == MatKind::Q8Soa && db.attn_k.kind == MatKind::Q8Soa &&
         db.attn_v.kind == MatKind::Q8Soa && db.attn_q.sc_stride == db.attn_k.sc_stride &&
         db.attn_q.sc_stride == db.attn_v.sc_stride && db.attn_q.cols == db.attn_k.cols &&
         db.attn_q.cols == db.attn_v.cols && ((db.attn_q.rows | db.attn_k.rows | db.attn_v.rows) & 1) == 0);
    if (mtp_qkv_fused) {
      const int32_t tot_qkv = db.attn_q.rows + db.attn_k.rows + db.attn_v.rows;
      if (!burst.push_args(*mk_.q8_multi_proj, static_cast<uint32_t>((tot_qkv + 7) / 8), 1u, 1u, 128u, 1u, 1u, true, err,
                           db.attn_q.va, db.attn_q.sc_va, sc_va(sc_.q_off), db.attn_q.rows,
                           db.attn_k.va, db.attn_k.sc_va, sc_va(sc_.k_off), db.attn_k.rows,
                           db.attn_v.va, db.attn_v.sc_va, sc_va(sc_.v_off), db.attn_v.rows,
                           0ull, 0ull, 0ull, 0,
                           0ull, 0ull, 0ull, 0,
                           0ull, 0ull, 0ull, 0,
                           db.attn_q.sc_stride, sc_va(sc_.x_qs_off), sc_va(sc_.x_qd_off), 1, db.attn_q.cols)) {
        return false;
      }
    } else if (!emit_lin1(db.attn_q, sc_va(sc_.norm1_f32_off), sc_va(sc_.x_qs_off), sc_va(sc_.x_qd_off), sc_va(sc_.q_off), 0) ||
               !emit_lin1(db.attn_k, sc_va(sc_.norm1_f32_off), sc_va(sc_.x_qs_off), sc_va(sc_.x_qd_off), sc_va(sc_.k_off), 0) ||
               !emit_lin1(db.attn_v, sc_va(sc_.norm1_f32_off), sc_va(sc_.x_qs_off), sc_va(sc_.x_qd_off), sc_va(sc_.v_off), 0)) {
      return false;
    }

    if (!burst.push_args(*mk_.mqa_kv_write, 1u, 1u, 1u, 256u, 1u, 1u, true, err,
                         sc_va(sc_.k_off), sc_va(sc_.v_off), sl.chunk_ptrs_buf.gpu_addr,
                         db.dsa_idx, m_chunk_layer_bytes_, m_kv_half_bytes_,
                         m_kv_chunk_shift_, m_kv_chunk_mask_, m_pos, 1) ||
        !burst.push_args(*mk_.mqa_attn, 1u, 1u, 1u, 128u, 1u, 1u, true, err,
                         sc_va(sc_.q_off), sl.chunk_ptrs_buf.gpu_addr, 0ull, sc_va(sc_.attn_out_off),
                         db.dsa_idx, m_chunk_layer_bytes_, m_kv_half_bytes_,
                         m_kv_chunk_shift_, m_kv_chunk_mask_, 1, arch_.n_heads, m_pos, win_start, arch_.dsa_topk) ||
        !burst.push_args(*mk_.quant_x, 1u, 1u, 1u, 256u, 1u, 1u, true, err,
                         sc_va(sc_.attn_out_off), sc_va(sc_.x_qs_off), sc_va(sc_.x_qd_off), 1, qdim) ||
        !emit_lin1(db.attn_out, sc_va(sc_.attn_out_off), sc_va(sc_.x_qs_off), sc_va(sc_.x_qd_off), sc_va(sc_.upd1_off), 0) ||
        !burst.push_args(*mk_.rms_norm, 1u, 1u, 1u, 256u, 1u, 1u, true, err,
                         sc_va(sc_.mtp_res_off), sc_va(sc_.upd1_off), sc_va(sc_.mtp_res_off), db.ffn_norm,
                         sc_va(sc_.norm1_f32_off), sc_va(sc_.x_qs_off), sc_va(sc_.x_qd_off),
                         1, D, arch_.norm_eps)) {
      return false;
    }

    const uint64_t r_f32 = db.has_shortcut_moe ? sc_va(sc_.norm2_f32_off) : sc_va(sc_.norm1_f32_off);
    const uint64_t r_qs = db.has_shortcut_moe ? sc_va(sc_.x2_qs_off) : sc_va(sc_.x_qs_off);
    const uint64_t r_qd = db.has_shortcut_moe ? sc_va(sc_.x2_qd_off) : sc_va(sc_.x_qd_off);
    if (!emit_lin1(db.ffn_up_shexp, sc_va(sc_.norm1_f32_off), sc_va(sc_.x_qs_off), sc_va(sc_.x_qd_off), sc_va(sc_.ffn_h_off), 0) ||
        !emit_lin1(db.ffn_gate_inp, r_f32, r_qs, r_qd, sc_va(sc_.router_logits_off), 0) ||
        !emit_lin1(db.ffn_latent_down, r_f32, r_qs, r_qd, sc_va(sc_.lat_in_off), 0) ||
        !burst.push_args(*mk_.clamped_relu2, 1u, 1u, 1u, 256u, 1u, 1u, true, err,
                         sc_va(sc_.ffn_h_off), sc_va(sc_.ffn_h_off), sc_va(sc_.x_qs_off), sc_va(sc_.x_qd_off),
                         1, H_sh, arch_.clamp_scale) ||
        !burst.push_args(*mk_.router_topk, 1u, 1u, 1u, 256u, 1u, 1u, true, err,
                         sc_va(sc_.router_logits_off), db.ffn_exp_probs_b,
                         sc_va(sc_.topk_ids_off), sc_va(sc_.topk_w_off),
                         1, arch_.n_experts, arch_.top_k, arch_.routed_scale,
                         arch_.router_bias_in_score_space ? 1 : 0) ||
        !emit_lin1(db.ffn_down_shexp, sc_va(sc_.ffn_h_off), sc_va(sc_.x_qs_off), sc_va(sc_.x_qd_off), sc_va(sc_.upd1_off), 0) ||
        !burst.push_args(*mk_.moe_w1, static_cast<uint32_t>((H_exp + 31) / 32), static_cast<uint32_t>(arch_.top_k), 1u,
                         128u, 1u, 1u, true, err,
                         db.ffn_up_exps.qs_va, db.ffn_up_exps.sc_va,
                         db.ffn_up_exps.qs_exp_stride, db.ffn_up_exps.sc_exp_stride,
                         db.ffn_up_exps.sc_row_stride,
                         sc_va(sc_.lat_in_off), sc_va(sc_.topk_ids_off), sc_va(sc_.moe_act_off),
                         1, arch_.top_k, H_exp, L, arch_.clamp_scale) ||
        !burst.push_args(*mk_.moe_w2, static_cast<uint32_t>((L + 7) / 8), static_cast<uint32_t>(arch_.top_k), 1u,
                         128u, 1u, 1u, true, err,
                         db.ffn_down_exps.qs_va, db.ffn_down_exps.sc_va,
                         db.ffn_down_exps.qs_exp_stride, db.ffn_down_exps.sc_exp_stride,
                         db.ffn_down_exps.sc_row_stride,
                         sc_va(sc_.moe_act_off), sc_va(sc_.topk_ids_off), sc_va(sc_.topk_w_off),
                         sc_va(sc_.moe_lat_part_off), 1, arch_.top_k, L, H_exp) ||
        !burst.push_args(*mk_.moe_reduce_rmsnorm, 1u, 1u, 1u, 256u, 1u, 1u, true, err,
                         sc_va(sc_.moe_lat_part_off), db.ffn_routed_norm, sc_va(sc_.lat_out_off),
                         sc_va(sc_.x_qs_off), sc_va(sc_.x_qd_off), 1, arch_.top_k, L, arch_.norm_eps) ||
        !emit_lin1(db.ffn_latent_up, sc_va(sc_.lat_out_off), sc_va(sc_.x_qs_off), sc_va(sc_.x_qd_off), sc_va(sc_.upd2_off), 0) ||
        !burst.push_args(*mk_.add_f32, static_cast<uint32_t>((D + 255) / 256), 1u, 1u, 256u, 1u, 1u, true, err,
                         sc_va(sc_.upd1_off), sc_va(sc_.upd2_off), sc_va(sc_.upd1_off), D) ||
        !burst.push_args(*mk_.rms_norm, 1u, 1u, 1u, 256u, 1u, 1u, true, err,
                         sc_va(sc_.mtp_res_off), sc_va(sc_.upd1_off), sc_va(sc_.mtp_res_off), db.nextn_shared_head_norm,
                         sc_va(sc_.mtp_last_h_off), sc_va(sc_.x_qs_off), sc_va(sc_.x_qd_off),
                         1, D, arch_.norm_eps)) {
      return false;
    }

    if (compute_logits) {
      if (!emit_lin1(dev_output_w_, sc_va(sc_.mtp_last_h_off), sc_va(sc_.x_qs_off), sc_va(sc_.x_qd_off),
                     m_logits_buf_.gpu_addr, 0) ||
          !burst.push_args(*mk_.argmax_f32, 1u, 1u, 1u, 256u, 1u, 1u, true, err,
                           m_logits_buf_.gpu_addr, sc_va(sc_.argmax_off), 1, arch_.vocab_size)) {
        return false;
      }
    }

    if (!burst.submit_and_wait(err)) return false;
    std::atomic_thread_fence(std::memory_order_acquire);
    std::memcpy(sl.mtp_last_h.data(), m_scratch_buf_.host_bytes() + sc_.mtp_last_h_off,
                static_cast<size_t>(D) * sizeof(float));
    out_tok = compute_logits
                  ? *reinterpret_cast<const int32_t*>(m_scratch_buf_.host_bytes() + sc_.argmax_off)
                  : 0;
    return true;
  }

  struct ScratchOffsets {
    size_t tok_off = 0, streams_off = 0;
    size_t norm1_f32_off = 0, x_qs_off = 0, x_qd_off = 0;
    size_t norm2_f32_off = 0, x2_qs_off = 0, x2_qd_off = 0;
    size_t q_off = 0, k_off = 0, v_off = 0, decay_off = 0, beta_off = 0, gate_off = 0;
    size_t attn_out_off = 0, upd1_off = 0, upd2_off = 0;
    size_t ffn_h_off = 0, router_logits_off = 0, topk_ids_off = 0, topk_w_off = 0;
    size_t lat_in_off = 0, moe_act_off = 0, moe_lat_part_off = 0, lat_out_off = 0;
    size_t moe_goff_off = 0, moe_gm_off = 0, moe_gslot_off = 0, moe_gw_off = 0;
    size_t idx_qnorm_off = 0, idx_q_off = 0, idx_k_off = 0, idx_w_off = 0;
    size_t idx_topk_off = 0;
    size_t dsa_topk_seq_lens_off = 0, dsa_topk_state_off = 0, dsa_topk_hist_off = 0;
    size_t slot_conv_ptrs_off = 0, slot_ssm_ptrs_off = 0, slot_k_ptrs_off = 0;
    size_t slot_pos_arr_off = 0, slot_topk_row_arr_off = 0;
    size_t slot_sparse_ids_off = 0, slot_sparse_seq_lens_off = 0;
    size_t trunk_last_h_off = 0, mtp_last_h_off = 0, mtp_cat_off = 0, mtp_res_off = 0;
    size_t argmax_off = 0;
  };

  size_t moe_act_bytes_ = 0;
  catalyst_metal::MetalDevice metal_dev_{};
  catalyst_metal::MetalModule metal_mod_{};
  MetalKernelTable mk_{};
  std::vector<catalyst_metal::MetalUmaAlloc> m_weight_slabs_;
  uint64_t dev_token_embd_ = 0, dev_hc_head_read_ = 0, dev_output_norm_ = 0;
  int32_t embed_fmt_ = 0;
  DevMatrix dev_output_w_{};
  std::vector<DevBlock> dev_blocks_;
  std::deque<MetalSlotState> mslots_;
  catalyst_metal::MetalUmaAlloc m_gdp_ssm_trace_buf_{}, m_gdp_conv_trace_buf_{};
  catalyst_metal::MetalUmaAlloc m_idx_scores_buf_{};
  bool metal_elastic_kv_active_ = false;
  size_t m_kv_chunk_tokens_ = 4096u;
  int32_t m_kv_chunk_shift_ = 12;
  int32_t m_kv_chunk_mask_ = 4095;
  size_t m_kv_max_chunks_ = 0;
  size_t m_kv_half_bytes_ = 0, m_idx_half_bytes_ = 0;
  size_t m_chunk_layer_bytes_ = 0, m_chunk_total_bytes_ = 0;
  catalyst_metal::MetalUmaAlloc m_scratch_buf_{}, m_logits_buf_{};
  ScratchOffsets sc_{};
  size_t gdp_ssm_layer_bytes_ = 0, gdp_conv_layer_bytes_ = 0;

#else
  // -------------------------------------------------------------------------
  // Clean-room C++20 host reference implementation (for macOS/Linux unit tests)
  // -------------------------------------------------------------------------
  struct HostSlotState {
    int32_t cur_pos = 0;
    int32_t mtp_pos = 0;
    int32_t mtp_valid_start = 0;
    std::vector<std::vector<float>> gdp_ssm, gdp_conv;
    std::vector<std::vector<float>> gdp_ssm_snap, gdp_conv_snap;
    std::vector<std::vector<float>> dsa_k, dsa_v, dsa_idx_k;
    std::vector<float> trunk_last_h, mtp_last_h;
    bool ckpt_valid = false;
    int32_t ckpt_pos = 0;
    std::vector<std::vector<float>> ckpt_ssm, ckpt_conv;
    std::vector<float> ckpt_trunk_h;
  };

  int32_t active_pos() const noexcept {
    return (!host_slots_.empty() && active_slot_ >= 0 && static_cast<size_t>(active_slot_) < host_slots_.size())
               ? host_slots_[static_cast<size_t>(active_slot_)].cur_pos
               : 0;
  }
  int32_t active_mtp_pos() const noexcept {
    return (!host_slots_.empty() && active_slot_ >= 0 && static_cast<size_t>(active_slot_) < host_slots_.size())
               ? host_slots_[static_cast<size_t>(active_slot_)].mtp_pos
               : 0;
  }
  void set_active_pos(int32_t p) noexcept {
    if (!host_slots_.empty() && active_slot_ >= 0 && static_cast<size_t>(active_slot_) < host_slots_.size()) {
      host_slots_[static_cast<size_t>(active_slot_)].cur_pos = p;
    }
  }
  void set_active_mtp_pos(int32_t p) noexcept {
    if (!host_slots_.empty() && active_slot_ >= 0 && static_cast<size_t>(active_slot_) < host_slots_.size()) {
      host_slots_[static_cast<size_t>(active_slot_)].mtp_pos = p;
    }
  }
  void set_active_mtp_valid_start(int32_t p) noexcept {
    if (!host_slots_.empty() && active_slot_ >= 0 && static_cast<size_t>(active_slot_) < host_slots_.size()) {
      host_slots_[static_cast<size_t>(active_slot_)].mtp_valid_start = p;
    }
  }

  void alloc_runtime_state_host() {
    const size_t ssm_elems = static_cast<size_t>(arch_.gdp_n_v_heads) *
                             arch_.gdp_v_head_dim * arch_.gdp_qk_head_dim;
    const size_t conv_dim = static_cast<size_t>(arch_.gdp_n_qk_heads) * arch_.gdp_qk_head_dim *
                                (1u + static_cast<size_t>(arch_.gdp_num_householder)) +
                            static_cast<size_t>(arch_.gdp_n_v_heads) * arch_.gdp_v_head_dim *
                                static_cast<size_t>(arch_.gdp_num_householder);
    host_slots_.resize(static_cast<size_t>(max_slots()));
    for (auto& sl : host_slots_) {
      sl.cur_pos = 0;
      sl.mtp_pos = 0;
      sl.mtp_valid_start = 0;
      sl.gdp_ssm.assign(static_cast<size_t>(n_gdp_layers_), std::vector<float>(ssm_elems, 0.0f));
      sl.gdp_conv.assign(static_cast<size_t>(n_gdp_layers_),
                         std::vector<float>(static_cast<size_t>(arch_.gdp_conv_k - 1) * conv_dim, 0.0f));
      sl.dsa_k.assign(static_cast<size_t>(n_dsa_layers_),
                      std::vector<float>(static_cast<size_t>(opts_.max_ctx) * arch_.head_dim, 0.0f));
      sl.dsa_v.assign(static_cast<size_t>(n_dsa_layers_),
                      std::vector<float>(static_cast<size_t>(opts_.max_ctx) * arch_.head_dim, 0.0f));
      sl.dsa_idx_k.assign(static_cast<size_t>(n_dsa_layers_),
                          std::vector<float>(static_cast<size_t>(opts_.max_ctx) * arch_.dsa_head_dim, 0.0f));
      sl.trunk_last_h.assign(static_cast<size_t>(arch_.dim), 0.0f);
      sl.mtp_last_h.assign(static_cast<size_t>(arch_.dim), 0.0f);
    }
  }

  void snapshot_gdp_state() {
    auto& sl = host_slots_[static_cast<size_t>(active_slot_)];
    sl.gdp_ssm_snap = sl.gdp_ssm;
    sl.gdp_conv_snap = sl.gdp_conv;
  }
  void restore_gdp_state() {
    auto& sl = host_slots_[static_cast<size_t>(active_slot_)];
    sl.gdp_ssm = sl.gdp_ssm_snap;
    sl.gdp_conv = sl.gdp_conv_snap;
  }

  static void host_matvec(const GgufTensorView& tv, const float* x, float* y, int32_t M) {
    const int32_t K = static_cast<int32_t>(tv.ne[0]);
    const int32_t N = static_cast<int32_t>(tv.ne[1]);
    for (int32_t m = 0; m < M; ++m) {
      const float* xm = x + static_cast<size_t>(m) * K;
      float* ym = y + static_cast<size_t>(m) * N;
      if (tv.format == VellumQuantFormat::Q8_0) {
        const int32_t nblk = K / 32;
        for (int32_t n = 0; n < N; ++n) {
          float acc = 0.0f;
          const uint8_t* row = tv.data + static_cast<size_t>(n) * nblk * 34u;
          for (int32_t b = 0; b < nblk; ++b) {
            uint16_t db;
            std::memcpy(&db, row + b * 34u, 2);
            const float d = f16_to_f32_host(db);
            float bs = 0.0f;
            for (int32_t j = 0; j < 32; ++j) {
              bs += static_cast<float>(static_cast<int8_t>(row[b * 34u + 2u + j])) * xm[b * 32 + j];
            }
            acc += d * bs;
          }
          ym[n] = acc;
        }
      } else if (tv.format == VellumQuantFormat::BF16) {
        const auto* w = reinterpret_cast<const uint16_t*>(tv.data);
        for (int32_t n = 0; n < N; ++n) {
          float acc = 0.0f;
          const uint16_t* row = w + static_cast<size_t>(n) * K;
          for (int32_t c = 0; c < K; ++c) acc += bf16_to_f32_host(row[c]) * xm[c];
          ym[n] = acc;
        }
      } else if (tv.format == VellumQuantFormat::F16) {
        const auto* w = reinterpret_cast<const uint16_t*>(tv.data);
        for (int32_t n = 0; n < N; ++n) {
          float acc = 0.0f;
          const uint16_t* row = w + static_cast<size_t>(n) * K;
          for (int32_t c = 0; c < K; ++c) acc += f16_to_f32_host(row[c]) * xm[c];
          ym[n] = acc;
        }
      } else {
        const auto* w = reinterpret_cast<const float*>(tv.data);
        for (int32_t n = 0; n < N; ++n) {
          float acc = 0.0f;
          const float* row = w + static_cast<size_t>(n) * K;
          for (int32_t c = 0; c < K; ++c) acc += row[c] * xm[c];
          ym[n] = acc;
        }
      }
    }
  }

  static void host_rmsnorm(const float* x, const std::vector<float>& w, float* y, int32_t M, int32_t K, float eps) {
    for (int32_t m = 0; m < M; ++m) {
      const float* xm = x + static_cast<size_t>(m) * K;
      float* ym = y + static_cast<size_t>(m) * K;
      double ss = 0.0;
      for (int32_t c = 0; c < K; ++c) ss += static_cast<double>(xm[c]) * xm[c];
      const float inv = 1.0f / std::sqrt(static_cast<float>(ss / K) + eps);
      for (int32_t c = 0; c < K; ++c) ym[c] = xm[c] * inv * w[static_cast<size_t>(c)];
    }
  }

  static float host_clamped_relu2(float x, float cs) {
    const float c = cs * std::tanh(x / cs);
    const float r = std::max(0.0f, c);
    return r * r;
  }

  static inline float host_mxfp4_scale_f32(uint8_t e) noexcept {
    if (e == 0u) return 0.0f;
    // UE8M0 half-scale matching k_mxfp4_half_scale (values in table are 2x true E2M1):
    // true E2M1 value = kLut2x[nib] * 0.5 * 2^(e - 127) = kLut2x[nib] * 2^(e - 128).
    const int32_t exp_unbiased = static_cast<int32_t>(e) - 128;
    return std::ldexp(1.0f, exp_unbiased);
  }

  static inline float host_mxfp4_val2x(uint8_t nib) noexcept {
    static constexpr float kLut2x[16] = {
        0.0f,  1.0f,  2.0f,  3.0f,  4.0f,  6.0f,  8.0f,  12.0f,
        -0.0f, -1.0f, -2.0f, -3.0f, -4.0f, -6.0f, -8.0f, -12.0f};
    return kLut2x[nib & 0x0fu];
  }

  static void host_mxfp4_matvec_exp(const GgufTensorView& tv, int32_t eid, const float* x, float* y) {
    const int32_t K = static_cast<int32_t>(tv.ne[0]);
    const int32_t N = static_cast<int32_t>(tv.ne[1]);
    const int32_t nblk = K / 32;
    const size_t exp_bytes = static_cast<size_t>(N) * nblk * 17u;
    const uint8_t* ep = tv.data + static_cast<size_t>(eid) * exp_bytes;
    for (int32_t n = 0; n < N; ++n) {
      const uint8_t* rp = ep + static_cast<size_t>(n) * nblk * 17u;
      float acc = 0.0f;
      for (int32_t b = 0; b < nblk; ++b) {
        const uint8_t* bp = rp + b * 17u;
        const float sc = host_mxfp4_scale_f32(bp[0]);
        float bs = 0.0f;
        for (int32_t j = 0; j < 16; ++j) {
          const uint8_t byte = bp[1 + j];
          bs += host_mxfp4_val2x(byte & 0x0fu) * x[b * 32 + j];
          bs += host_mxfp4_val2x((byte >> 4u) & 0x0fu) * x[b * 32 + 16 + j];
        }
        acc += sc * bs;
      }
      y[n] = acc;
    }
  }

  bool forward_trunk_chunk(
      std::span<const int32_t> tokens,
      int32_t n_logit_rows,
      std::vector<int32_t>& out_argmax,
      std::vector<float>* out_last_logits,
      std::vector<float>* out_all_h,
      std::string& err) {
    (void)err;
    const int32_t M = static_cast<int32_t>(tokens.size());
    const int32_t D = arch_.dim;
    const int32_t S = arch_.num_residuals;
    auto& sl = host_slots_[static_cast<size_t>(active_slot_)];
    const int32_t pos0 = sl.cur_pos;

    // Embed -> 3 streams
    std::vector<float> streams(static_cast<size_t>(M) * S * D, 0.0f);
    for (int32_t m = 0; m < M; ++m) {
      const int32_t tok = tokens[static_cast<size_t>(m)];
      std::vector<float> e(static_cast<size_t>(D), 0.0f);
      if (host_weights_.token_embd.format == VellumQuantFormat::F32) {
        const auto* p = reinterpret_cast<const float*>(host_weights_.token_embd.data) + static_cast<size_t>(tok) * D;
        std::memcpy(e.data(), p, static_cast<size_t>(D) * sizeof(float));
      } else if (host_weights_.token_embd.format == VellumQuantFormat::BF16) {
        const auto* p = reinterpret_cast<const uint16_t*>(host_weights_.token_embd.data) + static_cast<size_t>(tok) * D;
        for (int32_t c = 0; c < D; ++c) e[c] = bf16_to_f32_host(p[c]);
      } else {
        const int32_t nblk = D / 32;
        const uint8_t* rp = host_weights_.token_embd.data + static_cast<size_t>(tok) * nblk * 34u;
        for (int32_t b = 0; b < nblk; ++b) {
          uint16_t db; std::memcpy(&db, rp + b * 34u, 2);
          const float d = f16_to_f32_host(db);
          for (int32_t j = 0; j < 32; ++j) {
            e[b * 32 + j] = d * static_cast<float>(static_cast<int8_t>(rp[b * 34u + 2u + j]));
          }
        }
      }
      for (int32_t s = 0; s < S; ++s) {
        std::memcpy(streams.data() + (static_cast<size_t>(m) * S + s) * D, e.data(),
                    static_cast<size_t>(D) * sizeof(float));
      }
    }

    auto wide_read_rms = [&](const GgufTensorView& r_tv, const GgufTensorView& n_tv, std::vector<float>& out) {
      auto rv = tensor_to_f32_vec(r_tv);
      auto nv = tensor_to_f32_vec(n_tv);
      out.assign(static_cast<size_t>(M) * D, 0.0f);
      std::vector<float> mix(static_cast<size_t>(M) * D, 0.0f);
      for (int32_t m = 0; m < M; ++m) {
        for (int32_t s = 0; s < S; ++s) {
          for (int32_t c = 0; c < D; ++c) {
            mix[static_cast<size_t>(m) * D + c] += rv[s] * streams[(static_cast<size_t>(m) * S + s) * D + c];
          }
        }
      }
      host_rmsnorm(mix.data(), nv, out.data(), M, D, arch_.norm_eps);
    };

    auto wide_write = [&](const std::vector<float>& u, const GgufTensorView& w_tv, const GgufTensorView& m_tv) {
      auto wv = tensor_to_f32_vec(w_tv);
      auto mv = tensor_to_f32_vec(m_tv);
      for (int32_t m = 0; m < M; ++m) {
        for (int32_t s = 0; s < S; ++s) {
          const float ret = mv[static_cast<size_t>(s) * S + s];
          const float ww = wv[s];
          for (int32_t c = 0; c < D; ++c) {
            float& cell = streams[(static_cast<size_t>(m) * S + s) * D + c];
            cell = cell * ret + ww * u[static_cast<size_t>(m) * D + c];
          }
        }
      }
    };

    int32_t gdp_cur = 0, dsa_cur = 0;
    for (int32_t b = 0; b < arch_.n_blocks; ++b) {
      const auto& blk = host_weights_.blocks[static_cast<size_t>(b)];
      std::vector<float> norm1, norm2;
      wide_read_rms(blk.hc_attn_read, blk.attn_norm, norm1);
      if (blk.has_moe && blk.has_shortcut_moe && blk.hc_moe_read.data) {
        wide_read_rms(blk.hc_moe_read, blk.ffn_pre_exp_norm, norm2);
      }

      std::vector<float> attn_upd(static_cast<size_t>(M) * D, 0.0f);
      if (blk.is_gdp) {
        const int32_t gi = gdp_cur++;
        const int32_t nh = arch_.gdp_n_v_heads;
        const int32_t dk = arch_.gdp_qk_head_dim;
        const int32_t dv = arch_.gdp_v_head_dim;
        const int32_t H = arch_.gdp_num_householder;
        std::vector<float> Q(static_cast<size_t>(M) * nh * dk);
        std::vector<float> K(static_cast<size_t>(M) * H * nh * dk);
        std::vector<float> V(static_cast<size_t>(M) * H * nh * dv);
        std::vector<float> dec(static_cast<size_t>(M) * nh);
        std::vector<float> beta(static_cast<size_t>(M) * H * nh);
        std::vector<float> gate(static_cast<size_t>(M) * nh * dv);
        host_matvec(blk.attn_q, norm1.data(), Q.data(), M);
        host_matvec(blk.attn_k, norm1.data(), K.data(), M);
        host_matvec(blk.attn_v, norm1.data(), V.data(), M);
        host_matvec(blk.ssm_alpha, norm1.data(), dec.data(), M);
        host_matvec(blk.ssm_beta, norm1.data(), beta.data(), M);
        host_matvec(blk.attn_gate, norm1.data(), gate.data(), M);

        auto cw = tensor_to_f32_vec(blk.ssm_conv1d);
        auto sa = tensor_to_f32_vec(blk.ssm_a);
        auto dtb = blk.ssm_dt_bias.data ? tensor_to_f32_vec(blk.ssm_dt_bias) : std::vector<float>(nh, 0.0f);
        auto onw = tensor_to_f32_vec(blk.ssm_norm);
        auto& cs = sl.gdp_conv[static_cast<size_t>(gi)];
        auto& ssm = sl.gdp_ssm[static_cast<size_t>(gi)];
        const int32_t qdim = nh * dk, kdim = H * nh * dk, vdim = H * nh * dv;
        const int32_t tot_c = qdim + kdim + vdim;
        std::vector<float> aout(static_cast<size_t>(M) * nh * dv, 0.0f);

        auto conv_step = [&](int32_t ch, float cur) -> float {
          float& h0 = cs[0 * tot_c + ch];
          float& h1 = cs[1 * tot_c + ch];
          float& h2 = cs[2 * tot_c + ch];
          float y = h0 * cw[ch * 4 + 0] + h1 * cw[ch * 4 + 1] + h2 * cw[ch * 4 + 2] + cur * cw[ch * 4 + 3];
          h0 = h1; h1 = h2; h2 = cur;
          return y / (1.0f + std::exp(-y));
        };

        for (int32_t m = 0; m < M; ++m) {
          for (int32_t i = 0; i < qdim; ++i) Q[m * qdim + i] = conv_step(i, Q[m * qdim + i]);
          for (int32_t i = 0; i < kdim; ++i) K[m * kdim + i] = conv_step(qdim + i, K[m * kdim + i]);
          for (int32_t i = 0; i < vdim; ++i) V[m * vdim + i] = conv_step(qdim + kdim + i, V[m * vdim + i]);

          for (int32_t h = 0; h < nh; ++h) {
            float* sh = ssm.data() + static_cast<size_t>(h) * dv * dk;
            // L2 norm q (* 1/sqrt(dk))
            double sq = 0.0;
            for (int32_t i = 0; i < dk; ++i) sq += Q[m * qdim + h * dk + i] * Q[m * qdim + h * dk + i];
            const float iq = 1.0f / std::sqrt(static_cast<float>(sq) + 1e-6f) / std::sqrt(static_cast<float>(dk));
            std::vector<float> qh(dk);
            for (int32_t i = 0; i < dk; ++i) qh[i] = Q[m * qdim + h * dk + i] * iq;

            const float xd = dec[m * nh + h] + dtb[h];
            float lg = sa[h] * ((xd > 20.0f) ? xd : std::log1p(std::exp(xd)));
            if (arch_.gdp_has_decay_min && lg < arch_.gdp_decay_min) lg = arch_.gdp_decay_min;
            const float gd = std::exp(lg);
            for (int32_t idx = 0; idx < dv * dk; ++idx) sh[idx] *= gd;

            for (int32_t u = 0; u < H; ++u) {
              const float bu = 1.0f / (1.0f + std::exp(-beta[m * H * nh + u * nh + h]));
              double sk2 = 0.0;
              const float* kp = K.data() + m * kdim + (u * nh + h) * dk;
              for (int32_t i = 0; i < dk; ++i) sk2 += kp[i] * kp[i];
              const float ik = 1.0f / std::sqrt(static_cast<float>(sk2) + 1e-6f);
              std::vector<float> kh(dk);
              for (int32_t i = 0; i < dk; ++i) kh[i] = kp[i] * ik;
              const float* vp = V.data() + m * vdim + (u * nh + h) * dv;
              for (int32_t r = 0; r < dv; ++r) {
                float dot = 0.0f;
                for (int32_t i = 0; i < dk; ++i) dot += sh[r * dk + i] * kh[i];
                const float del = bu * (vp[r] - dot);
                for (int32_t i = 0; i < dk; ++i) sh[r * dk + i] += del * kh[i];
              }
            }
            std::vector<float> og(dv);
            double oss = 0.0;
            for (int32_t r = 0; r < dv; ++r) {
              float ov = 0.0f;
              for (int32_t i = 0; i < dk; ++i) ov += sh[r * dk + i] * qh[i];
              const float gv = gate[m * nh * dv + h * dv + r];
              og[r] = ov * (gv / (1.0f + std::exp(-gv)));
              oss += static_cast<double>(og[r]) * og[r];
            }
            const float ir = 1.0f / std::sqrt(static_cast<float>(oss / dv) + arch_.norm_eps);
            for (int32_t r = 0; r < dv; ++r) {
              aout[m * nh * dv + h * dv + r] = og[r] * ir * onw[h * dv + r];
            }
          }
        }
        host_matvec(blk.attn_out, aout.data(), attn_upd.data(), M);
      } else {
        const int32_t di = dsa_cur++;
        const int32_t nh = arch_.n_heads;
        const int32_t hd = arch_.head_dim;
        std::vector<float> Q(static_cast<size_t>(M) * nh * hd);
        std::vector<float> K(static_cast<size_t>(M) * hd);
        std::vector<float> V(static_cast<size_t>(M) * hd);
        host_matvec(blk.attn_q, norm1.data(), Q.data(), M);
        host_matvec(blk.attn_k, norm1.data(), K.data(), M);
        host_matvec(blk.attn_v, norm1.data(), V.data(), M);
        auto& kc = sl.dsa_k[static_cast<size_t>(di)];
        auto& vc = sl.dsa_v[static_cast<size_t>(di)];
        for (int32_t m = 0; m < M; ++m) {
          std::memcpy(kc.data() + static_cast<size_t>(pos0 + m) * hd, K.data() + static_cast<size_t>(m) * hd, hd * sizeof(float));
          std::memcpy(vc.data() + static_cast<size_t>(pos0 + m) * hd, V.data() + static_cast<size_t>(m) * hd, hd * sizeof(float));
        }
        std::vector<float> aout(static_cast<size_t>(M) * nh * hd, 0.0f);
        const float sc = 1.0f / std::sqrt(static_cast<float>(hd));
        for (int32_t m = 0; m < M; ++m) {
          const int32_t slen = pos0 + m + 1;
          for (int32_t h = 0; h < nh; ++h) {
            const float* qh = Q.data() + (static_cast<size_t>(m) * nh + h) * hd;
            std::vector<float> scs(static_cast<size_t>(slen));
            float mx = -1e30f;
            for (int32_t t = 0; t < slen; ++t) {
              float d = 0.0f;
              const float* kt = kc.data() + static_cast<size_t>(t) * hd;
              for (int32_t i = 0; i < hd; ++i) d += qh[i] * kt[i];
              scs[t] = d * sc;
              mx = std::max(mx, scs[t]);
            }
            float sm = 0.0f;
            for (int32_t t = 0; t < slen; ++t) { scs[t] = std::exp(scs[t] - mx); sm += scs[t]; }
            float* oh = aout.data() + (static_cast<size_t>(m) * nh + h) * hd;
            for (int32_t t = 0; t < slen; ++t) {
              const float p = scs[t] / sm;
              const float* vt = vc.data() + static_cast<size_t>(t) * hd;
              for (int32_t i = 0; i < hd; ++i) oh[i] += p * vt[i];
            }
          }
        }
        host_matvec(blk.attn_out, aout.data(), attn_upd.data(), M);
      }

      wide_write(attn_upd, blk.hc_attn_write, blk.hc_attn_mix);

      if (blk.has_dense_ffn || blk.has_moe) {
        std::vector<float> fn;
        wide_read_rms(blk.hc_ffn_read, blk.ffn_norm, fn);
        std::vector<float> ffn_upd(static_cast<size_t>(M) * D, 0.0f);
        if (blk.has_dense_ffn) {
          const int32_t Hf = static_cast<int32_t>(blk.ffn_up.ne[1]);
          std::vector<float> fh(static_cast<size_t>(M) * Hf);
          host_matvec(blk.ffn_up, fn.data(), fh.data(), M);
          for (auto& x : fh) x = host_clamped_relu2(x, arch_.clamp_scale);
          host_matvec(blk.ffn_down, fh.data(), ffn_upd.data(), M);
        } else {
          // Shared expert
          const int32_t Hs = static_cast<int32_t>(blk.ffn_up_shexp.ne[1]);
          std::vector<float> sh(static_cast<size_t>(M) * Hs);
          host_matvec(blk.ffn_up_shexp, fn.data(), sh.data(), M);
          for (auto& x : sh) x = host_clamped_relu2(x, arch_.clamp_scale);
          host_matvec(blk.ffn_down_shexp, sh.data(), ffn_upd.data(), M);

          // Routed Latent MXFP4 MoE
          const auto& rin = norm2.empty() ? fn : norm2;
          const int32_t E = arch_.n_experts;
          const int32_t L = arch_.moe_latent_dim;
          const int32_t He = arch_.expert_hidden_dim;
          std::vector<float> rlog(static_cast<size_t>(M) * E);
          host_matvec(blk.ffn_gate_inp, rin.data(), rlog.data(), M);
          auto rb = blk.ffn_exp_probs_b.data ? tensor_to_f32_vec(blk.ffn_exp_probs_b) : std::vector<float>(E, 0.0f);
          std::vector<float> lin(static_cast<size_t>(M) * L);
          host_matvec(blk.ffn_latent_down, rin.data(), lin.data(), M);
          std::vector<float> lout(static_cast<size_t>(M) * L, 0.0f);
          for (int32_t m = 0; m < M; ++m) {
            std::vector<std::pair<float, int32_t>> keys(E);
            std::vector<float> scs(E);
            for (int32_t e = 0; e < E; ++e) {
              const float lg = rlog[m * E + e];
              scs[e] = 1.0f / (1.0f + std::exp(-lg));
              keys[e] = {arch_.router_bias_in_score_space ? (scs[e] + rb[e]) : (lg + rb[e]), -e};
            }
            std::partial_sort(keys.begin(), keys.begin() + arch_.top_k, keys.end(),
                              std::greater<std::pair<float, int32_t>>());
            float wsum = 0.0f;
            for (int32_t k = 0; k < arch_.top_k; ++k) wsum += scs[-keys[k].second];
            std::vector<float> eh(He), eo(L);
            for (int32_t k = 0; k < arch_.top_k; ++k) {
              const int32_t eid = -keys[k].second;
              const float wk = scs[eid] / wsum * arch_.routed_scale;
              host_mxfp4_matvec_exp(blk.ffn_up_exps, eid, lin.data() + m * L, eh.data());
              for (auto& v : eh) v = host_clamped_relu2(v, arch_.clamp_scale);
              host_mxfp4_matvec_exp(blk.ffn_down_exps, eid, eh.data(), eo.data());
              for (int32_t j = 0; j < L; ++j) lout[m * L + j] += wk * eo[j];
            }
          }
          auto rnw = tensor_to_f32_vec(blk.ffn_routed_norm);
          host_rmsnorm(lout.data(), rnw, lout.data(), M, L, arch_.norm_eps);
          std::vector<float> rup(static_cast<size_t>(M) * D);
          host_matvec(blk.ffn_latent_up, lout.data(), rup.data(), M);
          for (size_t i = 0; i < ffn_upd.size(); ++i) ffn_upd[i] += rup[i];
        }
        wide_write(ffn_upd, blk.hc_ffn_write, blk.hc_ffn_mix);
      }
    }

    // Final readout + output_norm
    std::vector<float> final_h;
    wide_read_rms(host_weights_.hc_head_read, host_weights_.output_norm, final_h);
    if (out_all_h) {
      out_all_h->insert(out_all_h->end(), final_h.begin(), final_h.end());
    }
    std::memcpy(sl.trunk_last_h.data(), final_h.data() + static_cast<size_t>(M - 1) * D, D * sizeof(float));

    out_argmax.resize(static_cast<size_t>(n_logit_rows));
    if (n_logit_rows > 0) {
      std::vector<float> logits(static_cast<size_t>(n_logit_rows) * arch_.vocab_size);
      host_matvec(host_weights_.output_weight, final_h.data() + static_cast<size_t>(M - n_logit_rows) * D,
                  logits.data(), n_logit_rows);
      for (int32_t i = 0; i < n_logit_rows; ++i) {
        const float* row = logits.data() + static_cast<size_t>(i) * arch_.vocab_size;
        int32_t best = 0;
        for (int32_t v = 1; v < arch_.vocab_size; ++v) if (row[v] > row[best]) best = v;
        out_argmax[static_cast<size_t>(i)] = best;
      }
      if (out_last_logits) {
        out_last_logits->assign(logits.end() - arch_.vocab_size, logits.end());
      }
    }
    sl.cur_pos += M;
    return true;
  }

  bool forward_mtp_one(int32_t tok_id, int32_t m_pos, bool from_trunk_h, int32_t& out_tok, std::string& err) {
    return forward_mtp_one_ext(tok_id, m_pos,
                               from_trunk_h ? host_slots_[static_cast<size_t>(active_slot_)].trunk_last_h.data()
                                            : host_slots_[static_cast<size_t>(active_slot_)].mtp_last_h.data(),
                               true, out_tok, err);
  }

  bool forward_mtp_one_ext(
      int32_t tok_id, int32_t m_pos, const float* h_in, bool compute_logits, int32_t& out_tok, std::string& err) {
    (void)err;
    const auto& blk = host_weights_.blocks[static_cast<size_t>(arch_.n_blocks)];
    const int32_t D = arch_.dim;
    const int32_t nh = arch_.n_heads;
    const int32_t hd = arch_.head_dim;

    // 1. Embed tok_id
    std::vector<float> emb(static_cast<size_t>(D), 0.0f);
    if (host_weights_.token_embd.format == VellumQuantFormat::F32) {
      const auto* p = reinterpret_cast<const float*>(host_weights_.token_embd.data) + static_cast<size_t>(tok_id) * D;
      std::memcpy(emb.data(), p, static_cast<size_t>(D) * sizeof(float));
    } else if (host_weights_.token_embd.format == VellumQuantFormat::BF16) {
      const auto* p = reinterpret_cast<const uint16_t*>(host_weights_.token_embd.data) + static_cast<size_t>(tok_id) * D;
      for (int32_t c = 0; c < D; ++c) emb[c] = bf16_to_f32_host(p[c]);
    } else {
      const int32_t nblk = D / 32;
      const uint8_t* rp = host_weights_.token_embd.data + static_cast<size_t>(tok_id) * nblk * 34u;
      for (int32_t b = 0; b < nblk; ++b) {
        uint16_t db; std::memcpy(&db, rp + b * 34u, 2);
        const float d = f16_to_f32_host(db);
        for (int32_t j = 0; j < 32; ++j) {
          emb[b * 32 + j] = d * static_cast<float>(static_cast<int8_t>(rp[b * 34u + 2u + j]));
        }
      }
    }

    // 2. RMSNorm(emb, enorm) + RMSNorm(h_in, hnorm) -> concat -> eh_proj
    std::vector<float> cat_eh(static_cast<size_t>(2 * D));
    host_rmsnorm(emb.data(), tensor_to_f32_vec(blk.nextn_enorm), cat_eh.data(), 1, D, arch_.norm_eps);
    host_rmsnorm(h_in, tensor_to_f32_vec(blk.nextn_hnorm), cat_eh.data() + D, 1, D, arch_.norm_eps);
    std::vector<float> res(static_cast<size_t>(D));
    host_matvec(blk.nextn_eh_proj, cat_eh.data(), res.data(), 1);

    // 3. Pre-attn RMSNorm + optional shortcut norm
    std::vector<float> norm1(static_cast<size_t>(D)), norm2;
    host_rmsnorm(res.data(), tensor_to_f32_vec(blk.attn_norm), norm1.data(), 1, D, arch_.norm_eps);
    if (blk.has_shortcut_moe && blk.ffn_pre_exp_norm.data) {
      norm2.resize(static_cast<size_t>(D));
      host_rmsnorm(res.data(), tensor_to_f32_vec(blk.ffn_pre_exp_norm), norm2.data(), 1, D, arch_.norm_eps);
    }

    // 4. MQA Attention (last DSA cache slot belongs to blk.40)
    const int32_t di = n_dsa_layers_ - 1;
    std::vector<float> Q(static_cast<size_t>(nh) * hd), K(static_cast<size_t>(hd)), V(static_cast<size_t>(hd));
    host_matvec(blk.attn_q, norm1.data(), Q.data(), 1);
    host_matvec(blk.attn_k, norm1.data(), K.data(), 1);
    host_matvec(blk.attn_v, norm1.data(), V.data(), 1);
    auto& sl = host_slots_[static_cast<size_t>(active_slot_)];
    auto& kc = sl.dsa_k[static_cast<size_t>(di)];
    auto& vc = sl.dsa_v[static_cast<size_t>(di)];
    std::memcpy(kc.data() + static_cast<size_t>(m_pos) * hd, K.data(), static_cast<size_t>(hd) * sizeof(float));
    std::memcpy(vc.data() + static_cast<size_t>(m_pos) * hd, V.data(), static_cast<size_t>(hd) * sizeof(float));

    std::vector<float> aout(static_cast<size_t>(nh) * hd, 0.0f);
    const float sc = 1.0f / std::sqrt(static_cast<float>(hd));
    const int32_t slen = m_pos + 1;
    for (int32_t h = 0; h < nh; ++h) {
      const float* qh = Q.data() + static_cast<size_t>(h) * hd;
      std::vector<float> scs(static_cast<size_t>(slen));
      float mx = -1e30f;
      for (int32_t t = 0; t < slen; ++t) {
        float d = 0.0f;
        const float* kt = kc.data() + static_cast<size_t>(t) * hd;
        for (int32_t i = 0; i < hd; ++i) d += qh[i] * kt[i];
        scs[t] = d * sc;
        mx = std::max(mx, scs[t]);
      }
      float sm = 0.0f;
      for (int32_t t = 0; t < slen; ++t) { scs[t] = std::exp(scs[t] - mx); sm += scs[t]; }
      float* oh = aout.data() + static_cast<size_t>(h) * hd;
      for (int32_t t = 0; t < slen; ++t) {
        const float p = scs[t] / sm;
        const float* vt = vc.data() + static_cast<size_t>(t) * hd;
        for (int32_t i = 0; i < hd; ++i) oh[i] += p * vt[i];
      }
    }
    std::vector<float> aupd(static_cast<size_t>(D));
    host_matvec(blk.attn_out, aout.data(), aupd.data(), 1);
    for (int32_t c = 0; c < D; ++c) res[c] += aupd[c];

    // 5. Post-attn RMSNorm + Shared & Routed Latent MXFP4 MoE
    std::vector<float> fn(static_cast<size_t>(D)), ffn_upd(static_cast<size_t>(D), 0.0f);
    host_rmsnorm(res.data(), tensor_to_f32_vec(blk.ffn_norm), fn.data(), 1, D, arch_.norm_eps);
    const int32_t Hs = static_cast<int32_t>(blk.ffn_up_shexp.ne[1]);
    std::vector<float> sh(static_cast<size_t>(Hs));
    host_matvec(blk.ffn_up_shexp, fn.data(), sh.data(), 1);
    for (auto& v : sh) v = host_clamped_relu2(v, arch_.clamp_scale);
    host_matvec(blk.ffn_down_shexp, sh.data(), ffn_upd.data(), 1);

    const auto& rin = norm2.empty() ? fn : norm2;
    const int32_t E = arch_.n_experts;
    const int32_t L = arch_.moe_latent_dim;
    const int32_t He = arch_.expert_hidden_dim;
    std::vector<float> rlog(static_cast<size_t>(E));
    host_matvec(blk.ffn_gate_inp, rin.data(), rlog.data(), 1);
    auto rb = blk.ffn_exp_probs_b.data ? tensor_to_f32_vec(blk.ffn_exp_probs_b) : std::vector<float>(E, 0.0f);
    std::vector<float> lin(static_cast<size_t>(L));
    host_matvec(blk.ffn_latent_down, rin.data(), lin.data(), 1);
    std::vector<float> lout(static_cast<size_t>(L), 0.0f);
    std::vector<std::pair<float, int32_t>> keys(E);
    std::vector<float> scs(E);
    for (int32_t e = 0; e < E; ++e) {
      scs[e] = 1.0f / (1.0f + std::exp(-rlog[e]));
      keys[e] = {arch_.router_bias_in_score_space ? (scs[e] + rb[e]) : (rlog[e] + rb[e]), -e};
    }
    std::partial_sort(keys.begin(), keys.begin() + arch_.top_k, keys.end(),
                      std::greater<std::pair<float, int32_t>>());
    float wsum = 0.0f;
    for (int32_t k = 0; k < arch_.top_k; ++k) wsum += scs[-keys[k].second];
    std::vector<float> eh(static_cast<size_t>(He)), eo(static_cast<size_t>(L));
    for (int32_t k = 0; k < arch_.top_k; ++k) {
      const int32_t eid = -keys[k].second;
      const float wk = scs[eid] / wsum * arch_.routed_scale;
      host_mxfp4_matvec_exp(blk.ffn_up_exps, eid, lin.data(), eh.data());
      for (auto& v : eh) v = host_clamped_relu2(v, arch_.clamp_scale);
      host_mxfp4_matvec_exp(blk.ffn_down_exps, eid, eh.data(), eo.data());
      for (int32_t j = 0; j < L; ++j) lout[j] += wk * eo[j];
    }
    host_rmsnorm(lout.data(), tensor_to_f32_vec(blk.ffn_routed_norm), lout.data(), 1, L, arch_.norm_eps);
    std::vector<float> rup(static_cast<size_t>(D));
    host_matvec(blk.ffn_latent_up, lout.data(), rup.data(), 1);
    for (int32_t c = 0; c < D; ++c) res[c] += ffn_upd[c] + rup[c];

    host_rmsnorm(res.data(), tensor_to_f32_vec(blk.nextn_shared_head_norm),
                 sl.mtp_last_h.data(), 1, D, arch_.norm_eps);

    if (compute_logits) {
      std::vector<float> logits(static_cast<size_t>(arch_.vocab_size));
      host_matvec(host_weights_.output_weight, sl.mtp_last_h.data(), logits.data(), 1);
      int32_t best = 0;
      for (int32_t v = 1; v < arch_.vocab_size; ++v) if (logits[v] > logits[best]) best = v;
      out_tok = best;
    } else {
      out_tok = 0;
    }
    return true;
  }

  std::unique_ptr<HearthGgufBundle> host_bundle_;
  NemoChonkModelWeights host_weights_{};
  std::vector<HostSlotState> host_slots_;
#endif

  NemoChonkInitOptions opts_{};
  NemoChonkArchConfig arch_{};
  bool initialized_ = false;
  bool model_loaded_ = false;
  int32_t n_gdp_layers_ = 0;
  int32_t n_dsa_layers_ = 0;
  int32_t active_slot_ = 0;
};

}  // namespace kps::keel
