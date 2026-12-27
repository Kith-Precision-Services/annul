// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// Clean-room Apache-2.0 Catalyst-CUDA Compute Runtime for Gemma-4 Text & Multimodal Ops.
// Mirrors the Gemma4VulkanRuntime interface using direct libcuda.so.1 (zero libcudart,
// zero libcublas) and native BF16 Tensor Core GEMM (mma.sync.m16n8k16.f32.bf16.bf16.f32).

#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

#include "kps/keel/catalyst_cuda_runtime.hpp"
#include "kps/keel/gemma4_vision.hpp"
#include "kps/keel/gemma4_vulkan_runtime.hpp"

namespace kps::keel::gemma4_cuda {

class Gemma4CudaRuntime {
 public:
  using Buffer = kps::keel::gemma4_vulkan::VulkanBuffer;
  using HostPiece = kps::keel::gemma4_vulkan::HostPiece;
  using CopyPiece = kps::keel::gemma4_vulkan::CopyPiece;
  using ReadPiece = kps::keel::gemma4_vulkan::ReadPiece;
  using DeviceInfo = kps::keel::gemma4_vulkan::VulkanDeviceInfo;
  using GemmDtype = kps::keel::gemma4_vulkan::GemmDtype;
  using RmsNormMode = kps::keel::gemma4_vulkan::RmsNormMode;
  using RopeMode = kps::keel::gemma4_vulkan::RopeMode;
  using ElementwiseMode = kps::keel::gemma4_vulkan::ElementwiseMode;

  Gemma4CudaRuntime() = default;
  ~Gemma4CudaRuntime() { shutdown(); }

  Gemma4CudaRuntime(const Gemma4CudaRuntime&) = delete;
  Gemma4CudaRuntime& operator=(const Gemma4CudaRuntime&) = delete;

  [[nodiscard]] bool init(kps::keel::catalyst_cuda::CudaRuntime* rt,
                          const kps::keel::catalyst_cuda::CudaModule* mod,
                          std::string& err) {
    shutdown();
    if (!rt || !rt->is_initialized()) {
      err = "Gemma4CudaRuntime: CudaRuntime is not initialized";
      return false;
    }
    if (!mod || !mod->valid()) {
      err = "Gemma4CudaRuntime: CudaModule (--cubin gemma4_sm_*.cubin) is not loaded";
      return false;
    }
    rt_ = rt;
    mod_ = mod;
    auto req = [&](const char* name, const kps::keel::catalyst_cuda::CudaKernelInfo*& out) -> bool {
      out = nullptr;
      for (const auto& k : mod_->kernels) {
        if (k.name == name) { out = &k; break; }
      }
      if (!out) {
        err = std::string("Gemma4CudaRuntime: missing CUDA kernel in cubin: ") + name;
        return false;
      }
      return true;
    };
    if (!req("gemma4_gemv_q8_0_f32", k_gemv_q8_) ||
        !req("gemma4_gemm_bf16_f32", k_gemm_bf16_) ||
        !req("gemma4_gemm_f32", k_gemm_f32_) ||
        !req("gemma4_rmsnorm_f32", k_rmsnorm_) ||
        !req("gemma4_rope_f32", k_rope_) ||
        !req("gemma4_attn_fp16_f32", k_attn_) ||
        !req("gemma4_elementwise_f32", k_elem_) ||
        !req("gemma4_kv_write_fp16", k_kv_write_)) {
      shutdown();
      return false;
    }
    auto opt = [&](const char* name) -> const kps::keel::catalyst_cuda::CudaKernelInfo* {
      for (const auto& k : mod_->kernels) {
        if (k.name == name) return &k;
      }
      return nullptr;
    };
    k_gemv_bf16_vec_ = opt("gemma4_gemv_bf16_vec_f32");
    k_gemm_bf16_tc_ = opt("gemma4_gemm_bf16_tc_f32");
    k_gemm_bf16_tc_64x128_ = opt("gemma4_gemm_bf16_tc_64x128_f32");
    k_gemm_f32_tiled_ = opt("gemma4_gemm_f32_tiled_f32");
    k_attn_warp_ = opt("gemma4_attn_fp16_warp_f32");
    k_attn_tc_d256_ = opt("gemma4_attn_fp16_tc_d256_f32");
    k_attn_tc_d512_ = opt("gemma4_attn_fp16_tc_d512_f32");
    k_attn_rows_d256_ = opt("gemma4_attn_rows_tc_d256_f32");
    k_attn_rows_d512_ = opt("gemma4_attn_rows_tc_d512_f32");
    k_layout_ops_ = opt("gemma4_layout_ops_f32");
    k_engram_gate_ = opt("gemma4_engram_gate_f32");
    k_engram_v3_gate_ = opt("gemma4_engram_v3_gate_sconv_f32");
    k_vision_attn_ = opt("gemma4_vision_attn_tiled_f32");
    k_softcap_ = opt("gemma4_softcap_f32");

    info_.device_name = rt_->device_name();
    info_.is_discrete = true;
    info_.total_vram_bytes = rt_->total_vram_bytes();
    info_.active_allocated_bytes = 0u;
    initialized_ = true;
    return true;
  }

  void shutdown() noexcept {
    release_mm_cache_locked();
    initialized_ = false;
    rt_ = nullptr;
    mod_ = nullptr;
    k_gemv_q8_ = nullptr;
    k_gemm_bf16_ = nullptr;
    k_gemv_bf16_vec_ = nullptr;
    k_gemm_bf16_tc_ = nullptr;
    k_gemm_bf16_tc_64x128_ = nullptr;
    k_gemm_f32_ = nullptr;
    k_gemm_f32_tiled_ = nullptr;
    k_rmsnorm_ = nullptr;
    k_rope_ = nullptr;
    k_attn_ = nullptr;
    k_attn_warp_ = nullptr;
    k_attn_tc_d256_ = nullptr;
    k_attn_tc_d512_ = nullptr;
    k_attn_rows_d256_ = nullptr;
    k_attn_rows_d512_ = nullptr;
    k_layout_ops_ = nullptr;
    k_engram_gate_ = nullptr;
    k_engram_v3_gate_ = nullptr;
    k_elem_ = nullptr;
    k_kv_write_ = nullptr;
    k_vision_attn_ = nullptr;
    k_softcap_ = nullptr;
    info_ = DeviceInfo{};
  }

  [[nodiscard]] bool is_initialized() const noexcept { return initialized_; }
  [[nodiscard]] bool has_layout_ops() const noexcept { return k_layout_ops_ != nullptr; }
  [[nodiscard]] bool has_attn_rows() const noexcept {
    return k_attn_rows_d256_ != nullptr && k_attn_rows_d512_ != nullptr;
  }
  [[nodiscard]] bool has_engram_gate() const noexcept { return k_engram_gate_ != nullptr; }
  [[nodiscard]] bool has_engram_v3_gate() const noexcept { return k_engram_v3_gate_ != nullptr; }
  [[nodiscard]] bool has_softcap() const noexcept { return k_softcap_ != nullptr; }
  [[nodiscard]] size_t query_free_vram_bytes() const noexcept {
    return (initialized_ && rt_) ? rt_->query_free_vram_bytes() : 0u;
  }
  [[nodiscard]] const DeviceInfo& device_info() const noexcept { return info_; }

  [[nodiscard]] bool alloc_buffer(uint64_t bytes,
                                  bool /*host_visible*/,
                                  Buffer& out,
                                  std::string& err) {
    out = Buffer{};
    if (!initialized_) {
      err = "Gemma4CudaRuntime: not initialized";
      return false;
    }
    std::lock_guard<std::mutex> lk(alloc_mu_);
    const size_t sz = std::max<size_t>(static_cast<size_t>(bytes), 256u);
    kps::keel::catalyst_cuda::CudaDeviceBuffer cbuf{};
    if (!rt_->alloc_device(sz, cbuf, err)) return false;
    out.handle = reinterpret_cast<void*>(static_cast<uintptr_t>(cbuf.dptr));
    out.size = cbuf.size;
    out.offset = 0u;
    out.host_visible = false;
    out.device_local = true;
    info_.active_allocated_bytes += cbuf.size;
    return true;
  }

  void free_buffer(Buffer& buf) noexcept {
    std::lock_guard<std::mutex> lk(alloc_mu_);
    if (rt_ && buf.handle != nullptr) {
      kps::keel::catalyst_cuda::CudaDeviceBuffer cbuf{};
      cbuf.dptr = static_cast<kps::keel::catalyst_cuda::CUdeviceptr>(
          reinterpret_cast<uintptr_t>(buf.handle));
      cbuf.size = static_cast<size_t>(buf.size);
      if (info_.active_allocated_bytes >= buf.size) {
        info_.active_allocated_bytes -= buf.size;
      } else {
        info_.active_allocated_bytes = 0u;
      }
      rt_->free_device(cbuf);
    }
    buf = Buffer{};
  }

  [[nodiscard]] bool upload(const Buffer& dst,
                            const void* src,
                            uint64_t bytes,
                            uint64_t dst_offset,
                            std::string& err) {
    if (bytes == 0u) return true;
    if (!initialized_ || !dst.valid()) {
      err = "Gemma4CudaRuntime::upload: invalid state/buffer";
      return false;
    }
    // Issue H2D on the same non-blocking CUDA stream (not stream 0) and sync before returning so
    // ephemeral host buffers are safe AND subsequent kernels strictly observe the completed DMA.
    void* ptr = reinterpret_cast<void*>(
        reinterpret_cast<uintptr_t>(dst.handle) + static_cast<uintptr_t>(dst.offset + dst_offset));
    if (!rt_->copy_h2d_async(ptr, src, static_cast<size_t>(bytes), err)) return false;
    return rt_->synchronize(err);
  }

  [[nodiscard]] bool download(void* dst,
                              const Buffer& src,
                              uint64_t bytes,
                              uint64_t src_offset,
                              std::string& err) {
    if (bytes == 0u) return true;
    if (!initialized_ || !src.valid()) {
      err = "Gemma4CudaRuntime::download: invalid state/buffer";
      return false;
    }
    if (!rt_->synchronize(err)) return false;
    const void* ptr = reinterpret_cast<const void*>(
        reinterpret_cast<uintptr_t>(src.handle) + static_cast<uintptr_t>(src.offset + src_offset));
    return rt_->copy_d2h(dst, ptr, static_cast<size_t>(bytes), err);
  }

  [[nodiscard]] bool begin_batch(std::string& /*err*/) { return initialized_; }
  [[nodiscard]] bool end_and_submit(std::string& err) {
    return initialized_ ? rt_->synchronize(err) : false;
  }

  [[nodiscard]] bool batch_upload(const Buffer& dst, const HostPiece* pieces, size_t n, std::string& err) {
    // Neighbours in the target go as one transfer; the host bytes are free when this returns.
    for (size_t i = 0u; i < n;) {
      batch_host_.clear();
      const uint64_t start = pieces[i].dst_offset;
      uint64_t end = start;
      for (; i < n && pieces[i].dst_offset == end; ++i) {
        if (!pieces[i].src || dst.offset + end + pieces[i].bytes > dst.size) {
          err = "Gemma4CudaRuntime: invalid batch upload range";
          return false;
        }
        const auto* src = static_cast<const uint8_t*>(pieces[i].src);
        batch_host_.insert(batch_host_.end(), src, src + pieces[i].bytes);
        end += pieces[i].bytes;
      }
      if (!upload(dst, batch_host_.data(), end - start, start, err)) return false;
    }
    return true;
  }

  [[nodiscard]] bool batch_copy(const Buffer& src, const Buffer& dst, const CopyPiece* pieces, size_t n,
                                std::string& err) {
    for (size_t i = 0u; i < n; ++i) {
      const auto& p = pieces[i];
      if (src.offset + p.src_offset + p.bytes > src.size || dst.offset + p.dst_offset + p.bytes > dst.size) {
        err = "Gemma4CudaRuntime: invalid batch copy range";
        return false;
      }
      if (p.bytes > 0u &&
          !rt_->copy_d2d(reinterpret_cast<void*>(dptr(dst) + p.dst_offset),
                         reinterpret_cast<const void*>(dptr(src) + p.src_offset), p.bytes, err)) {
        return false;
      }
    }
    return true;
  }

  // One stream runs everything in order, so the read simply takes its turn.
  [[nodiscard]] bool batch_read(const Buffer& src, const ReadPiece* pieces, size_t n, std::string& err) {
    for (size_t i = 0u; i < n; ++i) {
      if (src.offset + pieces[i].src_offset + pieces[i].bytes > src.size) {
        err = "Gemma4CudaRuntime: invalid batch read range";
        return false;
      }
      if (!rt_->copy_d2h(pieces[i].dst, reinterpret_cast<const void*>(dptr(src) + pieces[i].src_offset),
                         pieces[i].bytes, err)) {
        return false;
      }
    }
    return true;
  }

  [[nodiscard]] bool dispatch_attn_rows(const Buffer& q_f32,
                                        const Buffer& k_fp16,
                                        const Buffer& v_fp16,
                                        const Buffer& kv_span_u32x2,
                                        const Buffer& out_f32,
                                        uint32_t n_q_heads,
                                        uint32_t n_kv_heads,
                                        uint32_t head_dim,
                                        uint32_t kv_len,
                                        uint32_t q_rows,
                                        float scale,
                                        std::string& err) {
    const auto* kernel = head_dim == 256u ? k_attn_rows_d256_ : head_dim == 512u ? k_attn_rows_d512_ : nullptr;
    if (!kernel) {
      err = "Gemma4CudaRuntime: no packed attention kernel for this head size in the cubin";
      return false;
    }
    uint64_t p_q = dptr(q_f32), p_k = dptr(k_fp16), p_v = dptr(v_fp16), p_s = dptr(kv_span_u32x2),
             p_o = dptr(out_f32);
    void* args[] = {&p_q, &p_k, &p_v, &p_s, &p_o, &n_q_heads, &n_kv_heads, &kv_len, &q_rows, &scale};
    return rt_->launch_raw(*kernel, n_q_heads, (q_rows + 31u) / 32u, 1u, 256u, 1u, 1u, args, err);
  }
  [[nodiscard]] bool synchronize(std::string& err) {
    return initialized_ ? rt_->synchronize(err) : false;
  }

  [[nodiscard]] bool dispatch_gemv_q8(const Buffer& w_q8,
                                      const Buffer& x_f32,
                                      const Buffer* bias_f32,
                                      const Buffer& y_f32,
                                      uint32_t rows,
                                      uint32_t cols,
                                      uint32_t batch,
                                      uint32_t out_stride,
                                      std::string& err) {
    uint64_t p_w = dptr(w_q8), p_x = dptr(x_f32), p_b = dptr_opt(bias_f32), p_y = dptr(y_f32);
    void* args[] = {&p_w, &p_x, &p_b, &p_y, &rows, &cols, &batch, &out_stride};
    return rt_->launch_raw(*k_gemv_q8_, rows, batch, 1u, 256u, 1u, 1u, args, err);
  }

  [[nodiscard]] bool dispatch_gemm(const Buffer& w_buf,
                                   const Buffer& x_f32,
                                   const Buffer* bias_f32,
                                   const Buffer& y_f32,
                                   uint32_t rows,
                                   uint32_t cols,
                                   uint32_t batch,
                                   GemmDtype dtype,
                                   uint32_t out_stride,
                                   std::string& err,
                                   bool /*same_input*/ = false) {
    uint64_t p_w = dptr(w_buf), p_x = dptr(x_f32), p_b = dptr_opt(bias_f32), p_y = dptr(y_f32);
    if (dtype == GemmDtype::BF16) {
      if (batch == 1u && k_gemv_bf16_vec_ != nullptr) {
        void* args[] = {&p_w, &p_x, &p_b, &p_y, &rows, &cols, &out_stride};
        return rt_->launch_raw(*k_gemv_bf16_vec_, (rows + 7u) / 8u, 1u, 1u, 256u, 1u, 1u, args, err);
      }
      if (batch >= 48u && rows >= 128u && k_gemm_bf16_tc_64x128_ != nullptr) {
        void* args[] = {&p_w, &p_x, &p_b, &p_y, &rows, &cols, &batch, &out_stride};
        return rt_->launch_raw(*k_gemm_bf16_tc_64x128_, (rows + 127u) / 128u,
                               (batch + 63u) / 64u, 1u, 256u, 1u, 1u, args, err);
      }
      if (batch >= 2u && k_gemm_bf16_tc_ != nullptr) {
        void* args[] = {&p_w, &p_x, &p_b, &p_y, &rows, &cols, &batch, &out_stride};
        return rt_->launch_raw(*k_gemm_bf16_tc_, (rows + 63u) / 64u, (batch + 31u) / 32u, 1u,
                               128u, 1u, 1u, args, err);
      }
      void* args[] = {&p_w, &p_x, &p_b, &p_y, &rows, &cols, &batch, &out_stride};
      return rt_->launch_raw(*k_gemm_bf16_, rows, batch, 1u, 256u, 1u, 1u, args, err);
    }
    if (batch >= 2u && k_gemm_f32_tiled_ != nullptr) {
      void* args[] = {&p_w, &p_x, &p_b, &p_y, &rows, &cols, &batch, &out_stride};
      return rt_->launch_raw(*k_gemm_f32_tiled_, (rows + 31u) / 32u, (batch + 31u) / 32u, 1u,
                             16u, 16u, 1u, args, err);
    }
    void* args[] = {&p_w, &p_x, &p_b, &p_y, &rows, &cols, &batch, &out_stride};
    return rt_->launch_raw(*k_gemm_f32_, rows, batch, 1u, 256u, 1u, 1u, args, err);
  }

  [[nodiscard]] bool dispatch_rmsnorm(const Buffer& x_f32,
                                      const Buffer* w_buf,
                                      const Buffer& y_f32,
                                      uint32_t rows,
                                      uint32_t cols,
                                      RmsNormMode mode,
                                      float eps,
                                      std::string& err) {
    uint64_t p_x = dptr(x_f32), p_w = dptr_opt(w_buf), p_y = dptr(y_f32);
    uint32_t m = static_cast<uint32_t>(mode);
    void* args[] = {&p_x, &p_w, &p_y, &rows, &cols, &m, &eps};
    return rt_->launch_raw(*k_rmsnorm_, rows, 1u, 1u, 256u, 1u, 1u, args, err);
  }

  [[nodiscard]] bool dispatch_rope(const Buffer& qk_f32,
                                   const Buffer& pos_i32,
                                   uint32_t num_tokens,
                                   uint32_t num_heads,
                                   uint32_t head_dim,
                                   uint32_t rotary_dim,
                                   RopeMode mode,
                                   float theta,
                                   std::string& err) {
    uint64_t p_qk = dptr(qk_f32), p_pos = dptr(pos_i32);
    uint32_t m = static_cast<uint32_t>(mode);
    const uint32_t pairs = (mode == RopeMode::VisionAxial2D) ? rotary_dim : (rotary_dim >> 1u);
    const uint32_t gx = (pairs + 127u) / 128u;
    void* args[] = {&p_qk, &p_pos, &num_tokens, &num_heads, &head_dim, &rotary_dim, &m, &theta};
    return rt_->launch_raw(*k_rope_, gx, num_heads, num_tokens, 128u, 1u, 1u, args, err);
  }

  [[nodiscard]] bool dispatch_attn(const Buffer& q_f32,
                                   const Buffer& k_fp16,
                                   const Buffer& v_fp16,
                                   const Buffer& out_f32,
                                   uint32_t n_q_heads,
                                   uint32_t n_kv_heads,
                                   uint32_t head_dim,
                                   uint32_t kv_len,
                                   uint32_t q_pos,
                                   uint32_t q_rows,
                                   uint32_t sliding_window,
                                   uint32_t ring_cap,
                                   float scale,
                                   std::string& err) {
    if (q_rows == 0u || n_q_heads == 0u) return true;
    uint64_t p_q = dptr(q_f32), p_k = dptr(k_fp16), p_v = dptr(v_fp16), p_o = dptr(out_f32);
    if (q_rows >= 16u) {
      if (head_dim == 512u && k_attn_tc_d512_ != nullptr) {
        void* args[] = {&p_q, &p_k, &p_v, &p_o, &n_q_heads, &n_kv_heads, &head_dim,
                        &kv_len, &q_pos, &q_rows, &sliding_window, &ring_cap, &scale};
        return rt_->launch_raw(*k_attn_tc_d512_, n_q_heads, (q_rows + 31u) / 32u, 1u,
                               256u, 1u, 1u, args, err);
      }
      if (head_dim == 256u && k_attn_tc_d256_ != nullptr) {
        void* args[] = {&p_q, &p_k, &p_v, &p_o, &n_q_heads, &n_kv_heads, &head_dim,
                        &kv_len, &q_pos, &q_rows, &sliding_window, &ring_cap, &scale};
        return rt_->launch_raw(*k_attn_tc_d256_, n_q_heads, (q_rows + 31u) / 32u, 1u,
                               256u, 1u, 1u, args, err);
      }
    }
    if (k_attn_warp_ != nullptr && head_dim <= 512u && (head_dim & 1u) == 0u) {
      void* args[] = {&p_q, &p_k, &p_v, &p_o, &n_q_heads, &n_kv_heads, &head_dim,
                      &kv_len, &q_pos, &q_rows, &sliding_window, &ring_cap, &scale};
      return rt_->launch_raw(*k_attn_warp_, n_q_heads, (q_rows + 3u) / 4u, 1u, 128u, 1u, 1u, args, err);
    }
    void* args[] = {&p_q, &p_k, &p_v, &p_o, &n_q_heads, &n_kv_heads, &head_dim,
                    &kv_len, &q_pos, &sliding_window, &ring_cap, &scale};
    return rt_->launch_raw(*k_attn_, n_q_heads, q_rows, 1u, 128u, 1u, 1u, args, err);
  }

  [[nodiscard]] bool dispatch_layout_ops(const Buffer& src_f32,
                                         const Buffer* idx_u32,
                                         const Buffer& dst_f32,
                                         uint32_t mode,
                                         uint32_t d0,
                                         uint32_t d1,
                                         uint32_t d2,
                                         uint32_t d3,
                                         uint32_t d4,
                                         uint32_t total_elems,
                                         std::string& err) {
    if (total_elems == 0u) return true;
    if (!k_layout_ops_) {
      err = "Gemma4CudaRuntime: missing gemma4_layout_ops_f32 in cubin";
      return false;
    }
    uint64_t p_src = dptr(src_f32), p_idx = dptr_opt(idx_u32), p_dst = dptr(dst_f32);
    const uint32_t gx = (total_elems + 255u) / 256u;
    void* args[] = {&p_src, &p_idx, &p_dst, &mode, &d0, &d1, &d2, &d3, &d4};
    return rt_->launch_raw(*k_layout_ops_, gx, 1u, 1u, 256u, 1u, 1u, args, err);
  }

  [[nodiscard]] bool dispatch_engram_gate(const Buffer& h_io_f32,
                                          const Buffer& k_raw_f32,
                                          const Buffer& v_raw_f32,
                                          const Buffer& q_norm_f32,
                                          const Buffer& k_norm_f32,
                                          uint32_t rows,
                                          uint32_t cols,
                                          float eps,
                                          float inv_sqrt_h,
                                          std::string& err) {
    if (rows == 0u || cols == 0u) return true;
    if (!k_engram_gate_) {
      err = "Gemma4CudaRuntime: missing gemma4_engram_gate_f32 in cubin";
      return false;
    }
    uint64_t p_h = dptr(h_io_f32), p_k = dptr(k_raw_f32), p_v = dptr(v_raw_f32),
             p_qn = dptr(q_norm_f32), p_kn = dptr(k_norm_f32);
    void* args[] = {&p_h, &p_k, &p_v, &p_qn, &p_kn, &rows, &cols, &eps, &inv_sqrt_h};
    return rt_->launch_raw(*k_engram_gate_, rows, 1u, 1u, 256u, 1u, 1u, args, err);
  }

  [[nodiscard]] bool dispatch_engram_v3_gate(const Buffer& h_io_f32,
                                             const Buffer& k_raw_f32,
                                             const Buffer& u_ctx_f32,
                                             const Buffer& q_norm_f32,
                                             const Buffer& k_norm_f32,
                                             const Buffer& sconv_dw_f32,
                                             const Buffer& loop_gamma_f32,
                                             uint32_t rows,
                                             uint32_t cols,
                                             uint32_t lead,
                                             uint32_t k_lead,
                                             uint32_t loop_step,
                                             float eps,
                                             float inv_sqrt_h,
                                             std::string& err) {
    if (rows == 0u || cols == 0u) return true;
    if (!k_engram_v3_gate_) {
      err = "Gemma4CudaRuntime: missing gemma4_engram_v3_gate_sconv_f32 in cubin";
      return false;
    }
    uint64_t p_h = dptr(h_io_f32), p_k = dptr(k_raw_f32), p_u = dptr(u_ctx_f32),
             p_qn = dptr(q_norm_f32), p_kn = dptr(k_norm_f32),
             p_sc = dptr(sconv_dw_f32), p_lg = dptr(loop_gamma_f32);
    void* args[] = {&p_h, &p_k, &p_u, &p_qn, &p_kn, &p_sc, &p_lg,
                    &rows, &cols, &lead, &k_lead, &loop_step, &eps, &inv_sqrt_h};
    return rt_->launch_raw(*k_engram_v3_gate_, rows, 1u, 1u, 256u, 1u, 1u, args, err);
  }

  [[nodiscard]] bool dispatch_elementwise(const Buffer& a_f32,
                                          const Buffer* b_f32,
                                          const Buffer& out_f32,
                                          uint32_t count,
                                          ElementwiseMode mode,
                                          float p0,
                                          float p1,
                                          std::string& err) {
    uint64_t p_a = dptr(a_f32), p_b = dptr_opt(b_f32), p_o = dptr(out_f32);
    uint32_t m = static_cast<uint32_t>(mode);
    const uint32_t gx = (count + 255u) / 256u;
    void* args[] = {&p_a, &p_b, &p_o, &count, &m, &p0, &p1};
    return rt_->launch_raw(*k_elem_, gx, 1u, 1u, 256u, 1u, 1u, args, err);
  }

  [[nodiscard]] bool dispatch_softcap(const Buffer& data_f32,
                                      uint32_t count,
                                      float cap,
                                      std::string& err) {
    if (count == 0u || cap <= 0.0f) return true;
    if (!k_softcap_) {
      err = "Gemma4CudaRuntime: missing gemma4_softcap_f32 in cubin";
      return false;
    }
    uint64_t p_d = dptr(data_f32);
    const uint32_t gx = (count + 255u) / 256u;
    void* args[] = {&p_d, &count, &cap};
    return rt_->launch_raw(*k_softcap_, gx, 1u, 1u, 256u, 1u, 1u, args, err);
  }

  [[nodiscard]] bool dispatch_kv_write_fp16(const Buffer& k_f32,
                                            const Buffer& v_f32,
                                            const Buffer& k_fp16,
                                            const Buffer& v_fp16,
                                            uint32_t num_tokens,
                                            uint32_t n_kv_heads,
                                            uint32_t head_dim,
                                            uint32_t pos_start,
                                            uint32_t ring_cap,
                                            std::string& err) {
    uint64_t p_kf = dptr(k_f32), p_vf = dptr(v_f32), p_kh = dptr(k_fp16), p_vh = dptr(v_fp16);
    const uint32_t half_hd = head_dim >> 1u;
    const uint32_t gx = (half_hd + 127u) / 128u;
    void* args[] = {&p_kf, &p_vf, &p_kh, &p_vh, &num_tokens, &n_kv_heads, &head_dim, &pos_start, &ring_cap};
    return rt_->launch_raw(*k_kv_write_, gx, n_kv_heads, num_tokens, 128u, 1u, 1u, args, err);
  }

  [[nodiscard]] bool dispatch_vision_attn(const Buffer& q_f32,
                                          const Buffer& k_f32,
                                          const Buffer& v_f32,
                                          const Buffer& valid_mask_u32,
                                          const Buffer& out_f32,
                                          uint32_t seq_len,
                                          uint32_t n_heads,
                                          uint32_t head_dim,
                                          float scale,
                                          std::string& err) {
    if (!k_vision_attn_) {
      err = "Gemma4CudaRuntime: missing gemma4_vision_attn_tiled_f32";
      return false;
    }
    uint64_t p_q = dptr(q_f32), p_k = dptr(k_f32), p_v = dptr(v_f32), p_m = dptr(valid_mask_u32), p_o = dptr(out_f32);
    void* args[] = {&p_q, &p_k, &p_v, &p_m, &p_o, &seq_len, &n_heads, &head_dim, &scale};
    return rt_->launch_raw(*k_vision_attn_, (seq_len + 3u) / 4u, n_heads, 1u, 128u, 1u, 1u, args, err);
  }

  // Thread-safe CUDA accelerator for Gemma-4 Vision & Audio encoder linears (BF16 Tensor Core / F32).
  [[nodiscard]] bool mm_linear_f32(const uint8_t* w_data,
                                   size_t w_bytes,
                                   bool is_bf16,
                                   const float* x,
                                   const float* bias_f32,
                                   float* y,
                                   uint32_t out_dim,
                                   uint32_t in_dim,
                                   uint32_t n_tokens) {
    if (!initialized_ || !w_data || !x || !y || out_dim == 0u || in_dim == 0u || n_tokens == 0u) {
      return false;
    }
    const size_t elem_sz = is_bf16 ? 2u : 4u;
    const size_t need_w = static_cast<size_t>(out_dim) * in_dim * elem_sz;
    if (w_bytes < need_w) return false;

    std::lock_guard<std::mutex> lk(mm_mu_);
    std::string err;
    if (find_mm_weight(w_data, need_w) == mm_weight_cache_.end()) make_mm_room(need_w);
    const Buffer* w_buf = get_or_upload_mm_weight(w_data, need_w, err);
    if (!w_buf) return false;

    const uint64_t x_bytes = static_cast<uint64_t>(n_tokens) * in_dim * sizeof(float);
    const uint64_t y_bytes = static_cast<uint64_t>(n_tokens) * out_dim * sizeof(float);
    if (!ensure_scratch(mm_x_, x_bytes, err) || !ensure_scratch(mm_y_, y_bytes, err)) return false;

    const Buffer* b_buf = nullptr;
    if (bias_f32 != nullptr) {
      const uint64_t b_bytes = static_cast<uint64_t>(out_dim) * sizeof(float);
      if (!ensure_scratch(mm_bias_, b_bytes, err)) return false;
      if (!upload(mm_bias_, bias_f32, b_bytes, 0u, err)) return false;
      b_buf = &mm_bias_;
    }

    if (!upload(mm_x_, x, x_bytes, 0u, err)) return false;
    if (!dispatch_gemm(*w_buf, mm_x_, b_buf, mm_y_, out_dim, in_dim, n_tokens,
                       is_bf16 ? GemmDtype::BF16 : GemmDtype::F32, out_dim, err)) {
      return false;
    }
    return download(y, mm_y_, y_bytes, 0u, err);
  }

  // Thread-safe CUDA accelerator for Gemma-4 Vision bidirectional self-attention.
  [[nodiscard]] bool mm_vision_attn_f32(const float* q,
                                        const float* k,
                                        const float* v,
                                        const uint32_t* valid_mask,
                                        float* out,
                                        uint32_t seq_len,
                                        uint32_t n_heads,
                                        uint32_t head_dim,
                                        float scale) {
    if (!initialized_ || !k_vision_attn_ || !q || !k || !v || !valid_mask || !out ||
        seq_len == 0u || n_heads == 0u || head_dim == 0u || head_dim > 64u) {
      return false;
    }
    std::lock_guard<std::mutex> lk(mm_mu_);
    std::string err;
    const uint64_t qkv_bytes = static_cast<uint64_t>(seq_len) * n_heads * head_dim * sizeof(float);
    const uint64_t m_bytes = static_cast<uint64_t>(seq_len) * sizeof(uint32_t);
    if (!ensure_scratch(mm_q_, qkv_bytes, err) ||
        !ensure_scratch(mm_k_, qkv_bytes, err) ||
        !ensure_scratch(mm_v_, qkv_bytes, err) ||
        !ensure_scratch(mm_mask_, m_bytes, err) ||
        !ensure_scratch(mm_out_, qkv_bytes, err)) {
      return false;
    }
    if (!upload(mm_q_, q, qkv_bytes, 0u, err) ||
        !upload(mm_k_, k, qkv_bytes, 0u, err) ||
        !upload(mm_v_, v, qkv_bytes, 0u, err) ||
        !upload(mm_mask_, valid_mask, m_bytes, 0u, err)) {
      return false;
    }
    if (!dispatch_vision_attn(mm_q_, mm_k_, mm_v_, mm_mask_, mm_out_,
                              seq_len, n_heads, head_dim, scale, err)) {
      return false;
    }
    return download(out, mm_out_, qkv_bytes, 0u, err);
  }

  static bool mm_linear_trampoline(void* ctx,
                                   const uint8_t* w_data,
                                   size_t w_bytes,
                                   bool is_bf16,
                                   const float* x,
                                   const float* bias_f32,
                                   float* y,
                                   uint32_t out_dim,
                                   uint32_t in_dim,
                                   uint32_t n_tokens) {
    return ctx ? static_cast<Gemma4CudaRuntime*>(ctx)->mm_linear_f32(
                     w_data, w_bytes, is_bf16, x, bias_f32, y, out_dim, in_dim, n_tokens)
               : false;
  }

  // Full GPU-resident 16-layer Gemma-4 Vision Encoder: 1 upload, 0 mid-encoder syncs, 1 download!
  [[nodiscard]] bool mm_vision_encode_layers_f32(
      float* hidden_io,
      const int32_t* pos_xy,
      const uint32_t* valid_mask,
      uint32_t n_patches,
      uint32_t h,
      uint32_t nh,
      uint32_t hd,
      uint32_t ffn,
      float rms_eps,
      float rope_theta,
      bool use_clipped,
      const kps::keel::gemma4::mm_ops::MmVisionLayerDesc* layers,
      uint32_t num_layers) {
    if (!initialized_ || !k_vision_attn_ || !hidden_io || !pos_xy || !valid_mask || !layers ||
        n_patches == 0u || h == 0u || nh == 0u || hd == 0u || hd > 64u || ffn == 0u || num_layers == 0u) {
      return false;
    }
    // Q, K and V hold n_patches * h floats and are normed as n_patches * nh rows of hd.
    if (static_cast<uint64_t>(nh) * hd != h) return false;
    std::lock_guard<std::mutex> lk(mm_mu_);
    std::string err;

    const uint64_t h_bytes = static_cast<uint64_t>(n_patches) * h * sizeof(float);
    const uint64_t ffn_bytes = static_cast<uint64_t>(n_patches) * ffn * sizeof(float);
    const uint64_t pos_bytes = static_cast<uint64_t>(n_patches) * 2u * sizeof(int32_t);
    const uint64_t mask_bytes = static_cast<uint64_t>(n_patches) * sizeof(uint32_t);
    const uint64_t ln_h_bytes = static_cast<uint64_t>(h) * sizeof(float);
    const uint64_t ln_hd_bytes = static_cast<uint64_t>(hd) * sizeof(float);

    if (!ensure_scratch(mm_x_, h_bytes, err) ||
        !ensure_scratch(mm_y_, h_bytes, err) ||
        !ensure_scratch(mm_q_, h_bytes, err) ||
        !ensure_scratch(mm_k_, h_bytes, err) ||
        !ensure_scratch(mm_v_, h_bytes, err) ||
        !ensure_scratch(mm_out_, h_bytes, err) ||
        !ensure_scratch(mm_mask_, mask_bytes, err) ||
        !ensure_scratch(mm_pos_, pos_bytes, err) ||
        !ensure_scratch(mm_gate_, ffn_bytes, err) ||
        !ensure_scratch(mm_up_, ffn_bytes, err) ||
        !ensure_scratch(mm_clamp_, std::max(h_bytes, ffn_bytes), err) ||
        !ensure_scratch(mm_ln_h_, static_cast<uint64_t>(num_layers) * 4u * ln_h_bytes, err) ||
        !ensure_scratch(mm_ln_hd_, static_cast<uint64_t>(num_layers) * 2u * ln_hd_bytes, err)) {
      return false;
    }

    // Room for every weight this encode is missing is made before the first pointer below is taken.
    const auto proj_descs = [](const kps::keel::gemma4::mm_ops::MmVisionLayerDesc& L) {
      return std::array<const kps::keel::gemma4::mm_ops::MmVisionProjDesc*, 7>{
          &L.q, &L.k, &L.v, &L.o, &L.gate, &L.up, &L.down};
    };
    const std::array<uint32_t, 7> dims_o{h, h, h, h, ffn, ffn, h};
    const std::array<uint32_t, 7> dims_i{h, h, h, h, h, h, ffn};
    const auto weight_bytes = [&](const kps::keel::gemma4::mm_ops::MmVisionProjDesc& pd, size_t j) {
      return static_cast<size_t>(dims_o[j]) * dims_i[j] * (pd.is_bf16 ? 2u : 4u);
    };
    size_t missing_bytes = 0u;
    for (uint32_t li = 0u; li < num_layers; ++li) {
      const auto ps = proj_descs(layers[li]);
      for (size_t j = 0; j < ps.size(); ++j) {
        const size_t need = weight_bytes(*ps[j], j);
        if (ps[j]->w_bytes < need) return false;
        if (find_mm_weight(ps[j]->w_data, need) == mm_weight_cache_.end()) missing_bytes += need;
      }
    }
    make_mm_room(missing_bytes);

    // Pre-cache all layer linear weights & pack all tiny F32 layernorms in 2 single H2D uploads!
    std::vector<const Buffer*> w_ptrs(static_cast<size_t>(num_layers) * 7u, nullptr);
    std::vector<float> host_ln_h(static_cast<size_t>(num_layers) * 4u * h);
    std::vector<float> host_ln_hd(static_cast<size_t>(num_layers) * 2u * hd);
    for (uint32_t li = 0u; li < num_layers; ++li) {
      const auto& L = layers[li];
      const auto ps = proj_descs(L);
      for (size_t j = 0; j < ps.size(); ++j) {
        const Buffer* w = get_or_upload_mm_weight(ps[j]->w_data, weight_bytes(*ps[j], j), err);
        if (!w) return false;
        w_ptrs[static_cast<size_t>(li) * 7u + j] = w;
      }
      std::memcpy(host_ln_h.data() + (static_cast<size_t>(li) * 4u + 0u) * h, L.in_ln, ln_h_bytes);
      std::memcpy(host_ln_h.data() + (static_cast<size_t>(li) * 4u + 1u) * h, L.post_attn_ln, ln_h_bytes);
      std::memcpy(host_ln_h.data() + (static_cast<size_t>(li) * 4u + 2u) * h, L.pre_ffn_ln, ln_h_bytes);
      std::memcpy(host_ln_h.data() + (static_cast<size_t>(li) * 4u + 3u) * h, L.post_ffn_ln, ln_h_bytes);
      std::memcpy(host_ln_hd.data() + (static_cast<size_t>(li) * 2u + 0u) * hd, L.q_norm, ln_hd_bytes);
      std::memcpy(host_ln_hd.data() + (static_cast<size_t>(li) * 2u + 1u) * hd, L.k_norm, ln_hd_bytes);
    }

    if (!upload(mm_x_, hidden_io, h_bytes, 0u, err) ||
        !upload(mm_pos_, pos_xy, pos_bytes, 0u, err) ||
        !upload(mm_mask_, valid_mask, mask_bytes, 0u, err) ||
        !upload(mm_ln_h_, host_ln_h.data(), host_ln_h.size() * sizeof(float), 0u, err) ||
        !upload(mm_ln_hd_, host_ln_hd.data(), host_ln_hd.size() * sizeof(float), 0u, err)) {
      return false;
    }

    auto sub_buf = [](const Buffer& base, uint64_t off, uint64_t sz) {
      Buffer b = base;
      b.offset += off;
      b.size = sz;
      return b;
    };

    auto clip_lin = [&](const Buffer& in_b, uint32_t in_d, uint32_t out_d,
                        const Buffer& w_b, const kps::keel::gemma4::mm_ops::MmVisionProjDesc& pd,
                        const Buffer& out_b) -> bool {
      const Buffer* src = &in_b;
      if (use_clipped) {
        if (!dispatch_elementwise(in_b, nullptr, mm_clamp_, n_patches * in_d,
                                  ElementwiseMode::Clamp, pd.in_min, pd.in_max, err)) return false;
        src = &mm_clamp_;
      }
      if (!dispatch_gemm(w_b, *src, nullptr, out_b, out_d, in_d, n_patches,
                         pd.is_bf16 ? GemmDtype::BF16 : GemmDtype::F32, out_d, err)) return false;
      if (use_clipped) {
        if (!dispatch_elementwise(out_b, nullptr, out_b, n_patches * out_d,
                                  ElementwiseMode::Clamp, pd.out_min, pd.out_max, err)) return false;
      }
      return true;
    };

    const uint32_t spatial_dim = hd >> 1u;
    for (uint32_t li = 0u; li < num_layers; ++li) {
      const auto& L = layers[li];
      const Buffer b_in_ln = sub_buf(mm_ln_h_, (static_cast<uint64_t>(li) * 4u + 0u) * ln_h_bytes, ln_h_bytes);
      const Buffer b_pa_ln = sub_buf(mm_ln_h_, (static_cast<uint64_t>(li) * 4u + 1u) * ln_h_bytes, ln_h_bytes);
      const Buffer b_pf_ln = sub_buf(mm_ln_h_, (static_cast<uint64_t>(li) * 4u + 2u) * ln_h_bytes, ln_h_bytes);
      const Buffer b_pff_ln = sub_buf(mm_ln_h_, (static_cast<uint64_t>(li) * 4u + 3u) * ln_h_bytes, ln_h_bytes);
      const Buffer b_qn = sub_buf(mm_ln_hd_, (static_cast<uint64_t>(li) * 2u + 0u) * ln_hd_bytes, ln_hd_bytes);
      const Buffer b_kn = sub_buf(mm_ln_hd_, (static_cast<uint64_t>(li) * 2u + 1u) * ln_hd_bytes, ln_hd_bytes);
      const size_t wb = static_cast<size_t>(li) * 7u;

      // Attention block (100% async on GPU!)
      if (!dispatch_rmsnorm(mm_x_, &b_in_ln, mm_y_, n_patches, h, RmsNormMode::ScaledF32, rms_eps, err) ||
          !clip_lin(mm_y_, h, h, *w_ptrs[wb + 0], L.q, mm_q_) ||
          !clip_lin(mm_y_, h, h, *w_ptrs[wb + 1], L.k, mm_k_) ||
          !clip_lin(mm_y_, h, h, *w_ptrs[wb + 2], L.v, mm_v_) ||
          !dispatch_rmsnorm(mm_q_, &b_qn, mm_q_, n_patches * nh, hd, RmsNormMode::ScaledF32, rms_eps, err) ||
          !dispatch_rmsnorm(mm_k_, &b_kn, mm_k_, n_patches * nh, hd, RmsNormMode::ScaledF32, rms_eps, err) ||
          !dispatch_rmsnorm(mm_v_, nullptr, mm_v_, n_patches * nh, hd, RmsNormMode::Unscaled, rms_eps, err) ||
          !dispatch_rope(mm_q_, mm_pos_, n_patches, nh, hd, spatial_dim, RopeMode::VisionAxial2D, rope_theta, err) ||
          !dispatch_rope(mm_k_, mm_pos_, n_patches, nh, hd, spatial_dim, RopeMode::VisionAxial2D, rope_theta, err) ||
          !dispatch_vision_attn(mm_q_, mm_k_, mm_v_, mm_mask_, mm_out_, n_patches, nh, hd, 1.0f, err) ||
          !clip_lin(mm_out_, h, h, *w_ptrs[wb + 3], L.o, mm_y_) ||
          !dispatch_rmsnorm(mm_y_, &b_pa_ln, mm_y_, n_patches, h, RmsNormMode::ScaledF32, rms_eps, err) ||
          !dispatch_elementwise(mm_x_, &mm_y_, mm_x_, n_patches * h, ElementwiseMode::ScaledResidualAdd, 1.0f, 0.0f, err)) {
        return false;
      }

      // MLP block (100% async on GPU!)
      if (!dispatch_rmsnorm(mm_x_, &b_pf_ln, mm_y_, n_patches, h, RmsNormMode::ScaledF32, rms_eps, err) ||
          !clip_lin(mm_y_, h, ffn, *w_ptrs[wb + 4], L.gate, mm_gate_) ||
          !clip_lin(mm_y_, h, ffn, *w_ptrs[wb + 5], L.up, mm_up_) ||
          !dispatch_elementwise(mm_gate_, &mm_up_, mm_gate_, n_patches * ffn, ElementwiseMode::GeGLU, 0.0f, 0.0f, err) ||
          !clip_lin(mm_gate_, ffn, h, *w_ptrs[wb + 6], L.down, mm_y_) ||
          !dispatch_rmsnorm(mm_y_, &b_pff_ln, mm_y_, n_patches, h, RmsNormMode::ScaledF32, rms_eps, err) ||
          !dispatch_elementwise(mm_x_, &mm_y_, mm_x_, n_patches * h, ElementwiseMode::ScaledResidualAdd, 1.0f, 0.0f, err)) {
        return false;
      }
    }

    return download(hidden_io, mm_x_, h_bytes, 0u, err);
  }

  static bool mm_vision_layers_trampoline(
      void* ctx,
      float* hidden_io,
      const int32_t* pos_xy,
      const uint32_t* valid_mask,
      uint32_t n_patches,
      uint32_t h,
      uint32_t nh,
      uint32_t hd,
      uint32_t ffn,
      float rms_eps,
      float rope_theta,
      bool use_clipped,
      const kps::keel::gemma4::mm_ops::MmVisionLayerDesc* layers,
      uint32_t num_layers) {
    return ctx ? static_cast<Gemma4CudaRuntime*>(ctx)->mm_vision_encode_layers_f32(
                     hidden_io, pos_xy, valid_mask, n_patches, h, nh, hd, ffn,
                     rms_eps, rope_theta, use_clipped, layers, num_layers)
               : false;
  }

  static bool mm_vision_attn_trampoline(void* ctx,
                                        const float* q,
                                        const float* k,
                                        const float* v,
                                        const uint32_t* valid_mask,
                                        float* out,
                                        uint32_t seq_len,
                                        uint32_t n_heads,
                                        uint32_t head_dim,
                                        float scale) {
    return ctx ? static_cast<Gemma4CudaRuntime*>(ctx)->mm_vision_attn_f32(
                     q, k, v, valid_mask, out, seq_len, n_heads, head_dim, scale)
               : false;
  }

 private:
  struct CachedMmWeight {
    Buffer buf{};
    size_t n_bytes = 0u;
    uint64_t sig = 0u;
  };

  static uint64_t weight_fingerprint(const uint8_t* p, size_t n) noexcept {
    uint64_t h = static_cast<uint64_t>(n) * 0x9e3779b97f4a7c15ull;
    if (n >= 8u) {
      uint64_t a = 0, b = 0, c = 0;
      std::memcpy(&a, p, 8u);
      std::memcpy(&b, p + (n / 2u) - 4u, 8u);
      std::memcpy(&c, p + n - 8u, 8u);
      h ^= a * 0xbf58476d1ce4e5b9ull;
      h ^= b * 0x94d049bb133111ebull;
      h ^= c;
    }
    return h;
  }

  [[nodiscard]] bool ensure_scratch(Buffer& buf, uint64_t need_bytes, std::string& err) {
    if (buf.valid() && buf.size >= need_bytes) return true;
    if (buf.valid()) free_buffer(buf);
    const uint64_t alloc_sz = std::max<uint64_t>(need_bytes, 4096u);
    return alloc_buffer(alloc_sz, false, buf, err);
  }

  using MmCacheIt = std::unordered_map<const uint8_t*, CachedMmWeight>::iterator;

  // The entry that already holds these bytes, or end().
  [[nodiscard]] MmCacheIt find_mm_weight(const uint8_t* p, size_t n_bytes) {
    auto it = mm_weight_cache_.find(p);
    if (it != mm_weight_cache_.end() && it->second.n_bytes == n_bytes &&
        it->second.sig == weight_fingerprint(p, n_bytes)) {
      return it;
    }
    return mm_weight_cache_.end();
  }

  // Empties the cache when `new_bytes` more would pass the cap. Called once per encode, before any cached pointer is
  // taken, so a weight an encode already holds is never freed under it.
  void make_mm_room(size_t new_bytes) noexcept {
    constexpr size_t kMaxMmCacheBytes = 1024ull * 1024ull * 1024ull;  // 1 GiB cap
    if (new_bytes == 0u || mm_weight_cache_bytes_ + new_bytes <= kMaxMmCacheBytes) return;
    for (auto& kv : mm_weight_cache_) free_buffer(kv.second.buf);
    mm_weight_cache_.clear();
    mm_weight_cache_bytes_ = 0u;
  }

  const Buffer* get_or_upload_mm_weight(const uint8_t* p, size_t n_bytes, std::string& err) {
    if (auto hit = find_mm_weight(p, n_bytes); hit != mm_weight_cache_.end()) return &hit->second.buf;
    if (auto stale = mm_weight_cache_.find(p); stale != mm_weight_cache_.end()) {
      mm_weight_cache_bytes_ -= std::min(mm_weight_cache_bytes_, stale->second.n_bytes);
      free_buffer(stale->second.buf);
      mm_weight_cache_.erase(stale);
    }
    CachedMmWeight entry{};
    if (!alloc_buffer(n_bytes, false, entry.buf, err)) return nullptr;
    if (!upload(entry.buf, p, n_bytes, 0u, err)) {
      free_buffer(entry.buf);
      return nullptr;
    }
    entry.n_bytes = n_bytes;
    entry.sig = weight_fingerprint(p, n_bytes);
    mm_weight_cache_bytes_ += n_bytes;
    auto [ins, _] = mm_weight_cache_.emplace(p, entry);
    return &ins->second.buf;
  }

  void release_mm_cache_locked() noexcept {
    std::lock_guard<std::mutex> lk(mm_mu_);
    for (auto& kv : mm_weight_cache_) free_buffer(kv.second.buf);
    mm_weight_cache_.clear();
    mm_weight_cache_bytes_ = 0u;
    free_buffer(mm_x_);
    free_buffer(mm_y_);
    free_buffer(mm_bias_);
    free_buffer(mm_q_);
    free_buffer(mm_k_);
    free_buffer(mm_v_);
    free_buffer(mm_mask_);
    free_buffer(mm_out_);
    free_buffer(mm_pos_);
    free_buffer(mm_gate_);
    free_buffer(mm_up_);
    free_buffer(mm_clamp_);
    free_buffer(mm_ln_h_);
    free_buffer(mm_ln_hd_);
  }

  static uint64_t dptr(const Buffer& b) noexcept {
    return static_cast<uint64_t>(reinterpret_cast<uintptr_t>(b.handle)) + b.offset;
  }
  static uint64_t dptr_opt(const Buffer* b) noexcept {
    return (b && b->valid()) ? dptr(*b) : 0ull;
  }

  kps::keel::catalyst_cuda::CudaRuntime* rt_ = nullptr;
  const kps::keel::catalyst_cuda::CudaModule* mod_ = nullptr;
  const kps::keel::catalyst_cuda::CudaKernelInfo* k_gemv_q8_ = nullptr;
  const kps::keel::catalyst_cuda::CudaKernelInfo* k_gemm_bf16_ = nullptr;
  const kps::keel::catalyst_cuda::CudaKernelInfo* k_gemv_bf16_vec_ = nullptr;
  const kps::keel::catalyst_cuda::CudaKernelInfo* k_gemm_bf16_tc_ = nullptr;
  const kps::keel::catalyst_cuda::CudaKernelInfo* k_gemm_bf16_tc_64x128_ = nullptr;
  const kps::keel::catalyst_cuda::CudaKernelInfo* k_gemm_f32_ = nullptr;
  const kps::keel::catalyst_cuda::CudaKernelInfo* k_gemm_f32_tiled_ = nullptr;
  const kps::keel::catalyst_cuda::CudaKernelInfo* k_rmsnorm_ = nullptr;
  const kps::keel::catalyst_cuda::CudaKernelInfo* k_rope_ = nullptr;
  const kps::keel::catalyst_cuda::CudaKernelInfo* k_attn_ = nullptr;
  const kps::keel::catalyst_cuda::CudaKernelInfo* k_attn_warp_ = nullptr;
  const kps::keel::catalyst_cuda::CudaKernelInfo* k_attn_tc_d256_ = nullptr;
  const kps::keel::catalyst_cuda::CudaKernelInfo* k_attn_tc_d512_ = nullptr;
  const kps::keel::catalyst_cuda::CudaKernelInfo* k_attn_rows_d256_ = nullptr;
  const kps::keel::catalyst_cuda::CudaKernelInfo* k_attn_rows_d512_ = nullptr;
  const kps::keel::catalyst_cuda::CudaKernelInfo* k_layout_ops_ = nullptr;
  const kps::keel::catalyst_cuda::CudaKernelInfo* k_engram_gate_ = nullptr;
  const kps::keel::catalyst_cuda::CudaKernelInfo* k_engram_v3_gate_ = nullptr;
  const kps::keel::catalyst_cuda::CudaKernelInfo* k_elem_ = nullptr;
  const kps::keel::catalyst_cuda::CudaKernelInfo* k_kv_write_ = nullptr;
  const kps::keel::catalyst_cuda::CudaKernelInfo* k_vision_attn_ = nullptr;
  const kps::keel::catalyst_cuda::CudaKernelInfo* k_softcap_ = nullptr;
  mutable std::mutex alloc_mu_;
  std::mutex mm_mu_;
  std::unordered_map<const uint8_t*, CachedMmWeight> mm_weight_cache_;
  size_t mm_weight_cache_bytes_ = 0u;
  Buffer mm_x_{}, mm_y_{}, mm_bias_{};
  Buffer mm_q_{}, mm_k_{}, mm_v_{}, mm_mask_{}, mm_out_{};
  Buffer mm_pos_{}, mm_gate_{}, mm_up_{}, mm_clamp_{}, mm_ln_h_{}, mm_ln_hd_{};
  DeviceInfo info_{};
  bool initialized_ = false;
  std::vector<uint8_t> batch_host_;  // host bytes of one batch_upload, gathered
};

}  // namespace kps::keel::gemma4_cuda
