// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// KPS Keel — Clean-Room Gemma-4 Inference Engine (CPU C++20 + Apple Metal MSL 3.1 + Vulkan).
//
// Supports:
//   - Profile A (BF16 text weights) & Profile B (<4.50 GB Q8_0 text linears + BF16 norms/PLE)
//   - Host-mmap'd embed_tokens & embed_tokens_per_layer (zero permanent GPU vocab residency)
//   - Tiled lm_head (8,192 rows/tile) with final_logit_softcapping + choice_lm.e_letters
//   - Dual-KV pools: 12 sliding ring layers (576 slots, <=64 subchunking, hd=256) +
//     3 global full layers (linear paged, hd=512), supporting FP16 / TQ8 / TQ4 (B=2, B=4)
//   - Shared-KV upper layers (15..34) reading explicit kv_producer_layer[i] (13/14)
//   - T=1 upper-layer latent loop_passes dial (exact identity at 1, g_res/RMS-damped at >1)
//   - Multimodal media_spans scatter + pad_token_id=0 PLE masking
//   - Seal checkpoint + SWA ring snapshot/restore on cancel/rollback

#pragma once

#include "kps/keel/e8_lattice_quant.hpp"
#include "kps/keel/gemma4_arch.hpp"
#include "kps/keel/engram_hash.hpp"
#include "kps/keel/gemma4_loader.hpp"
#include "kps/keel/gemma4_packed_pass.hpp"
#include "kps/keel/gemma4_wave2.hpp"
#include "kps/keel/ring_rows.hpp"
#include "kps/keel/turboquant_kv.hpp"

#if defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL
#include "kps/keel/catalyst_metal_runtime.hpp"
#endif

#if defined(ANNUL_HAS_GEMMA4_VULKAN) && ANNUL_HAS_GEMMA4_VULKAN
#include "kps/keel/gemma4_vulkan_runtime.hpp"
#endif
#if defined(ANNUL_HAS_CATALYST_CUDA) && ANNUL_HAS_CATALYST_CUDA
#include "kps/keel/gemma4_cuda_runtime.hpp"
#endif
#if (defined(ANNUL_HAS_GEMMA4_VULKAN) && ANNUL_HAS_GEMMA4_VULKAN) || \
    (defined(ANNUL_HAS_CATALYST_CUDA) && ANNUL_HAS_CATALYST_CUDA)
#define ANNUL_HAS_GEMMA4_GPU_RT 1
#else
#define ANNUL_HAS_GEMMA4_GPU_RT 0
#endif

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <deque>
#include <functional>
#include <limits>
#include <memory>
#include <atomic>
#include <mutex>
#include <span>
#include <string>
#include <thread>
#include <vector>

namespace kps::keel::gemma4 {

enum class Gemma4BackendKind : uint8_t {
  Cpu = 0,
  Metal = 1,
  Vulkan = 2,
  Auto = 3,
  Cuda = 4,
};

struct Gemma4EngineOptions {
  Gemma4BackendKind backend = Gemma4BackendKind::Auto;
  // Lossless Staged-Encoder BF16 (<4.50 GB peak, max|dlogit| ~ 0.0007) is the default;
  // ProfileB_HybridQ8 (~2.19 GB, tolerance-qualified) remains selectable for tight VRAM.
  Gemma4VramProfile vram_profile = Gemma4VramProfile::ProfileA_Bf16;
  bool quantize_upper_mlp_only = false;
  tq_kv::VellumKvQuantMode kv_mode = tq_kv::VellumKvQuantMode::FP16;
  int32_t max_slots = 4;
  int32_t max_full_ctx = 4096;
  bool elastic_global_kv = true;
  int32_t prefill_chunk_size = 64;   // clamped to <= 64 to keep 576-slot SWA ring collision-free
  // Most words one packed pass carries (0 = every prompt runs alone). Two-way models on a GPU.
  int32_t packed_pass_words = 0;
  int32_t lm_head_tile_rows = 8192;
  int32_t default_loop_passes = 1;
  int32_t cpu_threads = 0;           // 0 = auto
  bool run_all_upper_tokens = false; // false = T=1 slice on final subchunk; true = full seq upper
  std::string metal_shader_dir;
#if defined(ANNUL_HAS_GEMMA4_VULKAN) && ANNUL_HAS_GEMMA4_VULKAN
  kps::keel::gemma4_vulkan::Gemma4VulkanRuntime* vulkan_rt = nullptr;
#endif
#if defined(ANNUL_HAS_CATALYST_CUDA) && ANNUL_HAS_CATALYST_CUDA
  kps::keel::gemma4_cuda::Gemma4CudaRuntime* cuda_rt = nullptr;
#endif
};

struct Gemma4MediaSpan {
  size_t start_pos = 0u;
  size_t length = 0u;
  const float* embeddings = nullptr;  // [length, hidden_size] row-major F32
};

struct Gemma4TailItem {
  const uint32_t* token_ids = nullptr;
  size_t n_tokens = 0u;
  const Gemma4MediaSpan* media_spans = nullptr;
  size_t n_media_spans = 0u;
};

struct Gemma4ForwardResult {
  std::vector<float> last_hidden;      // [hidden_size] post-final_norm hidden state
  std::vector<float> l14_mean_hidden;  // [hidden_size] mean-pooled post-L(first_shared-1) hidden state (when capture_l14_mean=true)
  std::vector<float> choice_span_h_opts;  // [K * hidden_size] prompt-only mean-pooled option spans (when choice_span.v3 active)
  std::vector<float> logits;           // [vocab_size] softcapped logits (if compute_logits)
  std::array<float, kMaxChoiceOptions> choice_logits{};
  float choice_tau = 1.0f;
  int32_t argmax_token = -1;
  int32_t loop_passes_used = 1;
};

// One whole prompt for `Gemma4Engine::eval_rows`: scored, then gone. It takes no slot.
struct Gemma4RowRequest {
  const uint32_t* token_ids = nullptr;
  size_t n_tokens = 0u;
  const Gemma4MediaSpan* media_spans = nullptr;
  size_t n_media_spans = 0u;
  const Gemma4ChoiceSpan* choice_spans = nullptr;
  size_t n_choice_spans = 0u;
  bool compute_logits = false;
  bool compute_choice = true;
  bool capture_l14_mean = false;
  size_t l14_pool_start = 0u;
  size_t l14_pool_end = 0u;
  Gemma4ForwardResult* out = nullptr;
};

struct Gemma4PackedPassStats {
  uint64_t passes = 0u;
  uint64_t rows = 0u;
  uint64_t words = 0u;
  uint64_t most_rows = 0u;
};

struct Gemma4SlotCheckpoint {
  RingRows swa{};  // what the ring held when it was copied
  uint64_t generation = 0;
  int32_t slot = -1;
  int32_t seq_len = 0;
  uint64_t scope_id = 0u;
  std::vector<std::vector<uint8_t>> swa_ring_backups;
  std::vector<uint32_t> token_history;
};

// Build split-half RoPE table [max_seq, hd] packed as [cos(0..hd/2-1), sin(0..hd/2-1)].
// Pairs dimension i with i + hd/2 for i in [0, floor(partial_rotary_factor * hd / 2)),
// and leaves remaining dimensions unrotated (cos=1, sin=0).
[[nodiscard]] inline std::vector<float> build_gemma4_rope_table(
    int32_t max_seq,
    int32_t head_dim,
    double theta,
    double partial_rotary_factor) {
  const int32_t half = head_dim / 2;
  const int32_t rope_angles = std::min(
      half,
      static_cast<int32_t>(std::floor(partial_rotary_factor * static_cast<double>(head_dim) / 2.0)));
  std::vector<double> inv_freq(static_cast<size_t>(half), 0.0);
  for (int32_t j = 0; j < rope_angles; ++j) {
    const double exp_v = static_cast<double>(2 * j) / static_cast<double>(head_dim);
    inv_freq[static_cast<size_t>(j)] = 1.0 / std::pow(theta, exp_v);
  }
  std::vector<float> cs(static_cast<size_t>(max_seq) * static_cast<size_t>(head_dim), 0.0f);
  for (int32_t p = 0; p < max_seq; ++p) {
    const double pd = static_cast<double>(p);
    float* row = cs.data() + static_cast<size_t>(p) * static_cast<size_t>(head_dim);
    for (int32_t j = 0; j < half; ++j) {
      const double ang = pd * inv_freq[static_cast<size_t>(j)];
      row[j] = static_cast<float>(std::cos(ang));
      row[half + j] = static_cast<float>(std::sin(ang));
    }
  }
  return cs;
}

namespace detail {

inline float gelu_pytorch_tanh_f32(float x) noexcept {
  const float u = 0.7978845608028654f * (x + 0.044715f * x * x * x);
  const float t = (std::fabs(u) >= 15.0f) ? std::copysign(1.0f, u) : std::tanh(u);
  return 0.5f * x * (1.0f + t);
}

inline void rmsnorm_f32_host(
    const float* src,
    const uint16_t* w_bf16,
    float* dst,
    int32_t rows,
    int32_t dim,
    float eps,
    float pre_scale = 1.0f) noexcept {
  for (int32_t r = 0; r < rows; ++r) {
    const float* xr = src + static_cast<size_t>(r) * static_cast<size_t>(dim);
    float* yr = dst + static_cast<size_t>(r) * static_cast<size_t>(dim);
    double ss = 0.0;
    for (int32_t d = 0; d < dim; ++d) {
      const float v = xr[d] * pre_scale;
      ss += static_cast<double>(v) * static_cast<double>(v);
    }
    const float inv = static_cast<float>(1.0 / std::sqrt(ss / static_cast<double>(dim) + eps));
    if (w_bf16 != nullptr) {
      for (int32_t d = 0; d < dim; ++d) {
        yr[d] = (xr[d] * pre_scale) * inv * quant::bf16_to_f32(w_bf16[d]);
      }
    } else {
      for (int32_t d = 0; d < dim; ++d) {
        yr[d] = (xr[d] * pre_scale) * inv;
      }
    }
  }
}

inline void apply_rope_split_half_host(
    float* x,
    int32_t n_heads,
    int32_t hd,
    const float* cs_row) noexcept {
  const int32_t half = hd / 2;
  for (int32_t h = 0; h < n_heads; ++h) {
    float* xh = x + static_cast<size_t>(h) * static_cast<size_t>(hd);
    for (int32_t i = 0; i < half; ++i) {
      const float x0 = xh[i];
      const float x1 = xh[i + half];
      const float c = cs_row[i];
      const float s = cs_row[half + i];
      xh[i] = x0 * c - x1 * s;
      xh[i + half] = x1 * c + x0 * s;
    }
  }
}

template <class Fn>
inline void parallel_for_rows(int32_t total_rows, int32_t num_threads, Fn&& fn) {
  if (total_rows <= 0) return;
  if (num_threads <= 1 || total_rows < 64) {
    fn(0, total_rows);
    return;
  }
  const int32_t nt = std::min(num_threads, total_rows);
  std::vector<std::thread> workers;
  workers.reserve(static_cast<size_t>(nt - 1));
  const int32_t chunk = (total_rows + nt - 1) / nt;
  for (int32_t t = 1; t < nt; ++t) {
    const int32_t beg = t * chunk;
    const int32_t end = std::min(total_rows, beg + chunk);
    if (beg < end) {
      workers.emplace_back([beg, end, &fn]() { fn(beg, end); });
    }
  }
  fn(0, std::min(total_rows, chunk));
  for (auto& w : workers) w.join();
}

inline void matmul_q8_0_host(
    const float* X,
    const uint8_t* W_q8,
    float* Y,
    int32_t M,
    int32_t N,
    int32_t K,
    int32_t threads) {
  const size_t n_blk = static_cast<size_t>(K) / quant::kQ8_0BlockElems;
  const size_t row_bytes = n_blk * quant::kQ8_0BlockBytes;
  parallel_for_rows(N, threads, [&](int32_t n0, int32_t n1) {
    for (int32_t m = 0; m < M; ++m) {
      const float* xm = X + static_cast<size_t>(m) * static_cast<size_t>(K);
      float* ym = Y + static_cast<size_t>(m) * static_cast<size_t>(N);
      for (int32_t n = n0; n < n1; ++n) {
        const uint8_t* wr = W_q8 + static_cast<size_t>(n) * row_bytes;
        float acc = 0.0f;
        for (size_t b = 0; b < n_blk; ++b) {
          const uint8_t* blk = wr + b * quant::kQ8_0BlockBytes;
          const float sc = quant::f16_to_f32(quant::load_le16(blk));
          const int8_t* qs = reinterpret_cast<const int8_t*>(blk + 2);
          const float* xp = xm + b * quant::kQ8_0BlockElems;
          float bsum = 0.0f;
          for (size_t k = 0; k < quant::kQ8_0BlockElems; ++k) {
            bsum += xp[k] * static_cast<float>(qs[k]);
          }
          acc += sc * bsum;
        }
        ym[n] = acc;
      }
    }
  });
}

inline void matmul_bf16_host(
    const float* X,
    const uint16_t* W_bf16,
    float* Y,
    int32_t M,
    int32_t N,
    int32_t K,
    int32_t threads) {
  parallel_for_rows(N, threads, [&](int32_t n0, int32_t n1) {
    for (int32_t m = 0; m < M; ++m) {
      const float* xm = X + static_cast<size_t>(m) * static_cast<size_t>(K);
      float* ym = Y + static_cast<size_t>(m) * static_cast<size_t>(N);
      for (int32_t n = n0; n < n1; ++n) {
        const uint16_t* wr = W_bf16 + static_cast<size_t>(n) * static_cast<size_t>(K);
        float acc = 0.0f;
        for (int32_t k = 0; k < K; ++k) {
          acc += xm[k] * quant::bf16_to_f32(wr[k]);
        }
        ym[n] = acc;
      }
    }
  });
}

}  // namespace detail

class Gemma4Engine {
 public:
  Gemma4Engine() = default;
  ~Gemma4Engine() { shutdown(); }

  Gemma4Engine(const Gemma4Engine&) = delete;
  Gemma4Engine& operator=(const Gemma4Engine&) = delete;

  void shutdown() noexcept {
    // Dynamic full-attention buffers belong to slots, not the weight arena.
    slots_.clear();
    full_resident_ = 0;
    slide_resident_ = 0;
#if defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL
    if (metal_dev_) {
      for (auto& buf : metal_allocs_) {
        if (buf.valid()) metal_dev_->free_shared(buf);
      }
      metal_allocs_.clear();
      if (metal_mod_) metal_mod_->unload();
      metal_dev_->shutdown();
    }
    metal_mod_.reset();
    metal_dev_.reset();
#endif
#if ANNUL_HAS_GEMMA4_GPU_RT
    if (gpu_rt_) {
#if defined(ANNUL_HAS_CATALYST_CUDA) && ANNUL_HAS_CATALYST_CUDA
      free_cuda_lm_buffers_locked();
#endif
      free_vk_tail_ws_locked();
      free_pass_buffers();
      for (auto& vbuf : vk_allocs_) {
        if (vbuf.valid()) gpu_rt_.free_buffer(vbuf);
      }
    }
    vk_allocs_.clear();
#if defined(ANNUL_HAS_GEMMA4_VULKAN) && ANNUL_HAS_GEMMA4_VULKAN
    if (owned_vulkan_rt_) {
      owned_vulkan_rt_->shutdown();
      owned_vulkan_rt_.reset();
    }
#endif
    gpu_rt_.reset();
    final_norm_host_.clear();
#endif
    layers_.clear();
    initialized_ = false;
  }

  bool init(const Gemma4ModelArchive& archive, const Gemma4EngineOptions& opts, std::string& err) {
    shutdown();
    archive_ = &archive;
    arch_ = archive.arch();
    opts_ = opts;
    if (!arch_.validate(err)) return false;

    if (opts_.max_slots <= 0 || opts_.max_full_ctx <= 0) {
      err = "Gemma4Engine: max_slots and max_full_ctx must be > 0";
      return false;
    }
    if (opts_.max_full_ctx > arch_.max_position_embeddings) {
      err = "Gemma4Engine: max_full_ctx (" + std::to_string(opts_.max_full_ctx) +
            ") exceeds max_position_embeddings (" +
            std::to_string(arch_.max_position_embeddings) + ")";
      return false;
    }
    if (opts_.cpu_threads <= 0) {
      const unsigned hw = std::thread::hardware_concurrency();
      opts_.cpu_threads = static_cast<int32_t>(std::clamp<unsigned>(hw ? hw : 4u, 1u, 8u));
    }

    // Decide backend.
    active_backend_ = Gemma4BackendKind::Cpu;
#if defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL
    if (opts_.backend == Gemma4BackendKind::Metal || opts_.backend == Gemma4BackendKind::Auto) {
      auto mdev = std::make_unique<catalyst_metal::MetalDevice>();
      std::string merr;
      if (mdev->init(0, merr)) {
        auto mmod = std::make_unique<catalyst_metal::MetalModule>();
        if (mmod->load_default_directory(*mdev, merr, opts_.metal_shader_dir)) {
          if (resolve_metal_kernels(*mmod, merr)) {
            metal_dev_ = std::move(mdev);
            metal_mod_ = std::move(mmod);
            active_backend_ = Gemma4BackendKind::Metal;
          } else if (opts_.backend == Gemma4BackendKind::Metal) {
            err = merr;
            return false;
          }
        } else if (opts_.backend == Gemma4BackendKind::Metal) {
          err = merr;
          return false;
        }
      } else if (opts_.backend == Gemma4BackendKind::Metal) {
        err = merr;
        return false;
      }
    }
#else
    if (opts_.backend == Gemma4BackendKind::Metal) {
      err = "Gemma4Engine: Metal backend requested but ANNUL_HAS_CATALYST_METAL is disabled";
      return false;
    }
#endif

#if defined(ANNUL_HAS_GEMMA4_VULKAN) && ANNUL_HAS_GEMMA4_VULKAN
    if (active_backend_ == Gemma4BackendKind::Cpu &&
        (opts_.backend == Gemma4BackendKind::Vulkan || opts_.backend == Gemma4BackendKind::Auto)) {
      if (opts_.kv_mode != tq_kv::VellumKvQuantMode::FP16) {
        if (opts_.backend == Gemma4BackendKind::Vulkan) {
          err = "Gemma4Engine: Vulkan backend currently requires kv_mode = FP16";
          return false;
        }
        // Gemma4BackendKind::Auto falls back cleanly to Cpu for TQ8/TQ4 KV modes.
      } else {
        std::string verr;
        if (opts_.vulkan_rt != nullptr) {
          if (!opts_.vulkan_rt->is_initialized()) {
            if (!opts_.vulkan_rt->init(0, verr)) {
              if (opts_.backend == Gemma4BackendKind::Vulkan) {
                err = verr;
                return false;
              }
            }
          }
          if (opts_.vulkan_rt->is_initialized()) {
            gpu_rt_.set_vulkan(opts_.vulkan_rt);
            active_backend_ = Gemma4BackendKind::Vulkan;
          }
        } else {
          auto vrt = std::make_unique<kps::keel::gemma4_vulkan::Gemma4VulkanRuntime>();
          if (vrt->init(0, verr)) {
            owned_vulkan_rt_ = std::move(vrt);
            gpu_rt_.set_vulkan(owned_vulkan_rt_.get());
            active_backend_ = Gemma4BackendKind::Vulkan;
          } else if (opts_.backend == Gemma4BackendKind::Vulkan) {
            err = verr;
            return false;
          }
        }
      }
    }
#else
    if (opts_.backend == Gemma4BackendKind::Vulkan) {
      err = "Gemma4Engine: Vulkan backend requested but ANNUL_HAS_GEMMA4_VULKAN is disabled";
      return false;
    }
#endif
#if defined(ANNUL_HAS_CATALYST_CUDA) && ANNUL_HAS_CATALYST_CUDA
    if (active_backend_ == Gemma4BackendKind::Cpu &&
        (opts_.backend == Gemma4BackendKind::Cuda ||
         (opts_.backend == Gemma4BackendKind::Auto && opts_.cuda_rt != nullptr))) {
      if (opts_.kv_mode != tq_kv::VellumKvQuantMode::FP16) {
        if (opts_.backend == Gemma4BackendKind::Cuda) {
          err = "Gemma4Engine: CUDA backend currently requires kv_mode = FP16";
          return false;
        }
      } else if (opts_.cuda_rt != nullptr && opts_.cuda_rt->is_initialized()) {
        gpu_rt_.set_cuda(opts_.cuda_rt);
        active_backend_ = Gemma4BackendKind::Cuda;
      } else if (opts_.backend == Gemma4BackendKind::Cuda) {
        err = "Gemma4Engine: CUDA backend requested but opts.cuda_rt is null or uninitialized";
        return false;
      }
    }
#else
    if (opts_.backend == Gemma4BackendKind::Cuda) {
      err = "Gemma4Engine: CUDA backend requested but ANNUL_HAS_CATALYST_CUDA is disabled";
      return false;
    }
#endif

    // Check required host-mmap embeddings.
#if defined(ANNUL_HAS_GEMMA4_VULKAN) && ANNUL_HAS_GEMMA4_VULKAN
    if (active_backend_ == Gemma4BackendKind::Vulkan && gpu_rt_.is_vulkan()) {
      auto* vk_ptr = opts_.vulkan_rt ? opts_.vulkan_rt : owned_vulkan_rt_.get();
      if (vk_ptr) {
        if (arch_.hidden_size > 3072) {
          vk_ptr->set_max_vram_budget_bytes(80ULL * 1024ULL * 1024ULL * 1024ULL);
        } else if (arch_.hidden_size > 1536) {
          vk_ptr->set_max_vram_budget_bytes(16ULL * 1024ULL * 1024ULL * 1024ULL);
        } else if (opts_.max_slots > 4) {
          vk_ptr->set_max_vram_budget_bytes(32ULL * 1024ULL * 1024ULL * 1024ULL);
        }
      }
    }
#endif
    const int32_t max_chunk = is_gpu_rt() ? 4096 : 64;
    opts_.prefill_chunk_size = std::clamp(opts_.prefill_chunk_size, 1, max_chunk);
    slot_ring_tokens_ = std::max<int32_t>(
        kGemma4SlidingRingTokens,
        ((arch_.sliding_window + opts_.prefill_chunk_size + 63) / 64) * 64);
    embed_tokens_tv_ = archive.require_tensor("model.language_model.embed_tokens.weight", err);
    if (!embed_tokens_tv_) return false;
    if (arch_.ple_dim > 0) {
      embed_ple_tv_ =
          archive.require_tensor("model.language_model.embed_tokens_per_layer.weight", err);
      if (!embed_ple_tv_) return false;
    } else {
      embed_ple_tv_ = nullptr;
    }

    vram_ = Gemma4VramUsage{};
    vram_.unified_memory = (active_backend_ == Gemma4BackendKind::Metal);
#if ANNUL_HAS_GEMMA4_GPU_RT
    if (is_gpu_rt() && gpu_rt_) {
      vram_.unified_memory = !gpu_rt_->device_info().is_discrete;
    }
#endif
    vram_.host_mapped_bytes = embed_tokens_tv_->n_bytes +
                              (embed_ple_tv_ ? embed_ple_tv_->n_bytes : 0u);

    const bool use_q8 = (opts_.vram_profile == Gemma4VramProfile::ProfileB_HybridQ8);
    const int32_t first_shared = arch_.first_kv_shared_layer();

    // Load global norms & PLE projection.
    if (!load_norm_bf16("model.language_model.norm.weight", final_norm_, err)) return false;
#if ANNUL_HAS_GEMMA4_GPU_RT
    if (is_gpu_rt()) {
      const auto* fn_tv = archive.require_tensor("model.language_model.norm.weight", err);
      if (!fn_tv || !fn_tv->read_bf16(final_norm_host_, err)) return false;
    }
#endif
    if (arch_.ple_dim > 0) {
      const bool use_f16_ple =
#if ANNUL_HAS_GEMMA4_GPU_RT
          (is_gpu_rt() && gpu_rt_.supports_fp16_wmma());
#else
          false;
#endif
      const auto* proj_tv =
          archive.require_tensor("model.language_model.per_layer_model_projection.weight", err);
      if (!proj_tv) return false;
      // Upper layers read their own rows of it alone, so those rows must begin at a tile.
      ple_model_proj_is_tiled_ = use_f16_ple && proj_tv->shape.size() == 2u && arch_.ple_dim % 16 == 0 &&
                                 tiles_fit(proj_tv->shape[0], proj_tv->shape[1]);
      if (!load_weight_16bit("model.language_model.per_layer_model_projection.weight",
                             use_f16_ple, ple_model_proj_, err, ple_model_proj_is_tiled_)) {
        return false;
      }
      ple_model_proj_is_f16_ = use_f16_ple;
      if (!load_norm_bf16("model.language_model.per_layer_projection_norm.weight",
                          ple_proj_norm_, err)) {
        return false;
      }
    }

    // Load optional upper_loop.g_res.
    if (const auto* gres_tv = archive.find_tensor("upper_loop.g_res")) {
      std::vector<float> tmp;
      if (!gres_tv->read_f32(tmp, err)) return false;
      if (tmp.size() != 1u && tmp.size() != static_cast<size_t>(arch_.hidden_size)) {
        err = "Gemma4Engine: upper_loop.g_res element count must be 1 or hidden_size";
        return false;
      }
      if (!alloc_and_upload_f32(tmp, upper_loop_g_res_, err)) return false;
      upper_loop_g_res_len_ = static_cast<int32_t>(tmp.size());
      arch_.upper_loop.has_trained_g_res = true;
#if ANNUL_HAS_GEMMA4_GPU_RT
      if (is_gpu_rt()) {
        upper_loop_g_res_host_ = std::move(tmp);
      }
#endif
    }

    // Load optional choice_lm head (legacy [26, H] or extended [26..=64, H]).
    if (const auto* e_tv = archive.find_tensor("choice_lm.e_letters")) {
      if (e_tv->shape.size() != 2u || e_tv->shape[0] < kLegacyChoiceOptions ||
          e_tv->shape[0] > kMaxChoiceOptions ||
          e_tv->shape[1] != static_cast<uint64_t>(arch_.hidden_size)) {
        err = "choice_lm.e_letters shape mismatch";
        return false;
      }
      if (!e_tv->read_f32(choice_e_letters_, err)) return false;
      choice_e_letters_rows_ = static_cast<size_t>(e_tv->shape[0]);
      has_choice_lm_ = true;
      vram_.device_choice_bytes += choice_e_letters_.size() * sizeof(float);
      if (const auto* tau_tv = archive.find_tensor("choice_lm.log_tau")) {
        float lt = 0.0f;
        if (!tau_tv->read_scalar_f32(lt, err)) return false;
        choice_tau_ = std::exp(std::clamp(lt, -4.0f, 4.0f));
      }
    }

    // Load optional Wave-2 `choice_span.v1` joint span scoring head.
    choice_span_ = ChoiceSpanWeights{};
    if (const auto* cs_on = archive.find_tensor("choice_span_on")) {
      float flag = 0.0f;
      if (!cs_on->read_scalar_f32(flag, err)) return false;
      if (std::isfinite(flag) && flag >= 0.5f) {
        const auto* wu_tv = archive.find_tensor("choice_span.w_u");
        const auto* wv_tv = archive.find_tensor("choice_span.w_v");
        const auto* wun_tv = archive.find_tensor("choice_span.w_unary");
        const auto* g_tv = archive.find_tensor("choice_span.g_span");
        if (!wu_tv || !wv_tv || !wun_tv || !g_tv) {
          err = "Gemma4Engine: choice_span_on=1 requires choice_span.{w_u,w_v,w_unary,g_span}";
          return false;
        }
        const uint64_t h_u64 = static_cast<uint64_t>(arch_.hidden_size);
        if (wu_tv->shape.size() != 2u || wu_tv->shape[0] == 0u || wu_tv->shape[1] != h_u64 ||
            wv_tv->shape.size() != 2u || wv_tv->shape[0] != wu_tv->shape[0] ||
            wv_tv->shape[1] != h_u64) {
          err = "Gemma4Engine: choice_span.{w_u,w_v} shape mismatch";
          return false;
        }
        if (!wu_tv->read_f32(choice_span_.w_u, err) ||
            !wv_tv->read_f32(choice_span_.w_v, err) ||
            !wun_tv->read_f32(choice_span_.w_unary, err) ||
            !g_tv->read_scalar_f32(choice_span_.g_span, err)) {
          return false;
        }
        if (choice_span_.w_unary.size() != static_cast<size_t>(h_u64)) {
          err = "Gemma4Engine: choice_span.w_unary size != hidden_size";
          return false;
        }
        if (!std::isfinite(choice_span_.g_span)) {
          err = "Gemma4Engine: choice_span.g_span is non-finite";
          return false;
        }
        choice_span_.rank = static_cast<int32_t>(wu_tv->shape[0]);
        choice_span_.active = true;
        // Ensure sliding-window ring holds up to 2048 tail tokens for upper-layer span pooling.
        slot_ring_tokens_ = std::max<int32_t>(
            slot_ring_tokens_,
            ((arch_.sliding_window + 2048 + 63) / 64) * 64);
        vram_.device_choice_bytes +=
            (choice_span_.w_u.size() + choice_span_.w_v.size() + choice_span_.w_unary.size()) *
            sizeof(float);

        // Auto-load optional `choice_span.v2` permutation-equivariant KxK xopt block.
        const auto* xq_tv = archive.find_tensor("choice_span.xopt_wq");
        const auto* xk_tv = archive.find_tensor("choice_span.xopt_wk");
        const auto* xv_tv = archive.find_tensor("choice_span.xopt_wv");
        const auto* xo_tv = archive.find_tensor("choice_span.xopt_wo");
        const auto* xout_tv = archive.find_tensor("choice_span.xopt_out");
        const auto* gx_tv = archive.find_tensor("choice_span.g_xopt");
        const bool any_xopt = (xq_tv || xk_tv || xv_tv || xo_tv || xout_tv || gx_tv);
        if (any_xopt) {
          if (!xq_tv || !xk_tv || !xv_tv || !xo_tv || !xout_tv || !gx_tv) {
            err = "Gemma4Engine: partial choice_span.xopt tensors (expected wq,wk,wv,wo,out,g_xopt)";
            return false;
          }
          if (choice_span_.rank <= 0 || (choice_span_.rank % kChoiceSpanXoptHeads) != 0) {
            err = "Gemma4Engine: choice_span.xopt requires rank divisible by 4";
            return false;
          }
          const uint64_t r_u64 = static_cast<uint64_t>(choice_span_.rank);
          auto check_rr = [&](const auto* tv) {
            return tv->shape.size() == 2u && tv->shape[0] == r_u64 && tv->shape[1] == r_u64;
          };
          if (!check_rr(xq_tv) || !check_rr(xk_tv) || !check_rr(xv_tv) || !check_rr(xo_tv)) {
            err = "Gemma4Engine: choice_span.xopt_{wq,wk,wv,wo} shape mismatch";
            return false;
          }
          if (!xq_tv->read_f32(choice_span_.xopt_wq, err) ||
              !xk_tv->read_f32(choice_span_.xopt_wk, err) ||
              !xv_tv->read_f32(choice_span_.xopt_wv, err) ||
              !xo_tv->read_f32(choice_span_.xopt_wo, err) ||
              !xout_tv->read_f32(choice_span_.xopt_out, err) ||
              !gx_tv->read_scalar_f32(choice_span_.g_xopt, err)) {
            return false;
          }
          if (choice_span_.xopt_out.size() != static_cast<size_t>(r_u64)) {
            err = "Gemma4Engine: choice_span.xopt_out size != choice_span rank";
            return false;
          }
          if (!std::isfinite(choice_span_.g_xopt)) {
            err = "Gemma4Engine: choice_span.g_xopt is non-finite";
            return false;
          }
          auto all_finite = [](const std::vector<float>& v) {
            for (float x : v) {
              if (!std::isfinite(x)) return false;
            }
            return true;
          };
          if (!all_finite(choice_span_.xopt_wq) || !all_finite(choice_span_.xopt_wk) ||
              !all_finite(choice_span_.xopt_wv) || !all_finite(choice_span_.xopt_wo) ||
              !all_finite(choice_span_.xopt_out)) {
            err = "Gemma4Engine: choice_span.xopt weights contain non-finite values";
            return false;
          }
          choice_span_.xopt_active = true;
          vram_.device_choice_bytes +=
              (choice_span_.xopt_wq.size() + choice_span_.xopt_wk.size() +
               choice_span_.xopt_wv.size() + choice_span_.xopt_wo.size() +
               choice_span_.xopt_out.size()) *
              sizeof(float);
        }

        // Auto-load optional `choice_span.v3` joint equivariant [Options + S1.5 Thought] block.
        const auto* wvs15_tv = archive.find_tensor("choice_span.w_v_s15");
        const auto* s15qkv_tv = archive.find_tensor("choice_span.s15_qkv");
        const auto* s15out_tv = archive.find_tensor("choice_span.s15_out");
        const auto* s15sc_tv = archive.find_tensor("choice_span.s15_score");
        const auto* gs15_tv = archive.find_tensor("choice_span.g_s15_span");
        const bool any_s15 = (wvs15_tv || s15qkv_tv || s15out_tv || s15sc_tv || gs15_tv);
        if (any_s15) {
          if (!wvs15_tv || !s15qkv_tv || !s15out_tv || !s15sc_tv || !gs15_tv) {
            err = "Gemma4Engine: partial choice_span.s15 tensors (expected w_v_s15,s15_qkv,s15_out,s15_score,g_s15_span)";
            return false;
          }
          if (choice_span_.rank <= 0 || (choice_span_.rank % kChoiceSpanXoptHeads) != 0) {
            err = "Gemma4Engine: choice_span.s15 requires rank divisible by 4";
            return false;
          }
          const uint64_t r_u64 = static_cast<uint64_t>(choice_span_.rank);
          if (wvs15_tv->shape.size() != 2u || wvs15_tv->shape[0] != r_u64 ||
              wvs15_tv->shape[1] != h_u64 ||
              s15qkv_tv->shape.size() != 2u || s15qkv_tv->shape[0] != 3u * r_u64 ||
              s15qkv_tv->shape[1] != r_u64 ||
              s15out_tv->shape.size() != 2u || s15out_tv->shape[0] != r_u64 ||
              s15out_tv->shape[1] != r_u64) {
            err = "Gemma4Engine: choice_span.s15 weight shape mismatch";
            return false;
          }
          if (!wvs15_tv->read_f32(choice_span_.w_v_s15, err) ||
              !s15qkv_tv->read_f32(choice_span_.s15_qkv, err) ||
              !s15out_tv->read_f32(choice_span_.s15_out, err) ||
              !s15sc_tv->read_f32(choice_span_.s15_score, err) ||
              !gs15_tv->read_scalar_f32(choice_span_.g_s15_span, err)) {
            return false;
          }
          if (choice_span_.s15_score.size() != static_cast<size_t>(r_u64)) {
            err = "Gemma4Engine: choice_span.s15_score size != choice_span rank";
            return false;
          }
          auto all_finite_s15 = [](const std::vector<float>& v) {
            for (float x : v) {
              if (!std::isfinite(x)) return false;
            }
            return true;
          };
          if (!std::isfinite(choice_span_.g_s15_span) ||
              !all_finite_s15(choice_span_.w_v_s15) ||
              !all_finite_s15(choice_span_.s15_qkv) ||
              !all_finite_s15(choice_span_.s15_out) ||
              !all_finite_s15(choice_span_.s15_score)) {
            err = "Gemma4Engine: choice_span.s15 weights contain non-finite values";
            return false;
          }
          choice_span_.s15_active = true;
          vram_.device_choice_bytes +=
              (choice_span_.w_v_s15.size() + choice_span_.s15_qkv.size() +
               choice_span_.s15_out.size() + choice_span_.s15_score.size()) *
              sizeof(float);
        }
      }
    }

    // Load optional Wave-2 `xval_num.v1` continuous scalar numeric embedding projection.
    xval_num_ = XvalNumWeights{};
    if (const auto* xn_on = archive.find_tensor("xval_num_on")) {
      float flag = 0.0f;
      if (!xn_on->read_scalar_f32(flag, err)) return false;
      if (std::isfinite(flag) && flag >= 0.5f) {
        const auto* wp_tv = archive.find_tensor("xval_num.w_proj");
        const uint64_t h_u64 = static_cast<uint64_t>(arch_.hidden_size);
        if (!wp_tv || wp_tv->shape.size() != 2u ||
            wp_tv->shape[0] != static_cast<uint64_t>(kXvalNumFeats) ||
            wp_tv->shape[1] != h_u64) {
          err = "Gemma4Engine: xval_num_on=1 requires xval_num.w_proj [4, hidden_size]";
          return false;
        }
        if (!wp_tv->read_f32(xval_num_.w_proj, err)) return false;
        for (float v : xval_num_.w_proj) {
          if (!std::isfinite(v)) {
            err = "Gemma4Engine: xval_num.w_proj contains non-finite values";
            return false;
          }
        }
        xval_num_.active = true;
        vram_.device_choice_bytes += xval_num_.w_proj.size() * sizeof(float);
      }
    }

    // Load optional Wave-2 deterministic `[COMPARE]` numeric-comparison substrate flags.
    compare_facts_on_ = false;
    if (const auto* cf_on = archive.find_tensor("compare_facts_on")) {
      float flag = 0.0f;
      if (!cf_on->read_scalar_f32(flag, err)) return false;
      compare_facts_on_ = std::isfinite(flag) && flag >= 0.5f;
    }
    compare_facts_tail_on_ = false;
    if (const auto* cft_on = archive.find_tensor("compare_facts_tail_on")) {
      float flag = 0.0f;
      if (!cft_on->read_scalar_f32(flag, err)) return false;
      compare_facts_tail_on_ = std::isfinite(flag) && flag >= 0.5f;
    }

    // Load 35 decoder layers.
    num_engram_sites_ = 0;
    max_engram_slice_dim_ = 0u;
    layers_.resize(static_cast<size_t>(arch_.num_hidden_layers));
    for (int32_t i = 0; i < arch_.num_hidden_layers; ++i) {
      auto& lw = layers_[static_cast<size_t>(i)];
      lw.is_full = arch_.is_full_layer(i);
      lw.is_kv_shared = arch_.is_kv_shared(i);
      lw.head_dim = arch_.head_dim_for_layer(i);
      lw.producer_layer = arch_.producer_for_layer(i);
      const std::string pfx = "model.language_model.layers." + std::to_string(i) + ".";

      if (!load_norm_bf16(pfx + "input_layernorm.weight", lw.input_ln, err)) return false;
      if (!load_norm_bf16(pfx + "post_attention_layernorm.weight", lw.post_attn_ln, err)) return false;
      if (!load_norm_bf16(pfx + "pre_feedforward_layernorm.weight", lw.pre_ffn_ln, err)) return false;
      if (!load_norm_bf16(pfx + "post_feedforward_layernorm.weight", lw.post_ffn_ln, err)) return false;

      const bool q8_attn = use_q8 && !opts_.quantize_upper_mlp_only;
      const bool q8_mlp = use_q8 && (!opts_.quantize_upper_mlp_only || i >= first_shared);

      if (!load_linear(pfx + "self_attn.q_proj.weight", q8_attn, lw.q_proj, err)) return false;
      if (!load_norm_bf16(pfx + "self_attn.q_norm.weight", lw.q_norm, err)) return false;
      if (!load_linear(pfx + "self_attn.o_proj.weight", q8_attn, lw.o_proj, err)) return false;

      if (!lw.is_kv_shared) {
        if (!load_linear(pfx + "self_attn.k_proj.weight", q8_attn, lw.k_proj, err)) return false;
        if (arch_.attention_k_eq_v && lw.is_full &&
            archive.find_tensor(pfx + "self_attn.v_proj.weight") == nullptr) {
          lw.k_eq_v = true;
        } else {
          if (!load_linear(pfx + "self_attn.v_proj.weight", q8_attn, lw.v_proj, err)) return false;
        }
        if (!load_norm_bf16(pfx + "self_attn.k_norm.weight", lw.k_norm, err)) return false;
      }

      if (!load_linear(pfx + "mlp.gate_proj.weight", q8_mlp, lw.gate_proj, err)) return false;
      if (!load_linear(pfx + "mlp.up_proj.weight", q8_mlp, lw.up_proj, err)) return false;
      if (!load_linear(pfx + "mlp.down_proj.weight", q8_mlp, lw.down_proj, err)) return false;

      if (arch_.ple_dim > 0) {
        if (!load_linear(pfx + "per_layer_input_gate.weight", q8_attn, lw.ple_gate, err)) return false;
        if (!load_linear(pfx + "per_layer_projection.weight", q8_attn, lw.ple_proj, err)) return false;
        if (!load_norm_bf16(pfx + "post_per_layer_input_norm.weight", lw.post_ple_ln, err)) return false;
      }

      if (const auto* sc_tv = archive.find_tensor(pfx + "layer_scalar")) {
        if (!sc_tv->read_scalar_f32(lw.layer_scalar, err)) return false;
      } else {
        lw.layer_scalar = 1.0f;
      }
    }

    // Optional `engram.v1` / `engram.v2` / `engram.v3` conditional memory hooks (host-RAM mmap tables, 0 GPU VRAM).
    engram_canon_id_.clear();
    engram_hot_table_.clear();
    engram_piece_table_.clear();
    engram_version_ = arch_.engram_version;
    engram_slice_dim_ = arch_.engram_slice_dim;
    if (engram_version_ == 0) {
      if (const auto* ver_tv = archive.find_tensor("engram.version")) {
        std::vector<int32_t> vv;
        if (!ver_tv->read_i32(vv, err) || vv.size() != 1u || vv[0] < 1 || vv[0] > 3) {
          if (err.empty()) err = "Gemma4Engine: invalid engram.version (expected scalar 1..3)";
          return false;
        }
        engram_version_ = vv[0];
      } else if (archive.find_tensor("engram.hot_table") != nullptr) {
        engram_version_ = 3;
      } else if (archive.find_tensor("engram.canon_id") != nullptr) {
        engram_version_ = 2;
      } else {
        for (int32_t li = 0; li < arch_.num_hidden_layers; ++li) {
          if (const auto* ttv = archive.find_tensor("engram.l" + std::to_string(li) + ".table")) {
            engram_version_ =
                (ttv->shape.size() == 2u && ttv->shape[1] == static_cast<size_t>(kEngramV3FullHeadDim))
                    ? 3
                    : 1;
            break;
          }
        }
      }
    }
    if (engram_version_ < 0 || engram_version_ > 3) {
      err = "Gemma4Engine: unsupported engram_version " + std::to_string(engram_version_);
      return false;
    }

    if (engram_version_ == 3) {
      if (engram_slice_dim_ <= 0) {
        if (const auto* sd_tv = archive.find_tensor("engram.slice_dim")) {
          std::vector<int32_t> sdv;
          if (!sd_tv->read_i32(sdv, err) || sdv.size() != 1u || sdv[0] <= 0) {
            if (err.empty()) err = "Gemma4Engine: invalid engram.slice_dim";
            return false;
          }
          engram_slice_dim_ = sdv[0];
        }
      }
      if (const auto* hot_tv = archive.find_tensor("engram.hot_table")) {
        std::vector<int32_t> hot_i32;
        if (!hot_tv->read_i32(hot_i32, err) ||
            !engram_hot_table_.load_from_i32(hot_tv->shape, hot_i32, err)) {
          return false;
        }
        vram_.host_mapped_bytes += hot_tv->n_bytes;
      }
      if (!archive.has_tokenizer()) {
        err = "Gemma4Engine: engram.v3 requires loaded tokenizer.json";
        return false;
      }
      engram_piece_table_ = EngramPieceTable::from_tokenizer_table(archive.tokenizer());
    } else if (const auto* canon_tv = archive.find_tensor("engram.canon_id")) {
      if (canon_tv->shape.size() != 1u || canon_tv->shape[0] == 0u) {
        err = "Gemma4Engine: invalid engram.canon_id shape (expected 1D non-empty)";
        return false;
      }
      if (!canon_tv->read_i32(engram_canon_id_, err)) {
        return false;
      }
      for (size_t idx = 0; idx < engram_canon_id_.size(); ++idx) {
        if (engram_canon_id_[idx] < kEngramBridgeSkip) {
          err = "Gemma4Engine: invalid engram.canon_id value < -1 at index " + std::to_string(idx);
          return false;
        }
      }
      vram_.host_mapped_bytes += canon_tv->n_bytes;
    }

    auto is_allowed_engram_layer = [&](int32_t layer_i) -> bool {
      if (arch_.engram_layers.empty()) return true;
      return std::find(arch_.engram_layers.begin(), arch_.engram_layers.end(), layer_i) !=
             arch_.engram_layers.end();
    };
    for (int32_t req_l : arch_.engram_layers) {
      if (req_l < 0 || req_l >= arch_.num_hidden_layers) {
        err = "Gemma4Engine: config engram_layers entry out of range: " + std::to_string(req_l);
        return false;
      }
      if (!archive.find_tensor("engram.l" + std::to_string(req_l) + ".table")) {
        err = "Gemma4Engine: config engram_layers missing engram.l" + std::to_string(req_l) + ".table";
        return false;
      }
    }

    for (int32_t i = 0; i < arch_.num_hidden_layers; ++i) {
      auto& lw = layers_[static_cast<size_t>(i)];
      lw.engram = EngramSiteWeights{};
      if (!is_allowed_engram_layer(i)) continue;
      const std::string epfx = "engram.l" + std::to_string(i) + ".";
      const auto* tbl_tv = archive.find_tensor(epfx + "table");
      if (!tbl_tv) continue;
      const auto* wk_tv = archive.find_tensor(epfx + "w_k");
      const auto* wv_tv = archive.find_tensor(epfx + "w_v");
      const auto* qn_tv = archive.find_tensor(epfx + "q_norm");
      const auto* kn_tv = archive.find_tensor(epfx + "k_norm");
      if (!(wk_tv && wv_tv && qn_tv && kn_tv)) continue;

      const size_t h_sz = static_cast<size_t>(arch_.hidden_size);
      if (engram_version_ == 3) {
        if (tbl_tv->shape.size() != 2u || tbl_tv->shape[0] == 0u ||
            (tbl_tv->shape[0] % static_cast<size_t>(kEngramV3Heads)) != 0u ||
            tbl_tv->shape[1] == 0u) {
          err = "Gemma4Engine: invalid engram.v3 " + epfx + "table shape";
          return false;
        }
        const size_t head_cap = tbl_tv->shape[1];
        const size_t wk_sd = (wk_tv->shape.size() == 2u) ? wk_tv->shape[1] : 0u;
        const size_t sd = (engram_slice_dim_ > 0)
                              ? static_cast<size_t>(engram_slice_dim_)
                              : ((wk_sd > 0u) ? wk_sd
                                              : std::min<size_t>(kEngramV3DefaultSliceDim,
                                                                 head_cap * kEngramV3Heads));
        if (sd == 0u || (sd % static_cast<size_t>(kEngramV3Heads)) != 0u ||
            (sd / static_cast<size_t>(kEngramV3Heads)) > head_cap) {
          err = "Gemma4Engine: invalid engram.v3 slice_dim for " + epfx + "table";
          return false;
        }
        engram_slice_dim_ = static_cast<int32_t>(sd);
        const auto* sc_tv = archive.find_tensor(epfx + "sconv_dw");
        const auto* lg_tv = archive.find_tensor(epfx + "loop_gamma");
        if (!sc_tv || !lg_tv) {
          err = "Gemma4Engine: missing engram.v3 sconv_dw or loop_gamma on " + epfx;
          return false;
        }
        std::vector<float> lg_vec;
        if (!wk_tv->read_f32(lw.engram.w_k, err) ||
            !wv_tv->read_f32(lw.engram.w_v, err) ||
            !qn_tv->read_f32(lw.engram.q_norm, err) ||
            !kn_tv->read_f32(lw.engram.k_norm, err) ||
            !sc_tv->read_f32(lw.engram.sconv_dw, err) ||
            !lg_tv->read_f32(lg_vec, err)) {
          return false;
        }
        if (lw.engram.w_k.size() != h_sz * sd ||
            lw.engram.w_v.size() != h_sz * sd ||
            lw.engram.q_norm.size() != h_sz ||
            lw.engram.k_norm.size() != h_sz ||
            lw.engram.sconv_dw.size() != h_sz * static_cast<size_t>(kEngramV3SconvK) ||
            lg_vec.size() != static_cast<size_t>(kEngramV3LoopGammaLen)) {
          err = "Gemma4Engine: invalid engram.v3 parameter dimensions on " + epfx;
          return false;
        }
        for (size_t gi = 0u; gi < static_cast<size_t>(kEngramV3LoopGammaLen); ++gi) {
          lw.engram.loop_gamma[gi] = lg_vec[gi];
        }
        lw.engram.table_tv = tbl_tv;
        lw.engram.buckets = tbl_tv->shape[0] / static_cast<size_t>(kEngramV3Heads);
        if (engram_hot_table_.hot_6b.size() > lw.engram.buckets ||
            engram_hot_table_.hot_12b.size() > lw.engram.buckets) {
          err = "Gemma4Engine: engram.hot_table size exceeds table buckets on " + epfx;
          return false;
        }
        lw.engram.slice_dim = sd;
        lw.engram.version = 3;
        lw.engram.active = true;
        vram_.host_mapped_bytes += tbl_tv->n_bytes;
      } else {
        if (tbl_tv->shape.size() != 2u ||
            tbl_tv->shape[1] != static_cast<size_t>(kEngramHeadDim) ||
            tbl_tv->shape[0] == 0u ||
            (tbl_tv->shape[0] % static_cast<size_t>(kEngramHeads)) != 0u) {
          err = "Gemma4Engine: invalid " + epfx + "table shape";
          return false;
        }
        lw.engram.table_tv = tbl_tv;
        lw.engram.buckets = tbl_tv->shape[0] / static_cast<size_t>(kEngramHeads);
        if (!wk_tv->read_f32(lw.engram.w_k, err) ||
            !wv_tv->read_f32(lw.engram.w_v, err) ||
            !qn_tv->read_f32(lw.engram.q_norm, err) ||
            !kn_tv->read_f32(lw.engram.k_norm, err)) {
          return false;
        }
        if (lw.engram.w_k.size() != h_sz * static_cast<size_t>(kEngramDim) ||
            lw.engram.w_v.size() != h_sz * static_cast<size_t>(kEngramDim) ||
            lw.engram.q_norm.size() != h_sz ||
            lw.engram.k_norm.size() != h_sz) {
          err = "Gemma4Engine: invalid " + epfx + " gate weight dimensions";
          return false;
        }
        lw.engram.slice_dim = static_cast<size_t>(kEngramDim);
        lw.engram.version = (engram_version_ == 2) ? 2 : 1;
        lw.engram.active = true;
        vram_.host_mapped_bytes += tbl_tv->n_bytes;
      }
#if ANNUL_HAS_GEMMA4_GPU_RT
      if (is_gpu_rt()) {
        lw.engram.gpu_site_idx = num_engram_sites_++;
        max_engram_slice_dim_ = std::max(max_engram_slice_dim_, lw.engram.slice_dim);
        lw.engram.is_tiled = lw.engram.version != 3 && tiles_fit(arch_.hidden_size, kEngramDim);
        auto put = [&](const std::vector<float>& w, Buffer& to) {
          return lw.engram.is_tiled ? upload_f16_tiles(w, arch_.hidden_size, kEngramDim, to, err)
                                    : alloc_and_upload_f32(w, to, err);
        };
        if (!put(lw.engram.w_k, lw.engram.vk_w_k) || !put(lw.engram.w_v, lw.engram.vk_w_v) ||
            !alloc_and_upload_f32(lw.engram.q_norm, lw.engram.vk_q_norm, err) ||
            !alloc_and_upload_f32(lw.engram.k_norm, lw.engram.vk_k_norm, err)) {
          return false;
        }
        if (lw.engram.version == 3) {
          const std::vector<float> lg_upload(lw.engram.loop_gamma.begin(),
                                             lw.engram.loop_gamma.end());
          if (!alloc_and_upload_f32(lw.engram.sconv_dw, lw.engram.vk_sconv_dw, err) ||
              !alloc_and_upload_f32(lg_upload, lw.engram.vk_loop_gamma, err)) {
            return false;
          }
        }
      }
#endif
    }

    // Build & upload RoPE tables up to max_full_ctx (capped to max_position_embeddings).
    const int32_t rope_len = std::min(opts_.max_full_ctx, arch_.max_position_embeddings);
    auto slide_cs = build_gemma4_rope_table(
        rope_len, arch_.head_dim, arch_.sliding_rope.theta, arch_.sliding_rope.partial_rotary_factor);
    auto full_cs = build_gemma4_rope_table(
        rope_len, arch_.global_head_dim, arch_.full_rope.theta, arch_.full_rope.partial_rotary_factor);
    if (!alloc_and_upload_f32(slide_cs, rope_slide_buf_, err)) return false;
    if (!alloc_and_upload_f32(full_cs, rope_full_buf_, err)) return false;

    // Load optional low-rank upper-global KV-unsharing (`kv_unshare.l{l}.{k_a,k_b,v_a,v_b}`).
    kv_unshare_active_ = false;
    kv_unshare_rank_ = 0;
    last_full_src_ = arch_.last_full_producer_layer();
    kv_unshare_layers_.clear();
    {
      const auto upper_full = arch_.upper_full_layers();
      bool flag_on = false;
      if (const auto* kvu_on = archive.find_tensor("kv_unshare_upper_on")) {
        float flag = 0.0f;
        if (!kvu_on->read_scalar_f32(flag, err)) return false;
        flag_on = std::isfinite(flag) && flag >= 0.5f;
      }
      bool any_kvu = false;
      for (int32_t ul : upper_full) {
        const std::string pfx = "kv_unshare.l" + std::to_string(ul) + ".";
        if (archive.find_tensor(pfx + "k_a") || archive.find_tensor(pfx + "k_b") ||
            archive.find_tensor(pfx + "v_a") || archive.find_tensor(pfx + "v_b")) {
          any_kvu = true;
          break;
        }
      }
      if (flag_on || any_kvu) {
        if (upper_full.empty() || last_full_src_ < 0) {
          err = "Gemma4Engine: kv_unshare_upper requires >= 1 lower and >= 1 upper full_attention layer";
          return false;
        }
        const uint64_t h_u64 = static_cast<uint64_t>(arch_.hidden_size);
        const uint64_t kv_u64 =
            static_cast<uint64_t>(arch_.full_kv_heads()) * static_cast<uint64_t>(arch_.global_head_dim);
        for (int32_t ul : upper_full) {
          const std::string pfx = "kv_unshare.l" + std::to_string(ul) + ".";
          const auto* ka_tv = archive.find_tensor(pfx + "k_a");
          const auto* kb_tv = archive.find_tensor(pfx + "k_b");
          const auto* va_tv = archive.find_tensor(pfx + "v_a");
          const auto* vb_tv = archive.find_tensor(pfx + "v_b");
          if (!ka_tv || !kb_tv || !va_tv || !vb_tv) {
            err = "Gemma4Engine: missing kv_unshare tensors for layer " + std::to_string(ul);
            return false;
          }
          if (ka_tv->shape.size() != 2u || ka_tv->shape[0] == 0u || ka_tv->shape[1] != h_u64) {
            err = "Gemma4Engine: " + pfx + "k_a shape mismatch";
            return false;
          }
          const int32_t r = static_cast<int32_t>(ka_tv->shape[0]);
          if (kv_unshare_rank_ == 0) kv_unshare_rank_ = r;
          if (r != kv_unshare_rank_) {
            err = "Gemma4Engine: inconsistent kv_unshare rank across upper full layers";
            return false;
          }
          const uint64_t r_u64 = static_cast<uint64_t>(r);
          if (kb_tv->shape.size() != 2u || kb_tv->shape[0] != kv_u64 || kb_tv->shape[1] != r_u64 ||
              va_tv->shape.size() != 2u || va_tv->shape[0] != r_u64 || va_tv->shape[1] != h_u64 ||
              vb_tv->shape.size() != 2u || vb_tv->shape[0] != kv_u64 || vb_tv->shape[1] != r_u64) {
            err = "Gemma4Engine: " + pfx + "{k_b,v_a,v_b} shape mismatch";
            return false;
          }
          std::vector<float> ka_v, kb_v, va_v, vb_v;
          if (!ka_tv->read_f32(ka_v, err) || !kb_tv->read_f32(kb_v, err) ||
              !va_tv->read_f32(va_v, err) || !vb_tv->read_f32(vb_v, err)) {
            return false;
          }
          auto all_fin = [](const std::vector<float>& v) {
            for (float x : v) {
              if (!std::isfinite(x)) return false;
            }
            return true;
          };
          if (!all_fin(ka_v) || !all_fin(kb_v) || !all_fin(va_v) || !all_fin(vb_v)) {
            err = "Gemma4Engine: " + pfx + "* contains non-finite values";
            return false;
          }
          KvUnshareLayerWeights ulw{};
          ulw.layer = ul;
          if (!alloc_and_upload_f32(ka_v, ulw.k_a, err) ||
              !alloc_and_upload_f32(kb_v, ulw.k_b, err) ||
              !alloc_and_upload_f32(va_v, ulw.v_a, err) ||
              !alloc_and_upload_f32(vb_v, ulw.v_b, err)) {
            return false;
          }
          vram_.device_choice_bytes +=
              (ka_v.size() + kb_v.size() + va_v.size() + vb_v.size()) * sizeof(float);
          layers_[static_cast<size_t>(ul)].has_kv_unshare = true;
          kv_unshare_layers_.push_back(std::move(ulw));
        }
        kv_unshare_active_ = true;
      }
    }

    // Allocate KV caches & per-slot scratch for C = max_slots.
    sliding_producers_ = arch_.sliding_producer_layers();
    full_producers_ = arch_.full_producer_layers();
    if (kv_unshare_active_) {
      for (const auto& u : kv_unshare_layers_) {
        full_producers_.push_back(u.layer);
      }
    }
    layer_to_kv_idx_.assign(static_cast<size_t>(arch_.num_hidden_layers), -1);
    for (size_t k = 0; k < sliding_producers_.size(); ++k) {
      layer_to_kv_idx_[static_cast<size_t>(sliding_producers_[k])] = static_cast<int32_t>(k);
    }
    for (size_t k = 0; k < full_producers_.size(); ++k) {
      layer_to_kv_idx_[static_cast<size_t>(full_producers_[k])] = static_cast<int32_t>(k);
    }

    slide_page_layout_ = tq_kv::KvPageSoaLayout{
        opts_.kv_mode, kGemma4KvPageTokens, arch_.num_key_value_heads, arch_.head_dim};
    full_page_layout_ = tq_kv::KvPageSoaLayout{
        opts_.kv_mode, kGemma4KvPageTokens, arch_.full_kv_heads(), arch_.global_head_dim};

    const size_t n_slide_pages =
        static_cast<size_t>((slot_ring_tokens_ + kGemma4KvPageTokens - 1) / kGemma4KvPageTokens);
    const size_t n_full_pages =
        static_cast<size_t>((opts_.max_full_ctx + kGemma4KvPageTokens - 1) / kGemma4KvPageTokens);
    const size_t slide_pool_bytes = n_slide_pages * slide_page_layout_.page_bytes();
    const size_t full_pool_bytes = n_full_pages * full_page_layout_.page_bytes();

    const int32_t max_m = opts_.prefill_chunk_size;
    const int32_t h = arch_.hidden_size;
    const int32_t max_q_dim = arch_.num_attention_heads * std::max(arch_.head_dim, arch_.global_head_dim);
    const int32_t max_kv_dim = std::max(arch_.num_key_value_heads * arch_.head_dim,
                                        arch_.full_kv_heads() * arch_.global_head_dim);
    const int32_t max_ffn = arch_.use_double_wide_mlp ? (arch_.intermediate_size * 2) : arch_.intermediate_size;
    const size_t ple_padded_d =
        (arch_.ple_dim > 0) ? (((static_cast<size_t>(arch_.ple_dim) + 63u) / 64u) * 64u) : 0u;
    (void)ple_padded_d;
    const size_t ple_elems_padded =
        (arch_.ple_dim > 0)
            ? (static_cast<size_t>(arch_.num_hidden_layers) *
               (((static_cast<size_t>(max_m) * static_cast<size_t>(arch_.ple_dim) + 63u) / 64u) * 64u))
            : 0u;

    slots_.clear();
#if ANNUL_HAS_GEMMA4_GPU_RT
    const bool slide_on_demand = packable_words() > 0;
#endif
    for (int32_t s = 0; s < opts_.max_slots; ++s) {
      slots_.emplace_back();
      auto& sl = slots_.back();
      sl.seq_len = 0;
#if ANNUL_HAS_GEMMA4_GPU_RT
      if (is_gpu_rt()) {
        const size_t vk_slide_half_bytes =
            static_cast<size_t>(slot_ring_tokens_) *
            static_cast<size_t>(arch_.num_key_value_heads) *
            static_cast<size_t>(arch_.head_dim) * sizeof(uint16_t);
        const size_t vk_full_half_bytes =
            static_cast<size_t>(opts_.max_full_ctx) *
            static_cast<size_t>(arch_.full_kv_heads()) *
            static_cast<size_t>(arch_.global_head_dim) * sizeof(uint16_t);
        sl.vk_slide_k.resize(sliding_producers_.size());
        sl.vk_slide_v.resize(sliding_producers_.size());
        sl.vk_full_k.resize(full_producers_.size());
        sl.vk_full_v.resize(full_producers_.size());
        for (size_t i = 0; !slide_on_demand && i < sliding_producers_.size(); ++i) {
          if (!alloc_zero_bytes(vk_slide_half_bytes, sl.vk_slide_k[i], err) ||
              !alloc_zero_bytes(vk_slide_half_bytes, sl.vk_slide_v[i], err)) {
            return false;
          }
          vram_.device_kv_bytes += 2u * vk_slide_half_bytes;
        }
        if (!opts_.elastic_global_kv) for (size_t i = 0; i < full_producers_.size(); ++i) {
          if (!alloc_zero_bytes(vk_full_half_bytes, sl.vk_full_k[i], err) ||
              !alloc_zero_bytes(vk_full_half_bytes, sl.vk_full_v[i], err)) {
            return false;
          }
          vram_.device_kv_bytes += 2u * vk_full_half_bytes;
        }
      } else
#endif
      {
        sl.slide_pools.resize(sliding_producers_.size());
        sl.full_pools.resize(full_producers_.size());
        for (auto& buf : sl.slide_pools) {
          if (!alloc_zero_bytes(slide_pool_bytes, buf, err)) return false;
          vram_.device_kv_bytes += slide_pool_bytes;
        }
        if (!opts_.elastic_global_kv) for (auto& buf : sl.full_pools) {
          if (!alloc_zero_bytes(full_pool_bytes, buf, err)) return false;
          vram_.device_kv_bytes += full_pool_bytes;
        }
      }

#if ANNUL_HAS_GEMMA4_GPU_RT
      if (is_gpu_rt() && s > 0) {
        // GPU execution is serialized by vulkan_exec_mu_; alias device scratch buffers
        // from slot 0 while giving each slot independent host staging vectors.
        sl.sc = slots_[0].sc;
        continue;
      }
#endif

      const size_t engram_lead_pad = static_cast<size_t>(kEngramV3SconvK - 1);
      if (!alloc_scratch_f32(static_cast<size_t>(max_m) * h, sl.sc.h, err) ||
          !alloc_scratch_f32((static_cast<size_t>(max_m) + engram_lead_pad) * h, sl.sc.norm, err) ||
          !alloc_scratch_f32(static_cast<size_t>(max_m) * max_q_dim, sl.sc.q, err) ||
          !alloc_scratch_f32(static_cast<size_t>(max_m) * max_kv_dim, sl.sc.k, err) ||
          !alloc_scratch_f32(static_cast<size_t>(max_m) * max_kv_dim, sl.sc.v, err) ||
          !alloc_scratch_f32(static_cast<size_t>(max_m) * max_q_dim, sl.sc.attn, err) ||
          !alloc_scratch_f32(static_cast<size_t>(max_m) * max_ffn, sl.sc.gate, err) ||
          !alloc_scratch_f32(static_cast<size_t>(max_m) * max_ffn, sl.sc.up, err) ||
          !alloc_scratch_f32((static_cast<size_t>(max_m) + engram_lead_pad) * h, sl.sc.proj, err) ||
          !alloc_scratch_f32(static_cast<size_t>(h), sl.sc.loop_base, err) ||
          !alloc_scratch_f32(static_cast<size_t>(h), sl.sc.loop_in, err)) {
        return false;
      }
      if (kv_unshare_active_) {
        if (!alloc_scratch_f32(static_cast<size_t>(max_m) * static_cast<size_t>(kv_unshare_rank_),
                               sl.sc.kv_unshare_mid, err) ||
            !alloc_scratch_f32(2u * static_cast<size_t>(max_m) * static_cast<size_t>(max_kv_dim),
                               sl.sc.kv_unshare_tmp, err)) {
          return false;
        }
      }

      if (arch_.ple_dim > 0) {
        const size_t ple_elems =
            static_cast<size_t>(max_m) * static_cast<size_t>(arch_.num_hidden_layers) *
            static_cast<size_t>(arch_.ple_dim);
        if (!alloc_scratch_f32(ple_elems, sl.sc.ple_ctx, err) ||
            !alloc_scratch_f32(ple_elems, sl.sc.ple_tok, err) ||
            !alloc_scratch_f32(std::max(ple_elems, ple_elems_padded), sl.sc.ple_all, err) ||
            !alloc_scratch_f32(static_cast<size_t>(max_m) * arch_.ple_dim, sl.sc.ple_gate, err)) {
          return false;
        }
      }

#if ANNUL_HAS_GEMMA4_GPU_RT
      if (is_gpu_rt()) {
        const size_t ple_elems = (arch_.ple_dim > 0)
                                     ? (static_cast<size_t>(max_m) *
                                        static_cast<size_t>(arch_.num_hidden_layers) *
                                        static_cast<size_t>(arch_.ple_dim))
                                     : 0u;
        if (!alloc_scratch_f32(static_cast<size_t>(max_m) * h, sl.sc.h2, err) ||
            !alloc_scratch_f32(static_cast<size_t>(max_m) * max_q_dim, sl.sc.q_norm, err) ||
            !alloc_scratch_f32(static_cast<size_t>(max_m) * max_kv_dim, sl.sc.k_norm, err) ||
            !alloc_scratch_f32(static_cast<size_t>(max_m) * max_kv_dim, sl.sc.v_norm, err) ||
            !alloc_scratch_f32(static_cast<size_t>(max_m) * h, sl.sc.proj_norm, err) ||
            !alloc_scratch_f32(static_cast<size_t>(max_m) * max_ffn, sl.sc.gate_act, err)) {
          return false;
        }
        if (arch_.ple_dim > 0) {
          if (!alloc_scratch_f32(static_cast<size_t>(max_m) * arch_.ple_dim,
                                 sl.sc.ple_gate_act, err) ||
              !alloc_scratch_f32(ple_elems, sl.sc.ple_tmp, err) ||
              !alloc_scratch_f32(static_cast<size_t>(arch_.num_hidden_layers) * ple_padded_d,
                                 sl.sc.ple_last, err)) {
            return false;
          }
          sl.sc.vk_host_ple_tok.resize(ple_elems);
          sl.sc.vk_host_ple_tmp.resize(ple_elems);
          sl.sc.vk_host_ple_all.resize(std::max(ple_elems, ple_elems_padded));
          sl.sc.vk_host_ple_last.resize(static_cast<size_t>(arch_.num_hidden_layers) * ple_padded_d);
        }
        sl.sc.vk_host_h.resize(static_cast<size_t>(max_m) * h);
        if (num_engram_sites_ > 0) {
          const size_t engram_dim =
              std::max<size_t>(max_engram_slice_dim_, static_cast<size_t>(kEngramDim));
          const size_t engram_rows_max =
              static_cast<size_t>(max_m) + static_cast<size_t>(kEngramV3SconvK - 1);
          const size_t engram_site_stride_f32 =
              (((engram_rows_max * engram_dim) + 63u) / 64u) * 64u;
          const size_t engram_elems =
              static_cast<size_t>(num_engram_sites_) * engram_site_stride_f32;
          if (!alloc_scratch_f32(engram_elems, sl.sc.engram_e, err)) {
            return false;
          }
          sl.sc.vk_host_engram_e.resize(engram_elems);
        }
        if (!alloc_vulkan_host_visible_zero(static_cast<size_t>(max_m) * sizeof(int32_t),
                                            sl.sc.vk_pos_buf, err) ||
            !alloc_vulkan_host_visible_zero(sizeof(int32_t), sl.sc.vk_pos_up_buf, err) ||
            !alloc_vulkan_host_visible_zero(sizeof(uint32_t), sl.sc.vk_last_idx_buf, err) ||
            !alloc_vulkan_host_visible_zero(sizeof(uint32_t), sl.sc.vk_zero_idx_buf, err)) {
          return false;
        }
        vram_.device_scratch_bytes += sl.sc.vk_pos_buf.n_bytes + sl.sc.vk_pos_up_buf.n_bytes +
                                      sl.sc.vk_last_idx_buf.n_bytes +
                                      sl.sc.vk_zero_idx_buf.n_bytes;
      }
#endif
    }

#if ANNUL_HAS_GEMMA4_GPU_RT
    if (is_gpu_rt()) {
      const size_t ple_elems = (arch_.ple_dim > 0)
                                   ? (static_cast<size_t>(max_m) *
                                      static_cast<size_t>(arch_.num_hidden_layers) *
                                      static_cast<size_t>(arch_.ple_dim))
                                   : 0u;
      const size_t zero_elems = std::max(static_cast<size_t>(max_m) * h, ple_elems);
      if (!alloc_scratch_f32(zero_elems, scratch_zero_, err)) return false;
      pack_words_ = packable_words();
#if defined(ANNUL_HAS_GEMMA4_VULKAN) && ANNUL_HAS_GEMMA4_VULKAN
      if (pack_words_ > 0 && gpu_rt_.vk) {
        // The ceiling was set for one prompt at a time; a pass brings its own buffers on top.
        gpu_rt_.vk->set_max_vram_budget_bytes(gpu_rt_.vk->max_vram_budget_bytes() + pass_bytes_at_most());
      }
#endif
    }
#endif
#if defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL
    if (active_backend_ == Gemma4BackendKind::Metal) {
      if (!alloc_scratch_f32(static_cast<size_t>(h), metal_lm_hidden_, err)) return false;
    }
#endif

    // Single reusable tile buffer for lm_head (default 8192 * 1536 * 2 B = 25.17 MB).
    const size_t tile_bytes =
        static_cast<size_t>(opts_.lm_head_tile_rows) * static_cast<size_t>(h) * sizeof(uint16_t);
    if (is_gpu_rt()) {
      scratch_lm_tile_.host_vec.assign(tile_bytes, 0u);
      scratch_lm_tile_.n_bytes = tile_bytes;
      scratch_lm_logits_tile_.host_vec.assign(
          static_cast<size_t>(opts_.lm_head_tile_rows) * sizeof(float), 0u);
      scratch_lm_logits_tile_.n_bytes =
          static_cast<size_t>(opts_.lm_head_tile_rows) * sizeof(float);
      vram_.host_staging_bytes += tile_bytes + scratch_lm_logits_tile_.n_bytes;
    } else {
      if (!alloc_zero_bytes(tile_bytes, scratch_lm_tile_, err)) return false;
      if (!alloc_scratch_f32(static_cast<size_t>(opts_.lm_head_tile_rows),
                             scratch_lm_logits_tile_, err)) {
        return false;
      }
      if (active_backend_ == Gemma4BackendKind::Metal) {
        vram_.device_scratch_bytes += tile_bytes;
      } else {
        vram_.host_staging_bytes += tile_bytes;
      }
    }
    vram_.host_resident_bytes = vram_.host_staging_bytes +
                                static_cast<uint64_t>(arch_.vocab_size) * sizeof(float);

#if defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL
    if (active_backend_ == Gemma4BackendKind::Metal) {
      uint64_t total_metal = 0u;
      for (const auto& a : metal_allocs_) total_metal += a.size;
      vram_.device_alloc_bytes = total_metal;
    }
#endif
#if ANNUL_HAS_GEMMA4_GPU_RT
    if (is_gpu_rt() && gpu_rt_) {
      vram_.device_alloc_bytes = gpu_rt_->device_info().active_allocated_bytes;
    }
#endif

    initialized_ = true;
    return true;
  }

  [[nodiscard]] bool is_initialized() const noexcept { return initialized_; }
  [[nodiscard]] const Gemma4ArchConfig& arch() const noexcept { return arch_; }
  [[nodiscard]] uint64_t elastic_full_bytes() const noexcept { return full_resident_.load(); }
  [[nodiscard]] Gemma4VramUsage vram_usage() const noexcept {
    auto usage = vram_;
    const auto bytes = elastic_full_bytes() + slide_resident_.load();
    if (active_backend_ == Gemma4BackendKind::Cpu) {
      usage.host_resident_bytes += bytes;
    } else {
      usage.device_kv_bytes += bytes;
      if (usage.device_alloc_bytes) usage.device_alloc_bytes += bytes;
    }
    return usage;
  }
  [[nodiscard]] Gemma4BackendKind active_backend() const noexcept { return active_backend_; }
  [[nodiscard]] bool has_choice_lm() const noexcept { return has_choice_lm_; }
  [[nodiscard]] size_t choice_e_letters_rows() const noexcept { return choice_e_letters_rows_; }
  [[nodiscard]] const std::vector<float>& choice_e_letters() const noexcept {
    return choice_e_letters_;
  }
  [[nodiscard]] bool has_choice_span() const noexcept { return choice_span_.active; }
  [[nodiscard]] bool has_choice_span_xopt() const noexcept {
    return choice_span_.active && choice_span_.xopt_active;
  }
  [[nodiscard]] bool has_choice_span_s15() const noexcept {
    return choice_span_.active && choice_span_.s15_active;
  }
  [[nodiscard]] bool has_kv_unshare_upper() const noexcept { return kv_unshare_active_; }
  [[nodiscard]] int32_t kv_unshare_rank() const noexcept { return kv_unshare_rank_; }
  [[nodiscard]] bool has_xval_num() const noexcept { return xval_num_.active; }
  [[nodiscard]] bool has_compare_facts() const noexcept { return compare_facts_on_; }
  [[nodiscard]] bool has_compare_facts_tail() const noexcept { return compare_facts_tail_on_; }
  [[nodiscard]] const ChoiceSpanWeights& choice_span_weights() const noexcept {
    return choice_span_;
  }
  [[nodiscard]] const XvalNumWeights& xval_num_weights() const noexcept { return xval_num_; }
  [[nodiscard]] int32_t engram_version() const noexcept { return engram_version_; }
  [[nodiscard]] int32_t engram_slice_dim() const noexcept { return engram_slice_dim_; }
  [[nodiscard]] std::vector<int32_t> active_engram_layers() const {
    std::vector<int32_t> out;
    for (size_t i = 0u; i < layers_.size(); ++i) {
      if (layers_[i].engram.active) out.push_back(static_cast<int32_t>(i));
    }
    return out;
  }

  // Evaluate an active Engram hook site (`v1`, `v2`, or `v3`) directly on host hidden rows
  // `[M, hidden_size]` over token window `[pos_start .. pos_start + M)` of `token_ids[0..n_tokens)`.
  bool eval_engram_site_host(
      int32_t layer_idx,
      float* h_io,
      const uint32_t* token_ids,
      size_t n_tokens,
      int32_t pos_start,
      int32_t M,
      int32_t loop_step,
      std::string& err) const {
    if (layer_idx < 0 || static_cast<size_t>(layer_idx) >= layers_.size()) {
      err = "Gemma4Engine::eval_engram_site_host: layer_idx out of range";
      return false;
    }
    const std::vector<uint32_t> hist(token_ids, token_ids + n_tokens);
    return apply_slot_engram_host(
        h_io, hist, pos_start, M, layers_[static_cast<size_t>(layer_idx)].engram,
        arch_.hidden_size, arch_.rms_norm_eps, loop_step, err);
  }

  [[nodiscard]] int32_t slot_seq_len(int32_t slot) const noexcept {
    if (slot < 0 || static_cast<size_t>(slot) >= slots_.size()) return -1;
    const auto& sl = slots_[static_cast<size_t>(slot)];
    std::lock_guard<std::mutex> lk(sl.mu);
    return sl.seq_len;
  }

  void reset_slot(int32_t slot) {
    if (slot < 0 || static_cast<size_t>(slot) >= slots_.size()) return;
    auto& sl = slots_[static_cast<size_t>(slot)];
    std::lock_guard<std::mutex> lk(sl.mu);
    sl.seq_len = 0;
    sl.swa = {};
    sl.token_history.clear();
    if (opts_.elastic_global_kv) reset_full(sl);
  }

  // Whether a page as `cp` left it can be cut to its first `new_seq_len` tokens: only while its ring holds the whole
  // window before them. How long the page is does not say so: it may have been longer once.
  [[nodiscard]] bool can_truncate_checkpoint(const Gemma4SlotCheckpoint& cp, int32_t new_seq_len) const noexcept {
    return can_cut(cp.swa, cp.seq_len, new_seq_len);
  }

  // Whether this slot can write `more` tokens on and then be cut back to where it ends now.
  [[nodiscard]] bool can_grow_and_return(int32_t slot, int32_t more) const noexcept {
    if (slot < 0 || static_cast<size_t>(slot) >= slots_.size()) return false;
    const auto& sl = slots_[static_cast<size_t>(slot)];
    std::lock_guard<std::mutex> lk(sl.mu);
    RingRows after = sl.swa;
    after.wrote(sl.seq_len + more, slot_ring_tokens_);
    return can_cut(after, sl.seq_len + more, sl.seq_len);
  }

  [[nodiscard]] bool truncate_slot_seq_len(int32_t slot, int32_t new_seq_len) noexcept {
    if (slot < 0 || static_cast<size_t>(slot) >= slots_.size()) return false;
    auto& sl = slots_[static_cast<size_t>(slot)];
    std::lock_guard<std::mutex> lk(sl.mu);
    if (!can_cut(sl.swa, sl.seq_len, new_seq_len)) return false;
    sl.seq_len = new_seq_len;
    if (sl.token_history.size() > static_cast<size_t>(new_seq_len)) {
      sl.token_history.resize(static_cast<size_t>(new_seq_len));
    }
    return true;
  }

  [[nodiscard]] Gemma4SlotCheckpoint save_seal_checkpoint(int32_t slot, uint64_t scope_id) const {
    Gemma4SlotCheckpoint cp;
    if (slot < 0 || static_cast<size_t>(slot) >= slots_.size()) return cp;
    const auto& sl = slots_[static_cast<size_t>(slot)];
    std::lock_guard<std::mutex> lk(sl.mu);
    cp.slot = slot;
    cp.generation = sl.generation;
    cp.seq_len = sl.seq_len;
    cp.swa = sl.swa;
    cp.scope_id = scope_id;
    cp.token_history = sl.token_history;
    if (sl.seq_len > 0) {
#if ANNUL_HAS_GEMMA4_GPU_RT
      if (is_gpu_rt() && gpu_rt_) {
        DeviceTurn turn(*this);
        cp.swa_ring_backups.resize(sl.vk_slide_k.size());
        std::string derr;
        for (size_t i = 0; i < sl.vk_slide_k.size(); ++i) {
          const size_t half = sl.vk_slide_k[i].n_bytes;
          cp.swa_ring_backups[i].resize(2u * half);
          if (!gpu_rt_->download(cp.swa_ring_backups[i].data(), sl.vk_slide_k[i].vk_buf, half, 0,
                                    derr) ||
              !gpu_rt_->download(cp.swa_ring_backups[i].data() + half, sl.vk_slide_v[i].vk_buf,
                                    half, 0, derr)) {
            cp.swa_ring_backups.clear();
            return cp;
          }
        }
        return cp;
      }
#endif
      cp.swa_ring_backups.resize(sl.slide_pools.size());
      for (size_t i = 0; i < sl.slide_pools.size(); ++i) {
        const auto& pool = sl.slide_pools[i];
        cp.swa_ring_backups[i].resize(pool.n_bytes);
        std::memcpy(cp.swa_ring_backups[i].data(), pool.host_ptr(), pool.n_bytes);
      }
    }
    return cp;
  }

  bool rollback_slot(const Gemma4SlotCheckpoint& cp, std::string& err) {
    if (cp.slot < 0 || static_cast<size_t>(cp.slot) >= slots_.size()) {
      err = "Gemma4Engine::rollback_slot: invalid slot";
      return false;
    }
    auto& sl = slots_[static_cast<size_t>(cp.slot)];
    std::lock_guard<std::mutex> lk(sl.mu);
    if (opts_.elastic_global_kv && (cp.seq_len < 0 || cp.seq_len > sl.seq_len ||
                                   cp.generation != sl.generation)) {
      err = "expired global KV checkpoint";
      return false;
    }
    sl.seq_len = cp.seq_len;
    sl.swa = cp.swa;
    sl.token_history = cp.token_history;
    if (cp.seq_len > 0) {
#if ANNUL_HAS_GEMMA4_GPU_RT
      if (is_gpu_rt() && gpu_rt_) {
        if (cp.swa_ring_backups.size() != sl.vk_slide_k.size()) {
          err = "Gemma4Engine::rollback_slot: Vulkan SWA backup size mismatch";
          return false;
        }
        DeviceTurn turn(*this);
        for (size_t i = 0; i < sl.vk_slide_k.size(); ++i) {
          const size_t half = sl.vk_slide_k[i].n_bytes;
          if (cp.swa_ring_backups[i].size() != 2u * half) {
            err = "Gemma4Engine::rollback_slot: Vulkan SWA pool byte size mismatch";
            return false;
          }
          if (!gpu_rt_->upload(sl.vk_slide_k[i].vk_buf, cp.swa_ring_backups[i].data(), half, 0,
                                  err) ||
              !gpu_rt_->upload(sl.vk_slide_v[i].vk_buf, cp.swa_ring_backups[i].data() + half,
                                  half, 0, err)) {
            return false;
          }
        }
        return true;
      }
#endif
      if (cp.swa_ring_backups.size() != sl.slide_pools.size()) {
        err = "Gemma4Engine::rollback_slot: SWA backup size mismatch";
        return false;
      }
      for (size_t i = 0; i < sl.slide_pools.size(); ++i) {
        auto& pool = sl.slide_pools[i];
        if (cp.swa_ring_backups[i].size() != pool.n_bytes) {
          err = "Gemma4Engine::rollback_slot: SWA pool byte size mismatch";
          return false;
        }
        std::memcpy(pool.host_ptr(), cp.swa_ring_backups[i].data(), pool.n_bytes);
      }
    }
    return true;
  }

  bool score_choice_letters(
      const float* hidden_f32,
      std::array<float, kMaxChoiceOptions>& out_logits,
      float& out_tau,
      std::string& err,
      const float* h_tail = nullptr,
      size_t tail_k = 0u,
      const Gemma4ChoiceSpan* opt_spans = nullptr,
      size_t n_opt_spans = 0u,
      size_t options_start = 0u,
      std::vector<float>* out_h_opts = nullptr) const {
    if (!has_choice_lm_) {
      err = "Gemma4Engine::score_choice_letters: choice_lm.e_letters not present";
      return false;
    }
    const int32_t h = arch_.hidden_size;
    const float cap = arch_.final_logit_softcapping;
    out_tau = choice_tau_;
    out_logits.fill(0.0f);
    if (out_h_opts != nullptr) out_h_opts->clear();
    std::array<float, kMaxChoiceOptions> s_raw{};
    const bool use_span =
        (choice_span_.active && h_tail != nullptr && tail_k > 0u &&
         opt_spans != nullptr && n_opt_spans > 0u);
    if (use_span) {
      if (!score_choice_span_s_raw(choice_span_, h_tail, tail_k, h, opt_spans, n_opt_spans,
                                   options_start, s_raw, err,
                                   choice_span_.s15_active ? out_h_opts : nullptr)) {
        return false;
      }
      // Pure-span fallback when option count exceeds legacy [26, H] e_letters rows.
      if (n_opt_spans > choice_e_letters_rows_) {
        for (size_t c = 0u; c < n_opt_spans; ++c) {
          out_logits[c] = s_raw[c] / choice_tau_;
        }
        return true;
      }
    }
    const size_t n_lm = std::min(choice_e_letters_rows_, kMaxChoiceOptions);
    for (size_t c = 0u; c < n_lm; ++c) {
      const float* er = choice_e_letters_.data() + c * static_cast<size_t>(h);
      double acc = 0.0;
      for (int32_t d = 0; d < h; ++d) {
        acc += static_cast<double>(hidden_f32[d]) * static_cast<double>(er[d]);
      }
      float z = static_cast<float>(acc);
      if (cap > 0.0f) {
        z = cap * std::tanh(z / cap);
      }
      if (use_span && c < n_opt_spans) {
        z += choice_span_.g_span * s_raw[c];
      }
      out_logits[c] = z / choice_tau_;
    }
    return true;
  }

  // Apply `choice_span.v3` `[Options + S1.5 Thought Clauses]` cross-attention delta to
  // `io_choice_logits` (which are stored divided by `choice_tau_`, matching `score_choice_letters`).
  // Exact 0.00e+00 birth identity when `g_s15_span == 0.0f` or `n_thought == 0`.
  [[nodiscard]] bool apply_choice_span_s15(
      const std::vector<float>& h_opts,
      size_t n_opts,
      const std::vector<float>& h_thought,
      size_t n_thought,
      std::array<float, kMaxChoiceOptions>& io_choice_logits,
      std::string& err) const {
    if (!choice_span_.active || !choice_span_.s15_active || n_opts == 0u || n_thought == 0u) {
      return true;
    }
    const size_t h = static_cast<size_t>(arch_.hidden_size);
    if (h_opts.size() < n_opts * h || h_thought.size() < n_thought * h) {
      err = "Gemma4Engine::apply_choice_span_s15: h_opts/h_thought buffer too small";
      return false;
    }
    if (choice_span_.g_s15_span == 0.0f && n_opts <= choice_e_letters_rows_) {
      return true;
    }
    std::array<float, kMaxChoiceOptions> s_s15{};
    if (!score_choice_span_s15(choice_span_, h_opts.data(), n_opts, h_thought.data(),
                               n_thought, arch_.hidden_size, s_s15, err)) {
      return false;
    }
    if (n_opts > choice_e_letters_rows_) {
      for (size_t c = 0u; c < n_opts; ++c) {
        io_choice_logits[c] = s_s15[c] / choice_tau_;
      }
    } else {
      for (size_t c = 0u; c < n_opts; ++c) {
        io_choice_logits[c] += (choice_span_.g_s15_span * s_s15[c]) / choice_tau_;
      }
    }
    return true;
  }

  // True when `eval_rows` takes a prompt of this length: a two-way model, whole on the GPU.
  [[nodiscard]] bool can_pack(size_t n_tokens, int32_t loop_passes = 1) const noexcept {
#if ANNUL_HAS_GEMMA4_GPU_RT
    const int32_t passes = (loop_passes > 0) ? loop_passes : opts_.default_loop_passes;
    return pack_words_ > 0 && passes == 1 && n_tokens > 1u &&
           n_tokens <= static_cast<size_t>(pack_words_);
#else
    (void)n_tokens;
    (void)loop_passes;
    return false;
#endif
  }

  [[nodiscard]] Gemma4PackedPassStats packed_pass_stats() const noexcept {
    return {pack_passes_.load(std::memory_order_relaxed), pack_rows_.load(std::memory_order_relaxed),
            pack_words_run_.load(std::memory_order_relaxed),
            pack_most_rows_.load(std::memory_order_relaxed)};
  }

  // Score several whole prompts. They share passes with each other and with every other caller
  // that waits at the same time; none of them can read another, and none leaves KV behind.
  // Each prompt must satisfy `can_pack`.
  bool eval_rows(std::span<const Gemma4RowRequest> rows, std::string& err,
                 const bool* cancel_flag = nullptr, const std::function<bool()>& cancel_cb = {}) {
#if ANNUL_HAS_GEMMA4_GPU_RT
    if (rows.empty()) return true;
    std::deque<PackTicket> tickets;
    std::vector<PackTicket*> mine;
    for (const auto& rq : rows) {
      if (!initialized_ || rq.out == nullptr || rq.token_ids == nullptr || !can_pack(rq.n_tokens)) {
        err = "Gemma4Engine::eval_rows: a prompt that no packed pass can take";
        return false;
      }
      PromptPlan plan;
      if (!plan_prompt(0u, rq.token_ids, rq.n_tokens, rq.media_spans, rq.n_media_spans,
                       rq.compute_choice, rq.choice_spans, rq.n_choice_spans, rq.capture_l14_mean,
                       rq.l14_pool_start, rq.l14_pool_end, plan, err)) {
        return false;
      }
      mine.push_back(&tickets.emplace_back(rq, std::move(plan), nullptr, cancel_flag, &cancel_cb));
    }
    return run_tickets(mine, err);
#else
    (void)rows;
    (void)cancel_flag;
    (void)cancel_cb;
    err = "Gemma4Engine::eval_rows: no packed pass on this backend";
    return false;
#endif
  }

  // `keep_kv` = false: nothing will continue this prompt, so a packed pass leaves the slot empty.
  bool prefill_and_eval(
      int32_t slot,
      const uint32_t* token_ids,
      size_t n_tokens,
      const Gemma4MediaSpan* media_spans,
      size_t n_media_spans,
      int32_t loop_passes,
      bool compute_logits,
      bool compute_choice,
      Gemma4ForwardResult& out,
      std::string& err,
      const bool* cancel_flag = nullptr,
      const std::function<bool()>& cancel_cb = {},
      const Gemma4ChoiceSpan* choice_spans = nullptr,
      size_t n_choice_spans = 0u,
      bool capture_l14_mean = false,
      size_t l14_pool_start = 0u,
      size_t l14_pool_end = 0u,
      bool keep_kv = true) {
    out.l14_mean_hidden.clear();
    out.choice_span_h_opts.clear();
    if (!initialized_) {
      err = "Gemma4Engine: not initialized";
      return false;
    }
    if (slot < 0 || static_cast<size_t>(slot) >= slots_.size()) {
      err = "Gemma4Engine: slot index out of range";
      return false;
    }
    if (n_tokens == 0u || token_ids == nullptr) {
      err = "Gemma4Engine: empty token_ids";
      return false;
    }
    const int32_t eff_passes = (loop_passes > 0) ? loop_passes : opts_.default_loop_passes;
    if (eff_passes < 1 || eff_passes > arch_.upper_loop.max_passes) {
      err = "Gemma4Engine: loop_passes out of bounds [1, max_passes]";
      return false;
    }
    if (eff_passes > 1 && opts_.run_all_upper_tokens && n_tokens > 1u) {
      err = "Gemma4Engine: multi-pass upper_loop requires T=1 upper slice "
            "(run_all_upper_tokens=false) or n_tokens == 1";
      return false;
    }
    auto& sl = slots_[static_cast<size_t>(slot)];
    std::lock_guard<std::mutex> slot_lk(sl.mu);
    if (sl.seq_len > opts_.max_full_ctx ||
        n_tokens > static_cast<size_t>(opts_.max_full_ctx - sl.seq_len)) {
      err = "Gemma4Engine: sequence exceeds max_full_ctx";
      return false;
    }

    PromptPlan plan;
    if (!plan_prompt(static_cast<size_t>(sl.seq_len), token_ids, n_tokens, media_spans, n_media_spans,
                     compute_choice, choice_spans, n_choice_spans, capture_l14_mean, l14_pool_start,
                     l14_pool_end, plan, err)) {
      return false;
    }
    const std::vector<const float*>& mm_ptr = plan.mm_ptr;
    const bool use_span = plan.use_span;
    const size_t total_seq = static_cast<size_t>(sl.seq_len) + n_tokens;
    const size_t options_start = plan.options_start;
    const float* xval_ptr = plan.xval_ptr();
    const size_t eff_l14_start = plan.l14_start;
    const size_t eff_l14_end = plan.l14_end;

    const size_t chunk_max = static_cast<size_t>(opts_.prefill_chunk_size);
    std::vector<float> h_span_tail;
#if ANNUL_HAS_GEMMA4_GPU_RT
    if (sl.seq_len == 0 && can_pack(n_tokens, eff_passes)) {
      Gemma4RowRequest rq{token_ids,      n_tokens,       media_spans,  n_media_spans,
                          choice_spans,   n_choice_spans, compute_logits, compute_choice,
                          capture_l14_mean, l14_pool_start, l14_pool_end, &out};
      PackTicket t(rq, std::move(plan), keep_kv ? &sl : nullptr, cancel_flag, &cancel_cb);
      PackTicket* one = &t;
      if (keep_kv) sl.swa.wrote(static_cast<int32_t>(n_tokens), slot_ring_tokens_);
      if (!run_tickets(std::span<PackTicket* const>(&one, 1u), err)) return false;
      if (keep_kv) {
        sl.token_history.assign(token_ids, token_ids + n_tokens);
        sl.seq_len = static_cast<int32_t>(n_tokens);
      }
      return true;
    }
    if (!ensure_slide_pages(sl, err)) return false;
#endif
    if (arch_.bidirectional_full && sl.seq_len == 0 && n_tokens > 1u) {
      if (opts_.elastic_global_kv && !grow_full(sl, n_tokens, err)) return false;
      sl.swa.wrote(static_cast<int32_t>(n_tokens), slot_ring_tokens_);  // before: a pass that fails wrote too
      sl.token_history.assign(token_ids, token_ids + n_tokens);
      if (!prefill_and_eval_bidir_full(
              sl, token_ids, mm_ptr.data(), static_cast<int32_t>(n_tokens),
              eff_passes, out, err, cancel_flag, cancel_cb,
              xval_ptr, use_span ? static_cast<int32_t>(options_start) : -1,
              use_span ? &h_span_tail : nullptr, capture_l14_mean,
              eff_l14_start, eff_l14_end)) {
        sl.token_history.clear();
        return false;
      }
      sl.seq_len = static_cast<int32_t>(n_tokens);
      out.loop_passes_used = eff_passes;
      return score_whole_prompt(h_span_tail, n_tokens, use_span, options_start, choice_spans,
                                n_choice_spans, compute_logits, compute_choice, out, err);
    }

    // Causal path: when `use_span` is active on CPU, capture lower hidden states + PLE over
    // `[options_start .. n_tokens)` and run upper KV-shared layers once across that exact tail.
    const int32_t h_sz = arch_.hidden_size;
    const int32_t n_l = arch_.num_hidden_layers;
    const int32_t ple_d = arch_.ple_dim;
    const size_t tail_k_causal = use_span ? (total_seq - options_start) : 0u;
    std::vector<float> causal_h_mid;
    std::vector<float> causal_ple_mid;
    if (use_span && active_backend_ == Gemma4BackendKind::Cpu) {
      causal_h_mid.resize(tail_k_causal * static_cast<size_t>(h_sz));
      if (ple_d > 0) {
        causal_ple_mid.resize(tail_k_causal * static_cast<size_t>(n_l) * static_cast<size_t>(ple_d));
      }
    }
    std::vector<double> l14_sum(capture_l14_mean ? static_cast<size_t>(h_sz) : 0u, 0.0);

    size_t offset = 0u;
    while (offset < n_tokens) {
      if ((cancel_flag && *cancel_flag) || (cancel_cb && cancel_cb())) {
        err = "Gemma4Engine: cancelled before subchunk";
        return false;
      }
      const size_t cur_m = std::min(chunk_max, n_tokens - offset);
      const bool is_last_chunk = (offset + cur_m == n_tokens);
      const int32_t pos_start = sl.seq_len;
      if (opts_.elastic_global_kv && !grow_full(sl, size_t(pos_start) + cur_m, err))
        return false;
      sl.swa.wrote(pos_start + static_cast<int32_t>(cur_m), slot_ring_tokens_);  // before: a chunk that fails wrote too

      if (sl.token_history.size() != static_cast<size_t>(pos_start)) {
        sl.token_history.resize(static_cast<size_t>(pos_start), 0u);
      }
      sl.token_history.insert(sl.token_history.end(), token_ids + offset,
                              token_ids + offset + cur_m);

      const bool capture_span_cpu = use_span && active_backend_ == Gemma4BackendKind::Cpu;
      const size_t c_l14_lo = std::max(offset, eff_l14_start);
      const size_t c_l14_hi = std::min(offset + cur_m, eff_l14_end);
      const bool chunk_l14_active = capture_l14_mean && (c_l14_hi > c_l14_lo);
      const size_t chunk_l14_rel_s = chunk_l14_active ? (c_l14_lo - offset) : 0u;
      const size_t chunk_l14_rel_e = chunk_l14_active ? (c_l14_hi - offset) : 0u;
      if (!run_subchunk(
              sl,
              token_ids + offset,
              mm_ptr.data() + offset,
              static_cast<int32_t>(cur_m),
              pos_start,
              is_last_chunk,
              eff_passes,
              out,
              err,
              xval_ptr,
              offset,
              capture_span_cpu ? static_cast<int32_t>(options_start) : -1,
              capture_span_cpu ? causal_h_mid.data() : nullptr,
              capture_span_cpu && ple_d > 0 ? causal_ple_mid.data() : nullptr,
              chunk_l14_active ? l14_sum.data() : nullptr,
              chunk_l14_rel_s,
              chunk_l14_rel_e)) {
        sl.token_history.resize(static_cast<size_t>(pos_start));
        return false;
      }
      sl.seq_len += static_cast<int32_t>(cur_m);
      offset += cur_m;
    }
    if (capture_l14_mean) {
      finalize_l14_mean(l14_sum.data(), eff_l14_end - eff_l14_start, h_sz, out.l14_mean_hidden);
    }

    if (use_span && active_backend_ == Gemma4BackendKind::Cpu) {
      const int32_t tk_i = static_cast<int32_t>(tail_k_causal);
      const int32_t first_shared = arch_.first_kv_shared_layer();
      auto run_upper_span_cpu = [&](int32_t ls, int32_t le, int32_t loop_step) {
        for (int32_t i = ls; i < le; ++i) {
          for (int32_t c = 0; c < tk_i; c += static_cast<int32_t>(chunk_max)) {
            const int32_t cm = std::min(static_cast<int32_t>(chunk_max), tk_i - c);
            std::memcpy(sl.sc.h.f32_mut(),
                        causal_h_mid.data() + static_cast<size_t>(c) * h_sz,
                        static_cast<size_t>(cm * h_sz) * sizeof(float));
            if (ple_d > 0) {
              std::memcpy(sl.sc.ple_all.f32_mut(),
                          causal_ple_mid.data() + static_cast<size_t>(c) * n_l * ple_d,
                          static_cast<size_t>(cm) * n_l * ple_d * sizeof(float));
            }
            cpu_run_layer(sl, i, cm, static_cast<int32_t>(options_start) + c, 0,
                          /*skip_kv_write=*/false, /*bidir_kv_len=*/0, /*skip_engram=*/false,
                          loop_step);
            std::memcpy(causal_h_mid.data() + static_cast<size_t>(c) * h_sz,
                        sl.sc.h.f32(),
                        static_cast<size_t>(cm * h_sz) * sizeof(float));
          }
        }
      };
      if (eff_passes <= 1) {
        run_upper_span_cpu(first_shared, n_l, 0);
      } else {
        const int32_t loop_s = arch_.upper_loop.start_layer;
        const int32_t loop_e = arch_.upper_loop.end_layer;
        run_upper_span_cpu(first_shared, loop_s, 0);
        std::vector<float> h_base = causal_h_mid;
        for (int32_t pass = 0; pass < eff_passes; ++pass) {
          if (pass > 0) {
            apply_upper_loop_feedback_host(h_base.data(), causal_h_mid.data(),
                                           causal_h_mid.data(), tk_i);
          }
          run_upper_span_cpu(loop_s, loop_e, pass);
        }
        run_upper_span_cpu(loop_e, n_l, 0);
      }
      h_span_tail.resize(tail_k_causal * static_cast<size_t>(h_sz));
      detail::rmsnorm_f32_host(causal_h_mid.data(), final_norm_.bf16(), h_span_tail.data(),
                               tk_i, h_sz, arch_.rms_norm_eps);
      out.last_hidden.assign(
          h_span_tail.data() + (tail_k_causal - 1u) * static_cast<size_t>(h_sz),
          h_span_tail.data() + tail_k_causal * static_cast<size_t>(h_sz));
    }

    out.loop_passes_used = eff_passes;
    if (compute_choice) {
      const bool have_span_tail = use_span && !h_span_tail.empty();
      if (!score_choice_letters(out.last_hidden.data(), out.choice_logits, out.choice_tau, err,
                                have_span_tail ? h_span_tail.data() : nullptr,
                                have_span_tail ? tail_k_causal : 0u,
                                have_span_tail ? choice_spans : nullptr,
                                have_span_tail ? n_choice_spans : 0u,
                                have_span_tail ? options_start : 0u,
                                have_span_tail ? &out.choice_span_h_opts : nullptr)) {
        return false;
      }
    }
    if (compute_logits) {
      if (!compute_tiled_lm_head(out.last_hidden.data(), out.logits, out.argmax_token, err)) {
        return false;
      }
    }
    return true;
  }

  // Evaluate N independent tails sharing the read-only prefix KV already resident in `slot`.
  // Does NOT mutate `slot`'s seq_len or prefix KV buffers.
  bool eval_shared_prefix_tails_batch(
      int32_t slot,
      const Gemma4TailItem* tails,
      size_t n_tails,
      int32_t loop_passes,
      bool compute_logits,
      bool compute_choice,
      std::vector<Gemma4ForwardResult>& out_results,
      std::string& err,
      const bool* cancel_flag = nullptr,
      const std::function<bool()>& cancel_cb = {}) {
    out_results.clear();
    if (!initialized_) {
      err = "Gemma4Engine: not initialized";
      return false;
    }
    if (slot < 0 || static_cast<size_t>(slot) >= slots_.size()) {
      err = "Gemma4Engine: slot index out of range";
      return false;
    }
    if (n_tails == 0u || tails == nullptr) {
      err = "Gemma4Engine: empty tails batch";
      return false;
    }
    const int32_t eff_passes = (loop_passes > 0) ? loop_passes : opts_.default_loop_passes;
    if (eff_passes < 1 || eff_passes > arch_.upper_loop.max_passes) {
      err = "Gemma4Engine: loop_passes out of bounds [1, max_passes]";
      return false;
    }

    auto& sl = slots_[static_cast<size_t>(slot)];
    {
      std::lock_guard<std::mutex> slot_lk(sl.mu);
#if ANNUL_HAS_GEMMA4_GPU_RT
      if (!ensure_slide_pages(sl, err)) return false;
#endif
      for (size_t q = 0; q < n_tails; ++q) {
        if (tails[q].n_tokens == 0u || tails[q].token_ids == nullptr) {
          err = "Gemma4Engine: tail item has empty token_ids";
          return false;
        }
        if (sl.seq_len > opts_.max_full_ctx ||
            tails[q].n_tokens > static_cast<size_t>(opts_.max_full_ctx - sl.seq_len)) {
          err = "Gemma4Engine: tail exceeds max_full_ctx";
          return false;
        }
        for (size_t s = 0; s < tails[q].n_media_spans; ++s) {
          const auto& sp = tails[q].media_spans[s];
          if (sp.length > tails[q].n_tokens || sp.start_pos > tails[q].n_tokens - sp.length ||
              (sp.length > 0u && sp.embeddings == nullptr)) {
            err = "Gemma4Engine: invalid tail media span bounds";
            return false;
          }
        }
      }
    }

    out_results.resize(n_tails);

#if defined(ANNUL_HAS_GEMMA4_VULKAN) && ANNUL_HAS_GEMMA4_VULKAN
    if (active_backend_ == Gemma4BackendKind::Vulkan && gpu_rt_.is_vulkan()) {
      return eval_shared_prefix_tails_batch_vulkan(
          slot, tails, n_tails, eff_passes, compute_logits, compute_choice,
          out_results, err, cancel_flag, cancel_cb);
    }
#endif

    if (active_backend_ == Gemma4BackendKind::Cpu) {
      return eval_shared_prefix_tails_batch_cpu(
          slot, tails, n_tails, eff_passes, compute_logits, compute_choice,
          out_results, err, cancel_flag, cancel_cb);
    }

    // Fallback for Metal / CUDA backends: exact checkpoint + sequential eval + restore.
    const auto cp = save_seal_checkpoint(slot, 0u);
    if (cp.seq_len > 0 && cp.swa_ring_backups.empty()) {
      err = "Gemma4Engine: failed to snapshot SWA ring checkpoint for shared-prefix tail batch";
      return false;
    }
    for (size_t q = 0; q < n_tails; ++q) {
      if ((cancel_flag && *cancel_flag) || (cancel_cb && cancel_cb())) {
        std::string rerr;
        (void)rollback_slot(cp, rerr);
        err = "Gemma4Engine: cancelled during tail batch";
        return false;
      }
      if (q > 0u) {
        std::string rerr;
        if (!rollback_slot(cp, rerr)) {
          err = "Gemma4Engine: rollback failed in tail batch fallback: " + rerr;
          return false;
        }
      }
      if (!prefill_and_eval(slot, tails[q].token_ids, tails[q].n_tokens,
                            tails[q].media_spans, tails[q].n_media_spans,
                            eff_passes, compute_logits, compute_choice,
                            out_results[q], err, cancel_flag, cancel_cb)) {
        std::string rerr;
        (void)rollback_slot(cp, rerr);
        return false;
      }
    }
    std::string rerr;
    if (!rollback_slot(cp, rerr)) {
      err = "Gemma4Engine: final rollback failed in tail batch fallback: " + rerr;
      return false;
    }
    return true;
  }

  bool decode_step(
      int32_t slot,
      uint32_t token_id,
      int32_t loop_passes,
      bool compute_logits,
      bool compute_choice,
      Gemma4ForwardResult& out,
      std::string& err) {
    return prefill_and_eval(
        slot, &token_id, 1u, nullptr, 0u, loop_passes, compute_logits, compute_choice, out, err);
  }

  bool forward_tokens(
      const std::vector<uint32_t>& token_ids,
      int32_t loop_passes,
      bool compute_logits,
      Gemma4ForwardResult& out,
      std::string& err) {
    reset_slot(0);
    return prefill_and_eval(
        0, token_ids.data(), token_ids.size(), nullptr, 0u, loop_passes, compute_logits, false, out, err);
  }

 private:
  struct Buffer {
    std::shared_ptr<void> local_owner;
    std::vector<uint8_t> host_vec;
#if defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL
    void* metal_dev_ptr = nullptr;
    void* metal_host_ptr = nullptr;
#endif
#if ANNUL_HAS_GEMMA4_GPU_RT
    kps::keel::gemma4_vulkan::VulkanBuffer vk_buf;
#endif
    size_t n_bytes = 0u;
    bool on_metal = false;
    bool on_vulkan = false;

    [[nodiscard]] void* host_ptr() noexcept {
#if defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL
      if (on_metal) return metal_host_ptr;
#endif
      return host_vec.data();
    }
    [[nodiscard]] const void* host_ptr() const noexcept {
#if defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL
      if (on_metal) return metal_host_ptr;
#endif
      return host_vec.data();
    }
    [[nodiscard]] const float* f32() const noexcept {
      return static_cast<const float*>(host_ptr());
    }
    [[nodiscard]] float* f32_mut() noexcept {
      return static_cast<float*>(host_ptr());
    }
    [[nodiscard]] const uint16_t* bf16() const noexcept {
      return static_cast<const uint16_t*>(host_ptr());
    }
    [[nodiscard]] const uint8_t* u8() const noexcept {
      return static_cast<const uint8_t*>(host_ptr());
    }
    [[nodiscard]] uint8_t* u8_mut() noexcept {
      return static_cast<uint8_t*>(host_ptr());
    }
#if defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL
    [[nodiscard]] void* dev_ptr() const noexcept { return metal_dev_ptr; }
#endif
  };

  struct WeightMat {
    Buffer buf;
    int32_t out_dim = 0;
    int32_t in_dim = 0;
    bool is_q8 = false;
    bool is_f16 = false;
    bool is_tiled = false;  // FP16 in 16x16 tiles
  };

  struct EngramSiteWeights {
    bool active = false;
    int32_t version = 0;
    size_t buckets = 0u;
    size_t slice_dim = 256u;
    const Gemma4TensorView* table_tv = nullptr;
    std::vector<float> w_k;
    std::vector<float> w_v;
    std::vector<float> q_norm;
    std::vector<float> k_norm;
    std::vector<float> sconv_dw;
    std::array<float, kEngramV3LoopGammaLen> loop_gamma{};
#if ANNUL_HAS_GEMMA4_GPU_RT
    int32_t gpu_site_idx = -1;
    bool is_tiled = false;  // vk_w_k and vk_w_v are FP16 tiles
    Buffer vk_w_k;
    Buffer vk_w_v;
    Buffer vk_q_norm;
    Buffer vk_k_norm;
    Buffer vk_sconv_dw;
    Buffer vk_loop_gamma;
#endif
  };

  struct KvUnshareLayerWeights {
    int32_t layer = -1;
    Buffer k_a;  // [r, hidden_size] f32
    Buffer k_b;  // [kv_dim, r] f32
    Buffer v_a;  // [r, hidden_size] f32
    Buffer v_b;  // [kv_dim, r] f32
  };

  struct LayerWeights {
    bool is_full = false;
    bool is_kv_shared = false;
    bool has_kv_unshare = false;
    bool k_eq_v = false;
    int32_t head_dim = 256;
    int32_t producer_layer = -1;
    Buffer input_ln;
    Buffer post_attn_ln;
    Buffer pre_ffn_ln;
    Buffer post_ffn_ln;
    WeightMat q_proj;
    Buffer q_norm;
    WeightMat k_proj;
    WeightMat v_proj;
    Buffer k_norm;
    WeightMat o_proj;
    WeightMat gate_proj;
    WeightMat up_proj;
    WeightMat down_proj;
    WeightMat ple_gate;
    WeightMat ple_proj;
    Buffer post_ple_ln;
    float layer_scalar = 1.0f;
    EngramSiteWeights engram;
  };

  struct SlotScratch {
    Buffer h;
    Buffer norm;
    Buffer q;
    Buffer k;
    Buffer v;
    Buffer attn;
    Buffer gate;
    Buffer up;
    Buffer proj;
    Buffer ple_ctx;
    Buffer ple_tok;
    Buffer ple_all;
    Buffer ple_gate;
    Buffer loop_base;
    Buffer loop_in;
    Buffer kv_unshare_mid;
    Buffer kv_unshare_tmp;
#if ANNUL_HAS_GEMMA4_GPU_RT
    Buffer h2;
    Buffer q_norm;
    Buffer k_norm;
    Buffer v_norm;
    Buffer proj_norm;
    Buffer gate_act;
    Buffer ple_gate_act;
    Buffer ple_tmp;
    Buffer ple_last;
    Buffer vk_pos_buf;
    Buffer vk_pos_up_buf;
    Buffer vk_last_idx_buf;
    Buffer vk_zero_idx_buf;
    Buffer engram_e;
    std::vector<float> vk_host_h;
    std::vector<float> vk_host_engram_e;
    std::vector<float> vk_host_engram_k;
    std::vector<float> vk_host_engram_u;
    std::vector<float> vk_host_ple_tok;
    std::vector<float> vk_host_ple_tmp;
    std::vector<float> vk_host_ple_all;
    std::vector<float> vk_host_ple_last;
#endif
  };

  struct SlotState {
    mutable std::mutex mu;
    uint64_t generation = 0;
    size_t full_capacity = 0;
    size_t full_bytes = 0;
    int32_t seq_len = 0;
    RingRows swa{};
    std::vector<uint32_t> token_history;
    std::vector<Buffer> slide_pools;
    std::vector<Buffer> full_pools;
#if ANNUL_HAS_GEMMA4_GPU_RT
    std::vector<Buffer> vk_slide_k;
    std::vector<Buffer> vk_slide_v;
    std::vector<Buffer> vk_full_k;
    std::vector<Buffer> vk_full_v;
#endif
    SlotScratch sc;
  };

  [[nodiscard]] bool can_cut(const RingRows& swa, int32_t seq_len, int32_t keep) const noexcept {
    return keep >= 0 && keep <= seq_len && (keep == seq_len || swa.whole_at(keep, arch_.sliding_window));
  }

  void reset_full(SlotState& sl) {
    // An empty slot is reset without the device: a caller must not wait out a pass for it.
    if (sl.full_bytes == 0u) {
      ++sl.generation;
      return;
    }
#if ANNUL_HAS_GEMMA4_GPU_RT
    DeviceTurn turn(*this);
    sl.vk_full_k.clear();
    sl.vk_full_v.clear();
#endif
    sl.full_pools.clear();
    full_resident_ -= sl.full_bytes;
    sl.full_bytes = sl.full_capacity = 0;
    ++sl.generation;
  }

#if ANNUL_HAS_GEMMA4_GPU_RT
  // Where prompts ride in packed passes most of them never touch a slot, so a slot's sliding pages
  // come with the first prompt that leaves something in it, and stay.
  bool ensure_slide_pages(SlotState& sl, std::string& err, bool device_held = false) {
    if (!is_gpu_rt() || sl.vk_slide_k.empty() || sl.vk_slide_k[0].vk_buf.valid()) return true;
    std::unique_lock<std::mutex> vk_lk(vulkan_exec_mu_, std::defer_lock);
    if (!device_held) vk_lk.lock();
    const size_t half = static_cast<size_t>(slot_ring_tokens_) *
                        static_cast<size_t>(arch_.num_key_value_heads) *
                        static_cast<size_t>(arch_.head_dim) * sizeof(uint16_t);
    const std::vector<uint8_t> zeros(half, 0u);
    std::vector<Buffer> k(sl.vk_slide_k.size()), v(sl.vk_slide_v.size());
    for (auto* planes : {&k, &v}) {
      for (Buffer& b : *planes) {
        if (!alloc_own_buffer(half, b, err) || !gpu_rt_->upload(b.vk_buf, zeros.data(), half, 0u, err)) {
          return false;
        }
      }
    }
    sl.vk_slide_k.swap(k);
    sl.vk_slide_v.swap(v);
    slide_resident_ += 2u * half * sl.vk_slide_k.size();
    return true;
  }

  // Device memory that lives as long as `out` and its copies, not as long as the engine.
  bool alloc_own_buffer(size_t bytes, Buffer& out, std::string& err) {
    auto buf = std::shared_ptr<gemma4_vulkan::VulkanBuffer>(new gemma4_vulkan::VulkanBuffer{},
        [rt = gpu_rt_](auto* b) { if (b->valid()) rt.free_buffer(*b); delete b; });
    if (!gpu_rt_->alloc_buffer(bytes, false, *buf, err)) return false;
    out.local_owner = buf;
    out.vk_buf = *buf;
    out.on_vulkan = true;
    out.n_bytes = bytes;
    return true;
  }
#endif

  // Grow the three physical producers only. All upper readers share their
  // producers, and the independent SWA ring remains intact across growth.
  bool grow_full(SlotState& sl, size_t need, std::string& err, bool device_held = false) {
    if (need <= sl.full_capacity) return true;
    const size_t rows = std::min<size_t>(opts_.max_full_ctx,
        std::max<size_t>({kGemma4KvPageTokens, need, sl.full_capacity * 2}));
    const size_t producers = full_producers_.size();
    size_t bytes = 0;
    try {
#if ANNUL_HAS_GEMMA4_GPU_RT
      if (is_gpu_rt()) {
        std::unique_lock<std::mutex> vk_lk(vulkan_exec_mu_, std::defer_lock);
        if (!device_held) vk_lk.lock();
        const size_t plane = rows * arch_.full_kv_heads() * arch_.global_head_dim * sizeof(uint16_t);
        std::vector<Buffer> k(producers), v(producers);
        auto make = [&](Buffer& dst, const std::vector<Buffer>& old, size_t i) {
          if (!alloc_own_buffer(plane, dst, err)) return false;
          if (!sl.full_capacity) return true;
          std::vector<uint8_t> tmp(old[i].n_bytes);
          return gpu_rt_->download(tmp.data(), old[i].vk_buf, tmp.size(), 0, err) &&
                 gpu_rt_->upload(dst.vk_buf, tmp.data(), tmp.size(), 0, err);
        };
        for (size_t i = 0; i < producers; ++i)
          if (!make(k[i], sl.vk_full_k, i) || !make(v[i], sl.vk_full_v, i)) return false;
        sl.vk_full_k.swap(k);
        sl.vk_full_v.swap(v);
        bytes = 2 * producers * plane;
      } else
#endif
      {
        const size_t plane = ((rows + kGemma4KvPageTokens - 1) / kGemma4KvPageTokens) *
                             full_page_layout_.page_bytes();
        std::vector<Buffer> fresh(producers);
        for (size_t i = 0; i < producers; ++i) {
          auto& dst = fresh[i];
          dst.n_bytes = plane;
#if defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL
          if (active_backend_ == Gemma4BackendKind::Metal) {
            auto buf = std::shared_ptr<catalyst_metal::MetalUmaAlloc>(new catalyst_metal::MetalUmaAlloc{},
                [dev = metal_dev_.get()](auto* b) { if (b->valid()) dev->free_shared(*b); delete b; });
            if (!metal_dev_->alloc_shared(plane, *buf, err)) return false;
            dst.local_owner = buf;
            dst.on_metal = true;
            dst.metal_dev_ptr = buf->dev_ptr;
            dst.metal_host_ptr = buf->host_ptr;
          } else
#endif
          dst.host_vec.resize(plane);
          if (sl.full_capacity)
            std::memcpy(dst.host_ptr(), sl.full_pools[i].host_ptr(), sl.full_pools[i].n_bytes);
        }
        sl.full_pools.swap(fresh);
        bytes = producers * plane;
      }
    } catch (const std::bad_alloc&) {
      err = "global KV growth allocation failed";
      return false;
    }
    full_resident_ += bytes - sl.full_bytes;
    sl.full_bytes = bytes;
    sl.full_capacity = rows;
    return true;
  }

  bool alloc_raw_buffer(size_t bytes, Buffer& out, std::string& err) {
    (void)err;
    out = Buffer{};
    out.n_bytes = bytes;
#if defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL
    if (active_backend_ == Gemma4BackendKind::Metal && metal_dev_) {
      catalyst_metal::MetalUmaAlloc alloc;
      if (!metal_dev_->alloc_shared(std::max<size_t>(bytes, 256u), alloc, err)) return false;
      out.metal_dev_ptr = alloc.dev_ptr;
      out.metal_host_ptr = alloc.host_ptr;
      out.on_metal = true;
      metal_allocs_.push_back(alloc);
      return true;
    }
#endif
#if ANNUL_HAS_GEMMA4_GPU_RT
    if (is_gpu_rt() && gpu_rt_) {
      if (!gpu_rt_->alloc_buffer(std::max<size_t>(bytes, 256u), false, out.vk_buf, err)) {
        return false;
      }
      out.on_vulkan = true;
      vk_allocs_.push_back(out.vk_buf);
      return true;
    }
#endif
    out.host_vec.resize(bytes);
    return true;
  }

#if ANNUL_HAS_GEMMA4_GPU_RT
  bool alloc_vulkan_host_visible_zero(size_t bytes, Buffer& out, std::string& err) {
    out = Buffer{};
    out.n_bytes = bytes;
    const size_t alloc_sz = std::max<size_t>(bytes, 256u);
    if (!gpu_rt_->alloc_buffer(alloc_sz, true, out.vk_buf, err)) return false;
    out.on_vulkan = true;
    vk_allocs_.push_back(out.vk_buf);
    if (out.vk_buf.mapped) std::memset(out.vk_buf.mapped, 0, alloc_sz);
    return true;
  }
#endif

  bool alloc_zero_bytes(size_t bytes, Buffer& out, std::string& err) {
    if (!alloc_raw_buffer(bytes, out, err)) return false;
#if ANNUL_HAS_GEMMA4_GPU_RT
    if (out.on_vulkan && gpu_rt_) {
      if (bytes > 0u) {
        std::vector<uint8_t> zeros(bytes, 0u);
        return gpu_rt_->upload(out.vk_buf, zeros.data(), bytes, 0u, err);
      }
      return true;
    }
#endif
    if (bytes > 0u) std::memset(out.host_ptr(), 0, bytes);
    return true;
  }

  bool alloc_scratch_f32(size_t count, Buffer& out, std::string& err) {
    const size_t bytes = count * sizeof(float);
    if (!alloc_zero_bytes(bytes, out, err)) return false;
    if (active_backend_ == Gemma4BackendKind::Metal ||
        is_gpu_rt()) {
      vram_.device_scratch_bytes += bytes;
    } else {
      vram_.host_staging_bytes += bytes;
    }
    return true;
  }

  bool alloc_and_upload_f32(const std::vector<float>& src, Buffer& out, std::string& err) {
    const size_t bytes = src.size() * sizeof(float);
    if (!alloc_raw_buffer(bytes, out, err)) return false;
#if ANNUL_HAS_GEMMA4_GPU_RT
    if (out.on_vulkan && gpu_rt_) {
      if (bytes > 0u && !gpu_rt_->upload(out.vk_buf, src.data(), bytes, 0u, err)) return false;
      vram_.device_text_bytes += bytes;
      return true;
    }
#endif
    if (bytes > 0u) std::memcpy(out.host_ptr(), src.data(), bytes);
    vram_.device_text_bytes += bytes;
    return true;
  }

#if ANNUL_HAS_GEMMA4_GPU_RT
  bool upload_f16_tiles(const std::vector<float>& src, int32_t rows, int32_t cols, Buffer& out,
                        std::string& err) {
    std::vector<uint16_t> half(src.size()), tiles(src.size());
    for (size_t i = 0u; i < src.size(); ++i) half[i] = quant::f32_to_f16(std::clamp(src[i], -65504.0f, 65504.0f));
    gemma4_vulkan::f16_rows_to_tiles(half.data(), static_cast<uint32_t>(rows), static_cast<uint32_t>(cols),
                                     tiles.data());
    return alloc_raw_buffer(tiles.size() * sizeof(uint16_t), out, err) &&
           gpu_rt_->upload(out.vk_buf, tiles.data(), tiles.size() * sizeof(uint16_t), 0u, err);
  }
#endif

  static void convert_bf16_to_f16_inplace(std::vector<uint16_t>& vals) noexcept {
    for (uint16_t& v : vals) {
      const float f = std::clamp(quant::bf16_to_f32(v), -65504.0f, 65504.0f);
      v = quant::f32_to_f16(f);
    }
  }

  // True when a matrix of this shape is kept in FP16 tiles: the device has the product for it.
  [[nodiscard]] bool tiles_fit(uint64_t rows, uint64_t cols) const noexcept {
#if ANNUL_HAS_GEMMA4_GPU_RT
    return is_gpu_rt() && gpu_rt_.supports_f16_tiles() && rows % 16u == 0u && cols % 16u == 0u;
#else
    (void)rows;
    (void)cols;
    return false;
#endif
  }

  bool load_weight_16bit(std::string_view name, bool as_f16, Buffer& out, std::string& err,
                         [[maybe_unused]] bool tiled = false) {
    const auto* tv = archive_->require_tensor(name, err);
    if (!tv) return false;
    std::vector<uint16_t> vals;
    if (!tv->read_bf16(vals, err)) return false;
    if (as_f16) convert_bf16_to_f16_inplace(vals);
#if ANNUL_HAS_GEMMA4_GPU_RT
    if (tiled) {
      std::vector<uint16_t> tiles(vals.size());
      gemma4_vulkan::f16_rows_to_tiles(vals.data(), static_cast<uint32_t>(tv->shape[0]),
                                       static_cast<uint32_t>(tv->shape[1]), tiles.data());
      vals.swap(tiles);
    }
#endif
    const size_t bytes = vals.size() * sizeof(uint16_t);
    if (!alloc_raw_buffer(bytes, out, err)) return false;
#if ANNUL_HAS_GEMMA4_GPU_RT
    if (out.on_vulkan && gpu_rt_) {
      if (bytes > 0u && !gpu_rt_->upload(out.vk_buf, vals.data(), bytes, 0u, err)) return false;
      vram_.device_text_bytes += bytes;
      return true;
    }
#endif
    if (bytes > 0u) std::memcpy(out.host_ptr(), vals.data(), bytes);
    vram_.device_text_bytes += bytes;
    return true;
  }

  bool load_norm_bf16(std::string_view name, Buffer& out, std::string& err) {
    return load_weight_16bit(name, false, out, err);
  }

  bool load_linear(std::string_view name, bool use_q8, WeightMat& out, std::string& err) {
    const auto* tv = archive_->require_tensor(name, err);
    if (!tv) return false;
    if (tv->shape.size() != 2u) {
      err = "expected 2D linear tensor for " + std::string(name);
      return false;
    }
    out.out_dim = static_cast<int32_t>(tv->shape[0]);
    out.in_dim = static_cast<int32_t>(tv->shape[1]);
    if (use_q8 && (out.in_dim % 32) == 0) {
      std::vector<uint8_t> q8;
      if (!tv->quantize_to_q8_0(q8, err)) return false;
      if (!alloc_raw_buffer(q8.size(), out.buf, err)) return false;
#if ANNUL_HAS_GEMMA4_GPU_RT
      if (out.buf.on_vulkan && gpu_rt_) {
        if (!gpu_rt_->upload(out.buf.vk_buf, q8.data(), q8.size(), 0u, err)) return false;
      } else
#endif
      {
        std::memcpy(out.buf.host_ptr(), q8.data(), q8.size());
      }
      out.is_q8 = true;
      out.is_f16 = false;
      vram_.device_text_bytes += q8.size();
      return true;
    }
    const bool use_f16 =
#if ANNUL_HAS_GEMMA4_GPU_RT
        (is_gpu_rt() && gpu_rt_.supports_fp16_wmma());
#else
        false;
#endif
    out.is_tiled = use_f16 && tiles_fit(tv->shape[0], tv->shape[1]);
    if (!load_weight_16bit(name, use_f16, out.buf, err, out.is_tiled)) return false;
    out.is_q8 = false;
    out.is_f16 = use_f16;
    return true;
  }

  // What a prompt asks of a pass, checked and worked out before any of it runs.
  struct PromptPlan {
    std::vector<const float*> mm_ptr;
    std::vector<float> xval_feats;
    bool use_span = false;
    size_t options_start = 0u;  // absolute; the sequence end when no option spans are read
    size_t l14_start = 0u;
    size_t l14_end = 0u;
    [[nodiscard]] const float* xval_ptr() const noexcept {
      return xval_feats.empty() ? nullptr : xval_feats.data();
    }
  };

  bool plan_prompt(size_t base_pos,
                   const uint32_t* token_ids,
                   size_t n_tokens,
                   const Gemma4MediaSpan* media_spans,
                   size_t n_media_spans,
                   bool compute_choice,
                   const Gemma4ChoiceSpan* choice_spans,
                   size_t n_choice_spans,
                   bool capture_l14_mean,
                   size_t l14_pool_start,
                   size_t l14_pool_end,
                   PromptPlan& out,
                   std::string& err) const {
    out.mm_ptr.assign(n_tokens, nullptr);
    for (size_t s = 0; s < n_media_spans; ++s) {
      const auto& sp = media_spans[s];
      if (sp.length > n_tokens || sp.start_pos > n_tokens - sp.length ||
          (sp.length > 0u && sp.embeddings == nullptr)) {
        err = "Gemma4Engine: invalid media span bounds";
        return false;
      }
      for (size_t k = 0; k < sp.length; ++k) {
        out.mm_ptr[sp.start_pos + k] =
            sp.embeddings + k * static_cast<size_t>(arch_.hidden_size);
      }
    }

    // Validate optional `choice_span.v1` option spans and compute `options_start`.
    out.use_span =
        (choice_span_.active && compute_choice && choice_spans != nullptr && n_choice_spans > 0u);
    const size_t total_seq = base_pos + n_tokens;
    out.options_start = total_seq;
    if (out.use_span) {
      if (n_choice_spans > kMaxChoiceOptions) {
        err = "Gemma4Engine: choice_spans count exceeds " + std::to_string(kMaxChoiceOptions);
        return false;
      }
      for (size_t k = 0u; k < n_choice_spans; ++k) {
        if (choice_spans[k].start < base_pos ||
            choice_spans[k].end <= choice_spans[k].start ||
            choice_spans[k].end > total_seq) {
          err = "Gemma4Engine: invalid choice_span bounds";
          return false;
        }
        out.options_start = std::min<size_t>(out.options_start, choice_spans[k].start);
      }
      const size_t tail_k = total_seq - out.options_start;
      const int32_t max_ring_tail = slot_ring_tokens_ - arch_.sliding_window + 1;
      if (max_ring_tail <= 0 || tail_k > static_cast<size_t>(max_ring_tail)) {
        err = "Gemma4Engine: choice_span tail_k exceeds sliding-window ring retention";
        return false;
      }
    }

    // Full-prompt `xval_num.v1` features exist only for an initial prompt (`base_pos == 0`), so
    // rank/median stay chunk-invariant and a continuation injects exact 0.0 (zero future-thought
    // numeric leakage, bit-for-bit parity with training).
    out.xval_feats.clear();
    if (xval_num_.active && base_pos == 0u && archive_ && archive_->has_tokenizer()) {
      out.xval_feats = extract_xval_num_features_from_tokenizer(
          archive_->tokenizer(), token_ids, n_tokens, out.mm_ptr.data());
    }

    out.l14_start = 0u;
    out.l14_end = n_tokens;
    if (capture_l14_mean && l14_pool_end > l14_pool_start) {
      if (l14_pool_end > n_tokens) {
        err = "Gemma4Engine: l14_pool_end exceeds n_tokens";
        return false;
      }
      out.l14_start = l14_pool_start;
      out.l14_end = l14_pool_end;
    }
    return true;
  }

  // Read one whole prompt's scores from its final hidden states.
  bool score_whole_prompt(const std::vector<float>& h_span_tail,
                          size_t n_tokens,
                          bool use_span,
                          size_t options_start,
                          const Gemma4ChoiceSpan* choice_spans,
                          size_t n_choice_spans,
                          bool compute_logits,
                          bool compute_choice,
                          Gemma4ForwardResult& out,
                          std::string& err) {
    if (compute_choice) {
      const size_t tk = use_span ? (n_tokens - options_start) : 0u;
      if (!score_choice_letters(out.last_hidden.data(), out.choice_logits, out.choice_tau, err,
                                use_span ? h_span_tail.data() : nullptr, tk,
                                use_span ? choice_spans : nullptr,
                                use_span ? n_choice_spans : 0u,
                                use_span ? options_start : 0u,
                                use_span ? &out.choice_span_h_opts : nullptr)) {
        return false;
      }
    }
    return !compute_logits ||
           compute_tiled_lm_head(out.last_hidden.data(), out.logits, out.argmax_token, err);
  }

  bool gather_chunk_inputs(
      SlotState& sl,
      const uint32_t* token_ids,
      const float* const* mm_embeds,
      int32_t M,
      std::string& err,
      const float* xval_feats = nullptr,
      size_t xval_offset = 0u) const {
    float* h_dst =
#if ANNUL_HAS_GEMMA4_GPU_RT
        (is_gpu_rt()) ? sl.sc.vk_host_h.data() :
#endif
        sl.sc.h.f32_mut();
    float* ple_dst =
#if ANNUL_HAS_GEMMA4_GPU_RT
        (is_gpu_rt()) ? sl.sc.vk_host_ple_tok.data() :
#endif
        (arch_.ple_dim > 0 ? sl.sc.ple_tok.f32_mut() : nullptr);
    return gather_inputs(token_ids, mm_embeds, M, xval_feats, xval_offset, h_dst, ple_dst, err);
  }

  // Embed `M` words: hidden states into `h_dst`, per-layer embeddings `[M, n_l, ple_d]` into `ple_dst`.
  bool gather_inputs(
      const uint32_t* token_ids,
      const float* const* mm_embeds,
      int32_t M,
      const float* xval_feats,
      size_t xval_offset,
      float* h_dst,
      float* ple_dst,
      std::string& err) const {
    const int32_t h = arch_.hidden_size;
    const float emb_scale = arch_.embed_scale();

    for (int32_t m = 0; m < M; ++m) {
      if (mm_embeds && mm_embeds[m] != nullptr) {
        std::memcpy(h_dst + static_cast<size_t>(m) * h,
                    mm_embeds[m],
                    static_cast<size_t>(h) * sizeof(float));
      } else {
        const uint32_t tid = token_ids[m];
        if (!embed_tokens_tv_->gather_rows_f32(
                &tid, 1u, static_cast<size_t>(h), emb_scale,
                h_dst + static_cast<size_t>(m) * h, err)) {
          return false;
        }
      }
    }
    if (xval_num_.active && xval_feats != nullptr) {
      apply_xval_num_host(h_dst, xval_feats, xval_offset, M, h, xval_num_);
    }

    if (arch_.ple_dim > 0) {
      const int32_t l = arch_.num_hidden_layers;
      const int32_t ple_d = arch_.ple_dim;
      const float ple_scale = arch_.ple_embed_scale();
      std::vector<uint32_t> ple_ids(static_cast<size_t>(M));
      for (int32_t m = 0; m < M; ++m) {
        uint32_t tid = token_ids[m];
        if (mm_embeds && mm_embeds[m] != nullptr) {
          tid = arch_.tokens.pad_token_id;
        } else if (tid >= arch_.vocab_size_per_layer_input) {
          tid = arch_.tokens.pad_token_id;
        }
        ple_ids[static_cast<size_t>(m)] = tid;
      }
      if (!embed_ple_tv_->gather_rows_f32(
              ple_ids.data(),
              static_cast<size_t>(M),
              static_cast<size_t>(l) * static_cast<size_t>(ple_d),
              ple_scale,
              ple_dst,
              err)) {
        return false;
      }
    }
    return true;
  }

  static void accumulate_l14_rows_range(
      const float* src, int32_t count, int32_t h, size_t rel_start, size_t rel_end,
      double* sum_acc) noexcept {
    if (!src || !sum_acc || count <= 0 || h <= 0) return;
    const size_t n_u = static_cast<size_t>(count);
    const size_t lo = (rel_end > rel_start && rel_end <= n_u) ? rel_start : 0u;
    const size_t hi = (rel_end > rel_start && rel_end <= n_u) ? rel_end : n_u;
    for (size_t m = lo; m < hi; ++m) {
      const float* row = src + m * static_cast<size_t>(h);
      for (int32_t d = 0; d < h; ++d) {
        sum_acc[d] += static_cast<double>(row[d]);
      }
    }
  }

  static void finalize_l14_mean(
      const double* sum_acc, size_t n_tokens, int32_t h, std::vector<float>& out) {
    out.clear();
    if (!sum_acc || n_tokens == 0u || h <= 0) return;
    out.resize(static_cast<size_t>(h));
    const double inv_n = 1.0 / static_cast<double>(n_tokens);
    for (int32_t d = 0; d < h; ++d) {
      out[static_cast<size_t>(d)] = static_cast<float>(sum_acc[d] * inv_n);
    }
  }

  static void compute_l14_mean_from_seq(
      const float* h_seq, int32_t n_tokens, int32_t h,
      size_t pool_start, size_t pool_end, std::vector<float>& out) {
    out.clear();
    if (!h_seq || n_tokens <= 0 || h <= 0) return;
    const size_t n_u = static_cast<size_t>(n_tokens);
    const size_t lo = (pool_end > pool_start && pool_end <= n_u) ? pool_start : 0u;
    const size_t hi = (pool_end > pool_start && pool_end <= n_u) ? pool_end : n_u;
    std::vector<double> acc(static_cast<size_t>(h), 0.0);
    accumulate_l14_rows_range(h_seq, n_tokens, h, lo, hi, acc.data());
    finalize_l14_mean(acc.data(), hi - lo, h, out);
  }

  bool run_subchunk(
      SlotState& sl,
      const uint32_t* token_ids,
      const float* const* mm_embeds,
      int32_t M,
      int32_t pos_start,
      bool is_last_chunk,
      int32_t loop_passes,
      Gemma4ForwardResult& out,
      std::string& err,
      const float* xval_feats = nullptr,
      size_t xval_offset = 0u,
      int32_t span_options_start = -1,
      float* span_h_mid = nullptr,
      float* span_ple_mid = nullptr,
      double* l14_sum_acc = nullptr,
      size_t l14_rel_start = 0u,
      size_t l14_rel_end = 0u) {
    if (!gather_chunk_inputs(sl, token_ids, mm_embeds, M, err, xval_feats, xval_offset)) {
      return false;
    }

#if defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL
    if (active_backend_ == Gemma4BackendKind::Metal && !kv_unshare_active_) {
      return run_subchunk_metal(sl, M, pos_start, is_last_chunk, loop_passes, out, err,
                                l14_sum_acc, l14_rel_start, l14_rel_end);
    }
#endif
#if ANNUL_HAS_GEMMA4_GPU_RT
    if (is_gpu_rt()) {
      return run_subchunk_vulkan(sl, M, pos_start, is_last_chunk, loop_passes, out, err,
                                 l14_sum_acc, l14_rel_start, l14_rel_end);
    }
#endif
    return run_subchunk_cpu(sl, M, pos_start, is_last_chunk, loop_passes, out, err,
                            span_options_start, span_h_mid, span_ple_mid,
                            l14_sum_acc, l14_rel_start, l14_rel_end);
  }

  // -------------------------------------------------------------------------
  // CPU C++20 Reference & Multi-Threaded Implementation
  // -------------------------------------------------------------------------

  void cpu_linear(const Buffer& x, const WeightMat& w, Buffer& y, int32_t M) const {
    if (w.is_q8) {
      detail::matmul_q8_0_host(
          x.f32(), w.buf.u8(), y.f32_mut(), M, w.out_dim, w.in_dim, opts_.cpu_threads);
    } else {
      detail::matmul_bf16_host(
          x.f32(), w.buf.bf16(), y.f32_mut(), M, w.out_dim, w.in_dim, opts_.cpu_threads);
    }
  }

  void cpu_kv_write(
      Buffer& pool,
      const tq_kv::KvPageSoaLayout& layout,
      const float* K,
      const float* V,
      int32_t M,
      int32_t pos_start,
      int32_t ring_tokens) const {
    const int32_t n_kv = layout.n_kv_heads;
    const int32_t hd = layout.head_dim;
    const size_t page_bytes = layout.page_bytes();
    uint8_t* pool_base = pool.u8_mut();

    for (int32_t m = 0; m < M; ++m) {
      const int32_t log_pos = pos_start + m;
      const int32_t phys_pos = (ring_tokens > 0) ? (log_pos % ring_tokens) : log_pos;
      const int32_t page_idx = phys_pos / layout.page_tokens;
      const int32_t tok_in_page = phys_pos % layout.page_tokens;
      uint8_t* page_ptr = pool_base + static_cast<size_t>(page_idx) * page_bytes;

      for (int32_t kh = 0; kh < n_kv; ++kh) {
        const float* kp = K + (static_cast<size_t>(m) * n_kv + kh) * hd;
        const float* vp = V + (static_cast<size_t>(m) * n_kv + kh) * hd;
        uint8_t* k_pay = page_ptr + layout.token_payload_offset(false, tok_in_page, kh);
        uint8_t* v_pay = page_ptr + layout.token_payload_offset(true, tok_in_page, kh);

        if (layout.mode == tq_kv::VellumKvQuantMode::FP16) {
          for (int32_t d = 0; d < hd; ++d) {
            quant::store_le16(k_pay + static_cast<size_t>(d) * 2u, quant::f32_to_f16(kp[d]));
            quant::store_le16(v_pay + static_cast<size_t>(d) * 2u, quant::f32_to_f16(vp[d]));
          }
        } else if (layout.mode == tq_kv::VellumKvQuantMode::TQ8) {
          auto* k_sc = reinterpret_cast<uint16_t*>(
              page_ptr + layout.token_scale_offset(false, tok_in_page, kh));
          auto* v_sc = reinterpret_cast<uint16_t*>(
              page_ptr + layout.token_scale_offset(true, tok_in_page, kh));
          tq_kv::tq8_quantize_n128_host(kp, hd, reinterpret_cast<int8_t*>(k_pay), k_sc);
          tq_kv::tq8_quantize_n128_host(vp, hd, reinterpret_cast<int8_t*>(v_pay), v_sc);
        } else {
          auto* k_sc = reinterpret_cast<uint16_t*>(
              page_ptr + layout.token_scale_offset(false, tok_in_page, kh));
          auto* v_sc = reinterpret_cast<uint16_t*>(
              page_ptr + layout.token_scale_offset(true, tok_in_page, kh));
          tq_kv::tq4_quantize_n128_host(kp, hd, true, k_pay, k_sc);
          tq_kv::tq4_quantize_n128_host(vp, hd, false, v_pay, v_sc);
        }
      }
    }
  }

  void cpu_attention(
      const Buffer& pool,
      const tq_kv::KvPageSoaLayout& layout,
      const float* Q,
      float* O,
      int32_t M,
      int32_t pos_start,
      int32_t sliding_window,
      int32_t ring_tokens,
      int32_t bidir_kv_len = 0) const {
    const int32_t n_q = arch_.num_attention_heads;
    const int32_t n_kv = layout.n_kv_heads;
    const int32_t rep = n_q / n_kv;
    const int32_t hd = layout.head_dim;
    const size_t page_bytes = layout.page_bytes();
    const uint8_t* pool_base = pool.u8();

    std::vector<float> q_rot(static_cast<size_t>(hd));
    std::vector<float> k_tmp(static_cast<size_t>(hd));
    std::vector<float> v_tmp(static_cast<size_t>(hd));
    std::vector<float> acc(static_cast<size_t>(hd));

    for (int32_t m = 0; m < M; ++m) {
      const int32_t q_pos = pos_start + m;
      const int32_t k_start =
          (bidir_kv_len > 0)
              ? 0
              : ((sliding_window > 0 && q_pos >= sliding_window) ? (q_pos - sliding_window + 1) : 0);
      const int32_t k_end = (bidir_kv_len > 0) ? bidir_kv_len : (q_pos + 1);

      for (int32_t hq = 0; hq < n_q; ++hq) {
        const int32_t kh = hq / rep;
        const float* q_src = Q + (static_cast<size_t>(m) * n_q + hq) * hd;
        std::memcpy(q_rot.data(), q_src, static_cast<size_t>(hd) * sizeof(float));
        if (layout.mode != tq_kv::VellumKvQuantMode::FP16) {
          tq_kv::fwht_n128_host(q_rot.data(), hd, false);
        }

        std::fill(acc.begin(), acc.end(), 0.0f);
        float m_max = 0.0f;
        float l_sum = 0.0f;

        for (int32_t k_pos = k_start; k_pos < k_end; ++k_pos) {
          const int32_t phys_pos = (ring_tokens > 0) ? (k_pos % ring_tokens) : k_pos;
          const int32_t page_idx = phys_pos / layout.page_tokens;
          const int32_t tok_in_page = phys_pos % layout.page_tokens;
          const uint8_t* page_ptr = pool_base + static_cast<size_t>(page_idx) * page_bytes;
          const uint8_t* k_pay = page_ptr + layout.token_payload_offset(false, tok_in_page, kh);
          const uint8_t* v_pay = page_ptr + layout.token_payload_offset(true, tok_in_page, kh);

          if (layout.mode == tq_kv::VellumKvQuantMode::FP16) {
            for (int32_t d = 0; d < hd; ++d) {
              k_tmp[static_cast<size_t>(d)] =
                  quant::f16_to_f32(quant::load_le16(k_pay + static_cast<size_t>(d) * 2u));
              v_tmp[static_cast<size_t>(d)] =
                  quant::f16_to_f32(quant::load_le16(v_pay + static_cast<size_t>(d) * 2u));
            }
          } else if (layout.mode == tq_kv::VellumKvQuantMode::TQ8) {
            const auto* k_sc = reinterpret_cast<const uint16_t*>(
                page_ptr + layout.token_scale_offset(false, tok_in_page, kh));
            const auto* v_sc = reinterpret_cast<const uint16_t*>(
                page_ptr + layout.token_scale_offset(true, tok_in_page, kh));
            tq_kv::tq8_dequantize_n128_host(
                reinterpret_cast<const int8_t*>(k_pay), k_sc, hd, k_tmp.data());
            tq_kv::tq8_dequantize_n128_host(
                reinterpret_cast<const int8_t*>(v_pay), v_sc, hd, v_tmp.data());
          } else {
            const auto* k_sc = reinterpret_cast<const uint16_t*>(
                page_ptr + layout.token_scale_offset(false, tok_in_page, kh));
            const auto* v_sc = reinterpret_cast<const uint16_t*>(
                page_ptr + layout.token_scale_offset(true, tok_in_page, kh));
            tq_kv::tq4_dequantize_n128_host(k_pay, k_sc, hd, k_tmp.data());
            tq_kv::tq4_dequantize_n128_host(v_pay, v_sc, hd, v_tmp.data());
          }

          double dot = 0.0;
          for (int32_t d = 0; d < hd; ++d) {
            dot += static_cast<double>(q_rot[static_cast<size_t>(d)]) *
                   static_cast<double>(k_tmp[static_cast<size_t>(d)]);
          }
          const float score = static_cast<float>(dot);  // attention_scale == 1.0
          if (k_pos == k_start) {
            m_max = score;
            l_sum = 1.0f;
            for (int32_t d = 0; d < hd; ++d) acc[static_cast<size_t>(d)] = v_tmp[static_cast<size_t>(d)];
          } else {
            const float m_new = std::max(m_max, score);
            const float alpha = std::exp(m_max - m_new);
            const float p = std::exp(score - m_new);
            for (int32_t d = 0; d < hd; ++d) {
              acc[static_cast<size_t>(d)] =
                  acc[static_cast<size_t>(d)] * alpha + p * v_tmp[static_cast<size_t>(d)];
            }
            l_sum = l_sum * alpha + p;
            m_max = m_new;
          }
        }

        const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
        for (int32_t d = 0; d < hd; ++d) acc[static_cast<size_t>(d)] *= inv_l;
        if (layout.mode != tq_kv::VellumKvQuantMode::FP16) {
          tq_kv::fwht_n128_host(acc.data(), hd, true);
        }
        float* o_dst = O + (static_cast<size_t>(m) * n_q + hq) * hd;
        std::memcpy(o_dst, acc.data(), static_cast<size_t>(hd) * sizeof(float));
      }
    }
  }

  // Gather & position-mask `[M, kEngramDim]` table rows on host (shared by CPU & GPU Engram).
  bool gather_engram_embeddings_host(
      const EngramTriple* triples,
      int32_t M,
      const EngramSiteWeights& eg,
      float* out_e_all,
      std::string& err) const {
    if (!eg.active || M <= 0) return true;
    const size_t um = static_cast<size_t>(M);
    const size_t buckets = eg.buckets;
    std::vector<uint32_t> row_ids(um * static_cast<size_t>(kEngramHeads));
    for (size_t m = 0; m < um; ++m) {
      engram_bucket_ids(
          triples[m],
          engram_canon_id_,
          buckets,
          row_ids.data() + m * static_cast<size_t>(kEngramHeads));
    }
    if (!eg.table_tv->gather_rows_f32(
            row_ids.data(), row_ids.size(), static_cast<size_t>(kEngramHeadDim), 1.0f,
            out_e_all, err)) {
      return false;
    }
    for (size_t m = 0; m < um; ++m) {
      float* e = out_e_all + m * static_cast<size_t>(kEngramDim);
      if (triples[m].abs_pos <= 0) {
        std::fill(e, e + kEngramDim, 0.0f);
      } else if (triples[m].abs_pos == 1) {
        std::fill(e + 2 * kEngramHeadDim, e + kEngramDim, 0.0f);
      }
    }
    return true;
  }

  // Apply `engram.v1` context-aware gated residual directly on host f32 hidden states `[M, h]`.
  // Shared bit-exact implementation across CPU, Vulkan, and shared-prefix batching.
  bool apply_engram_triples_host(
      float* h_io,
      const EngramTriple* triples,
      int32_t M,
      const EngramSiteWeights& eg,
      int32_t h,
      float eps,
      std::string& err) const {
    if (!eg.active || M <= 0) return true;
    const size_t um = static_cast<size_t>(M);
    std::vector<float> e_all(um * static_cast<size_t>(kEngramDim));
    if (!gather_engram_embeddings_host(triples, M, eg, e_all.data(), err)) {
      return false;
    }
    const float inv_sqrt_h = 1.0f / std::sqrt(static_cast<float>(h));
    std::vector<float> k_raw(static_cast<size_t>(h));
    for (size_t m = 0; m < um; ++m) {
      const float* e = e_all.data() + m * static_cast<size_t>(kEngramDim);
      float* hr = h_io + m * static_cast<size_t>(h);
      double sum_h2 = 0.0;
      for (int32_t d = 0; d < h; ++d) sum_h2 += double(hr[d]) * double(hr[d]);
      const float inv_rms_h = 1.0f / std::sqrt(static_cast<float>(sum_h2 / double(h)) + eps);

      double sum_k2 = 0.0;
      for (int32_t d = 0; d < h; ++d) {
        const float* wk = eg.w_k.data() + static_cast<size_t>(d) * static_cast<size_t>(kEngramDim);
        float acc = 0.0f;
        for (int32_t j = 0; j < kEngramDim; ++j) acc += e[j] * wk[j];
        k_raw[static_cast<size_t>(d)] = acc;
        sum_k2 += double(acc) * double(acc);
      }
      const float inv_rms_k = 1.0f / std::sqrt(static_cast<float>(sum_k2 / double(h)) + eps);

      double dot = 0.0;
      for (int32_t d = 0; d < h; ++d) {
        const float qh = hr[d] * inv_rms_h * eg.q_norm[static_cast<size_t>(d)];
        const float ke = k_raw[static_cast<size_t>(d)] * inv_rms_k * eg.k_norm[static_cast<size_t>(d)];
        dot += double(qh) * double(ke);
      }
      const float gate = 1.0f / (1.0f + std::exp(-static_cast<float>(dot) * inv_sqrt_h));

      for (int32_t d = 0; d < h; ++d) {
        const float* wv = eg.w_v.data() + static_cast<size_t>(d) * static_cast<size_t>(kEngramDim);
        float acc = 0.0f;
        for (int32_t j = 0; j < kEngramDim; ++j) acc += e[j] * wv[j];
        hr[d] += gate * acc;
      }
    }
    return true;
  }

  // Gather `engram.v3` embeddings `[(lead + M), eg.slice_dim]` on host (shared by CPU & GPU).
  template <typename TokFn>
  bool gather_engram_v3_embeddings_host(
      int32_t pos_start,
      int32_t M,
      TokFn&& tok_at,
      const EngramSiteWeights& eg,
      int32_t& lead_out,
      std::vector<float>& e_ctx_out,
      std::string& err) const {
    const int32_t ctx_start = std::max<int32_t>(0, pos_start - (kEngramV3SconvK - 1));
    lead_out = pos_start - ctx_start;
    const int32_t m_ctx = lead_out + M;
    const size_t um_ctx = static_cast<size_t>(m_ctx);
    const size_t sd = eg.slice_dim;
    const size_t slice_hd = sd / static_cast<size_t>(kEngramV3Heads);

    std::vector<uint32_t> row_ids(um_ctx * static_cast<size_t>(kEngramV3Heads), kEngramV3ZeroMask);
    EngramV3State st;
    for (int32_t q = 0; q < pos_start + M; ++q) {
      const uint32_t tid = tok_at(q);
      const auto pv = engram_piece_table_.piece_bytes(tid);
      if (pv.is_special) {
        st.reset_special();
      } else {
        st.push_raw_bytes(pv.data, pv.len);
        if (q >= ctx_start) {
          engram_v3_bucket_ids(
              st, false, engram_hot_table_, eg.buckets,
              row_ids.data() + static_cast<size_t>(q - ctx_start) * static_cast<size_t>(kEngramV3Heads));
        }
      }
    }

    e_ctx_out.assign(um_ctx * sd, 0.0f);
    return eg.table_tv->gather_rows_prefix_f32(
        row_ids.data(), row_ids.size(), slice_hd, kEngramV3ZeroMask, 1.0f,
        e_ctx_out.data(), err);
  }

  // Apply `engram.v3` context gate + causal depthwise `sconv(k=4)` + `SiLU` + `gamma_k`
  // given precomputed `k_raw[M, h]` and `u_ctx[(lead + M), h]` (shared by CPU & GPU).
  void apply_engram_v3_gate_sconv_host(
      float* h_io,
      const float* k_raw,
      const float* u_ctx,
      int32_t lead,
      int32_t M,
      const EngramSiteWeights& eg,
      int32_t h,
      float eps,
      int32_t loop_step) const noexcept {
    const size_t uh = static_cast<size_t>(h);
    const int32_t k_idx =
        std::min<int32_t>(std::max<int32_t>(loop_step, 0), kEngramV3LoopGammaLen - 1);
    const float gamma_k = eg.loop_gamma[static_cast<size_t>(k_idx)];
    const float inv_sqrt_h = 1.0f / std::sqrt(static_cast<float>(h));

    for (int32_t m = 0; m < M; ++m) {
      const size_t r = static_cast<size_t>(lead + m);
      float* hr = h_io + static_cast<size_t>(m) * uh;
      const float* kr = k_raw + static_cast<size_t>(m) * uh;

      double sum_h2 = 0.0;
      double sum_k2 = 0.0;
      for (size_t d = 0u; d < uh; ++d) {
        sum_h2 += double(hr[d]) * double(hr[d]);
        sum_k2 += double(kr[d]) * double(kr[d]);
      }
      const float inv_rms_h = 1.0f / std::sqrt(static_cast<float>(sum_h2 / double(h)) + eps);
      const float inv_rms_k = 1.0f / std::sqrt(static_cast<float>(sum_k2 / double(h)) + eps);

      double dot = 0.0;
      for (size_t d = 0u; d < uh; ++d) {
        const float qh = hr[d] * inv_rms_h * eg.q_norm[d];
        const float ke = kr[d] * inv_rms_k * eg.k_norm[d];
        dot += double(qh) * double(ke);
      }
      const float alpha = 1.0f / (1.0f + std::exp(-static_cast<float>(dot) * inv_sqrt_h));
      const float scaled_gate = gamma_k * alpha;

      for (size_t d = 0u; d < uh; ++d) {
        const float* scw = eg.sconv_dw.data() + d * static_cast<size_t>(kEngramV3SconvK);
        float conv = 0.0f;
        for (int32_t j = 0; j < kEngramV3SconvK; ++j) {
          const int32_t src = static_cast<int32_t>(r) + j - (kEngramV3SconvK - 1);
          if (src >= 0) {
            conv += scw[static_cast<size_t>(j)] * u_ctx[static_cast<size_t>(src) * uh + d];
          }
        }
        const float silu_v = conv / (1.0f + std::exp(-conv));
        hr[d] += scaled_gate * silu_v;
      }
    }
  }

  // Unified `engram.v3` loop-aware causal depthwise `sconv(k=4)` + `SiLU` + `gamma_k` gated
  // residual over `[pos_start .. pos_start + M)` using `TokFn(abs_pos)` for 3-token causal warmup!
  template <typename TokFn>
  bool apply_engram_v3_range_host(
      float* h_io,
      int32_t pos_start,
      int32_t M,
      TokFn&& tok_at,
      const EngramSiteWeights& eg,
      int32_t h,
      float eps,
      int32_t loop_step,
      std::string& err) const {
    if (!eg.active || M <= 0) return true;
    int32_t lead = 0;
    std::vector<float> e_ctx;
    if (!gather_engram_v3_embeddings_host(pos_start, M, tok_at, eg, lead, e_ctx, err)) {
      return false;
    }

    const size_t sd = eg.slice_dim;
    const size_t um_ctx = static_cast<size_t>(lead + M);
    const size_t uh = static_cast<size_t>(h);
    std::vector<float> u_ctx(um_ctx * uh, 0.0f);
    for (size_t r = 0u; r < um_ctx; ++r) {
      const float* er = e_ctx.data() + r * sd;
      float* ur = u_ctx.data() + r * uh;
      for (size_t d = 0u; d < uh; ++d) {
        const float* wv = eg.w_v.data() + d * sd;
        float acc = 0.0f;
        for (size_t j = 0u; j < sd; ++j) acc += er[j] * wv[j];
        ur[d] = acc;
      }
    }

    std::vector<float> k_raw(static_cast<size_t>(M) * uh, 0.0f);
    for (int32_t m = 0; m < M; ++m) {
      const float* er = e_ctx.data() + static_cast<size_t>(lead + m) * sd;
      float* kr = k_raw.data() + static_cast<size_t>(m) * uh;
      for (size_t d = 0u; d < uh; ++d) {
        const float* wk = eg.w_k.data() + d * sd;
        float acc = 0.0f;
        for (size_t j = 0u; j < sd; ++j) acc += er[j] * wk[j];
        kr[d] = acc;
      }
    }

    apply_engram_v3_gate_sconv_host(
        h_io, k_raw.data(), u_ctx.data(), lead, M, eg, h, eps, loop_step);
    return true;
  }

  bool apply_slot_engram_host(
      float* h_io,
      const std::vector<uint32_t>& history,
      int32_t pos_start,
      int32_t M,
      const EngramSiteWeights& eg,
      int32_t h,
      float eps,
      int32_t loop_step,
      std::string& err) const {
    if (!eg.active || M <= 0) return true;
    if (eg.version == 3) {
      auto tok_at = [&](int32_t ap) -> uint32_t {
        return (ap >= 0 && static_cast<size_t>(ap) < history.size())
                   ? history[static_cast<size_t>(ap)]
                   : 0u;
      };
      return apply_engram_v3_range_host(h_io, pos_start, M, tok_at, eg, h, eps, loop_step, err);
    }
    std::vector<EngramTriple> triples;
    build_slot_engram_triples(history, pos_start, M, triples);
    return apply_engram_triples_host(h_io, triples.data(), M, eg, h, eps, err);
  }

  template <typename TokFn>
  EngramTriple make_engram_triple_at(int32_t p, TokFn&& tok_at) const noexcept {
    EngramCanonState cst;
    if (!engram_canon_id_.empty()) {
      for (int32_t q = 0; q <= p; ++q) {
        cst.advance(engram_canon_id_, tok_at(q));
      }
    }
    return cst.to_triple(tok_at(p - 2), tok_at(p - 1), tok_at(p), p);
  }

  void build_slot_engram_triples(
      const std::vector<uint32_t>& history,
      int32_t pos_start,
      int32_t M,
      std::vector<EngramTriple>& out) const {
    out.resize(static_cast<size_t>(M));
    EngramCanonState cst;
    if (!engram_canon_id_.empty()) {
      const int32_t limit =
          std::min(pos_start, static_cast<int32_t>(history.size()));
      for (int32_t q = 0; q < limit; ++q) {
        cst.advance(engram_canon_id_, history[static_cast<size_t>(q)]);
      }
    }
    for (int32_t m = 0; m < M; ++m) {
      const int32_t p = pos_start + m;
      const uint32_t cur = (p >= 0 && static_cast<size_t>(p) < history.size()) ? history[static_cast<size_t>(p)] : 0u;
      const uint32_t p1 = (p >= 1 && static_cast<size_t>(p - 1) < history.size()) ? history[static_cast<size_t>(p - 1)] : 0u;
      const uint32_t p2 = (p >= 2 && static_cast<size_t>(p - 2) < history.size()) ? history[static_cast<size_t>(p - 2)] : 0u;
      cst.advance(engram_canon_id_, cur);
      out[static_cast<size_t>(m)] = cst.to_triple(p2, p1, cur, p);
    }
  }

  void cpu_write_kv_unshare_upper(
      SlotState& sl,
      std::vector<Buffer>& dst_full_pools,
      int32_t M,
      int32_t rope_pos_start,
      int32_t kv_write_start) const {
    if (!kv_unshare_active_ || kv_unshare_layers_.empty() || last_full_src_ < 0) return;
    const auto& src_lw = layers_[static_cast<size_t>(last_full_src_)];
    const int32_t h = arch_.hidden_size;
    const int32_t n_kv = arch_.full_kv_heads();
    const int32_t hd = src_lw.head_dim;
    const int32_t kv_dim = n_kv * hd;
    const int32_t r = kv_unshare_rank_;
    const float eps = arch_.rms_norm_eps;
    const float* x_ln = sl.sc.norm.f32();
    const float* k_raw = sl.sc.k.f32();
    const float* v_raw = sl.sc.v.f32();
    const float* rope_cs = rope_full_buf_.f32();
    float* mid = sl.sc.kv_unshare_mid.f32_mut();
    float* k_out = sl.sc.kv_unshare_tmp.f32_mut();
    float* v_out = k_out + static_cast<size_t>(M) * static_cast<size_t>(kv_dim);

    auto f32_proj = [](const float* x, const float* w, float* y,
                       int32_t rows, int32_t out_d, int32_t in_d) {
      for (int32_t m = 0; m < rows; ++m) {
        const float* xr = x + static_cast<size_t>(m) * static_cast<size_t>(in_d);
        float* yr = y + static_cast<size_t>(m) * static_cast<size_t>(out_d);
        for (int32_t o = 0; o < out_d; ++o) {
          const float* wr = w + static_cast<size_t>(o) * static_cast<size_t>(in_d);
          double acc = 0.0;
          for (int32_t i = 0; i < in_d; ++i) {
            acc += static_cast<double>(xr[i]) * static_cast<double>(wr[i]);
          }
          yr[o] = static_cast<float>(acc);
        }
      }
    };

    const size_t n_kv_elems = static_cast<size_t>(M) * static_cast<size_t>(kv_dim);
    for (const auto& u : kv_unshare_layers_) {
      f32_proj(x_ln, u.k_a.f32(), mid, M, r, h);
      f32_proj(mid, u.k_b.f32(), k_out, M, kv_dim, r);
      for (size_t e = 0; e < n_kv_elems; ++e) k_out[e] += k_raw[e];
      detail::rmsnorm_f32_host(k_out, src_lw.k_norm.bf16(), k_out, M * n_kv, hd, eps);
      for (int32_t m = 0; m < M; ++m) {
        detail::apply_rope_split_half_host(
            k_out + static_cast<size_t>(m) * static_cast<size_t>(kv_dim),
            n_kv, hd, rope_cs + static_cast<size_t>(rope_pos_start + m) * static_cast<size_t>(hd));
      }

      f32_proj(x_ln, u.v_a.f32(), mid, M, r, h);
      f32_proj(mid, u.v_b.f32(), v_out, M, kv_dim, r);
      for (size_t e = 0; e < n_kv_elems; ++e) v_out[e] += v_raw[e];
      detail::rmsnorm_f32_host(v_out, nullptr, v_out, M * n_kv, hd, eps);

      const int32_t u_kv_idx = layer_to_kv_idx_[static_cast<size_t>(u.layer)];
      cpu_kv_write(dst_full_pools[static_cast<size_t>(u_kv_idx)], full_page_layout_,
                   k_out, v_out, M, kv_write_start, /*ring=*/0);
    }
  }

  void cpu_run_layer(
      SlotState& sl,
      int32_t layer_idx,
      int32_t M,
      int32_t pos_start,
      int32_t ple_tok_offset,
      bool skip_kv_write = false,
      int32_t bidir_kv_len = 0,
      bool skip_engram = false,
      int32_t loop_step = 0) {
    const auto& lw = layers_[static_cast<size_t>(layer_idx)];
    const int32_t h = arch_.hidden_size;
    const int32_t n_q = arch_.num_attention_heads;
    const int32_t n_kv = arch_.kv_heads_for_layer(layer_idx);
    const int32_t hd = lw.head_dim;
    const int32_t ffn = arch_.mlp_dim_for_layer(layer_idx);
    const float eps = arch_.rms_norm_eps;
    const float* rope_cs = lw.is_full ? rope_full_buf_.f32() : rope_slide_buf_.f32();
    const auto& layout = lw.is_full ? full_page_layout_ : slide_page_layout_;
    const int32_t ring = lw.is_full ? 0 : slot_ring_tokens_;
    const int32_t swa = lw.is_full ? 0 : arch_.sliding_window;

    if (lw.engram.active && !skip_engram) {
      std::string eerr;
      (void)apply_slot_engram_host(
          sl.sc.h.f32_mut(), sl.token_history, pos_start, M, lw.engram, h, eps, loop_step, eerr);
    }

    // 1. Attention
    detail::rmsnorm_f32_host(sl.sc.h.f32(), lw.input_ln.bf16(), sl.sc.norm.f32_mut(), M, h, eps);
    cpu_linear(sl.sc.norm, lw.q_proj, sl.sc.q, M);
    detail::rmsnorm_f32_host(
        sl.sc.q.f32(), lw.q_norm.bf16(), sl.sc.q.f32_mut(), M * n_q, hd, eps);
    for (int32_t m = 0; m < M; ++m) {
      detail::apply_rope_split_half_host(
          sl.sc.q.f32_mut() + static_cast<size_t>(m) * n_q * hd,
          n_q,
          hd,
          rope_cs + static_cast<size_t>(pos_start + m) * hd);
    }

    const int32_t prod_layer =
        (lw.is_kv_shared && !lw.has_kv_unshare) ? lw.producer_layer : layer_idx;
    const int32_t kv_idx = layer_to_kv_idx_[static_cast<size_t>(prod_layer)];
    Buffer& kv_pool = lw.is_full ? sl.full_pools[static_cast<size_t>(kv_idx)]
                                 : sl.slide_pools[static_cast<size_t>(kv_idx)];

    if (!lw.is_kv_shared && !skip_kv_write) {
      cpu_linear(sl.sc.norm, lw.k_proj, sl.sc.k, M);
      cpu_linear(sl.sc.norm, lw.k_eq_v ? lw.k_proj : lw.v_proj, sl.sc.v, M);
      if (kv_unshare_active_ && layer_idx == last_full_src_) {
        cpu_write_kv_unshare_upper(sl, sl.full_pools, M, pos_start, pos_start);
      }
      detail::rmsnorm_f32_host(
          sl.sc.k.f32(), lw.k_norm.bf16(), sl.sc.k.f32_mut(), M * n_kv, hd, eps);
      for (int32_t m = 0; m < M; ++m) {
        detail::apply_rope_split_half_host(
            sl.sc.k.f32_mut() + static_cast<size_t>(m) * n_kv * hd,
            n_kv,
            hd,
            rope_cs + static_cast<size_t>(pos_start + m) * hd);
      }
      detail::rmsnorm_f32_host(
          sl.sc.v.f32(), nullptr, sl.sc.v.f32_mut(), M * n_kv, hd, eps);
      cpu_kv_write(kv_pool, layout, sl.sc.k.f32(), sl.sc.v.f32(), M, pos_start, ring);
    }

    cpu_attention(kv_pool, layout, sl.sc.q.f32(), sl.sc.attn.f32_mut(), M, pos_start, swa, ring,
                  bidir_kv_len);
    cpu_linear(sl.sc.attn, lw.o_proj, sl.sc.proj, M);
    detail::rmsnorm_f32_host(
        sl.sc.proj.f32(), lw.post_attn_ln.bf16(), sl.sc.proj.f32_mut(), M, h, eps);
    for (size_t k = 0; k < static_cast<size_t>(M) * h; ++k) {
      sl.sc.h.f32_mut()[k] += sl.sc.proj.f32()[k];
    }

    // 2. GeGLU MLP
    detail::rmsnorm_f32_host(sl.sc.h.f32(), lw.pre_ffn_ln.bf16(), sl.sc.norm.f32_mut(), M, h, eps);
    cpu_linear(sl.sc.norm, lw.gate_proj, sl.sc.gate, M);
    cpu_linear(sl.sc.norm, lw.up_proj, sl.sc.up, M);
    for (size_t k = 0; k < static_cast<size_t>(M) * ffn; ++k) {
      sl.sc.gate.f32_mut()[k] =
          detail::gelu_pytorch_tanh_f32(sl.sc.gate.f32()[k]) * sl.sc.up.f32()[k];
    }
    cpu_linear(sl.sc.gate, lw.down_proj, sl.sc.proj, M);
    detail::rmsnorm_f32_host(
        sl.sc.proj.f32(), lw.post_ffn_ln.bf16(), sl.sc.proj.f32_mut(), M, h, eps);
    for (size_t k = 0; k < static_cast<size_t>(M) * h; ++k) {
      sl.sc.h.f32_mut()[k] += sl.sc.proj.f32()[k];
    }

    // 3. PLE residual
    if (arch_.ple_dim > 0) {
      const int32_t ple_d = arch_.ple_dim;
      const int32_t n_l = arch_.num_hidden_layers;
      cpu_linear(sl.sc.h, lw.ple_gate, sl.sc.ple_gate, M);
      const float* ple_all = sl.sc.ple_all.f32();
      float* pg = sl.sc.ple_gate.f32_mut();
      for (int32_t m = 0; m < M; ++m) {
        const float* p_row =
            ple_all + (static_cast<size_t>(ple_tok_offset + m) * n_l + layer_idx) * ple_d;
        for (int32_t d = 0; d < ple_d; ++d) {
          pg[static_cast<size_t>(m) * ple_d + d] =
              detail::gelu_pytorch_tanh_f32(pg[static_cast<size_t>(m) * ple_d + d]) * p_row[d];
        }
      }
      cpu_linear(sl.sc.ple_gate, lw.ple_proj, sl.sc.proj, M);
      detail::rmsnorm_f32_host(
          sl.sc.proj.f32(), lw.post_ple_ln.bf16(), sl.sc.proj.f32_mut(), M, h, eps);
      for (size_t k = 0; k < static_cast<size_t>(M) * h; ++k) {
        sl.sc.h.f32_mut()[k] += sl.sc.proj.f32()[k];
      }
    }

    // 4. Layer scalar
    if (lw.layer_scalar != 1.0f) {
      for (size_t k = 0; k < static_cast<size_t>(M) * h; ++k) {
        sl.sc.h.f32_mut()[k] *= lw.layer_scalar;
      }
    }
  }

  bool run_subchunk_cpu(
      SlotState& sl,
      int32_t M,
      int32_t pos_start,
      bool is_last_chunk,
      int32_t loop_passes,
      Gemma4ForwardResult& out,
      std::string& err,
      int32_t span_options_start = -1,
      float* span_h_mid = nullptr,
      float* span_ple_mid = nullptr,
      double* l14_sum_acc = nullptr,
      size_t l14_rel_start = 0u,
      size_t l14_rel_end = 0u) {
    const int32_t h = arch_.hidden_size;
    const int32_t n_l = arch_.num_hidden_layers;
    const int32_t first_shared = arch_.first_kv_shared_layer();

    if (arch_.ple_dim > 0) {
      const int32_t ple_d = arch_.ple_dim;
      const float inv_sqrt_h = 1.0f / std::sqrt(static_cast<float>(h));
      const float inv_sqrt_2 = 1.0f / std::sqrt(2.0f);
      detail::matmul_bf16_host(
          sl.sc.h.f32(),
          ple_model_proj_.bf16(),
          sl.sc.ple_ctx.f32_mut(),
          M,
          n_l * ple_d,
          h,
          opts_.cpu_threads);
      detail::rmsnorm_f32_host(
          sl.sc.ple_ctx.f32(),
          ple_proj_norm_.bf16(),
          sl.sc.ple_ctx.f32_mut(),
          M * n_l,
          ple_d,
          arch_.rms_norm_eps,
          inv_sqrt_h);
      const float* cp = sl.sc.ple_ctx.f32();
      const float* tp = sl.sc.ple_tok.f32();
      float* op = sl.sc.ple_all.f32_mut();
      const size_t n_tot = static_cast<size_t>(M) * n_l * ple_d;
      for (size_t k = 0; k < n_tot; ++k) {
        op[k] = (cp[k] + tp[k]) * inv_sqrt_2;
      }
    }

    // Lower KV-producing layers 0..first_shared-1.
    for (int32_t i = 0; i < first_shared; ++i) {
      cpu_run_layer(sl, i, M, pos_start, 0);
    }
    if (l14_sum_acc != nullptr) {
      accumulate_l14_rows_range(sl.sc.h.f32(), M, h, l14_rel_start, l14_rel_end, l14_sum_acc);
    }

    if (span_options_start >= 0 && span_h_mid != nullptr) {
      const int32_t chunk_end = pos_start + M;
      if (chunk_end > span_options_start) {
        const int32_t lo_abs = std::max(pos_start, span_options_start);
        const int32_t lo_rel = lo_abs - pos_start;
        const int32_t cnt = chunk_end - lo_abs;
        const int32_t dst_row = lo_abs - span_options_start;
        std::memcpy(span_h_mid + static_cast<size_t>(dst_row) * h,
                    sl.sc.h.f32() + static_cast<size_t>(lo_rel) * h,
                    static_cast<size_t>(cnt * h) * sizeof(float));
        if (arch_.ple_dim > 0 && span_ple_mid != nullptr) {
          const size_t stride = static_cast<size_t>(n_l) * static_cast<size_t>(arch_.ple_dim);
          std::memcpy(span_ple_mid + static_cast<size_t>(dst_row) * stride,
                      sl.sc.ple_all.f32() + static_cast<size_t>(lo_rel) * stride,
                      static_cast<size_t>(cnt) * stride * sizeof(float));
        }
      }
      return true;
    }

    if (!is_last_chunk && !opts_.run_all_upper_tokens) {
      return true;
    }

    int32_t m_up = M;
    int32_t pos_up = pos_start;
    int32_t ple_off = 0;
    if (!opts_.run_all_upper_tokens && M > 1) {
      // Slice hidden states to T=1 last token for KV-shared upper layers.
      std::memmove(sl.sc.h.f32_mut(),
                   sl.sc.h.f32() + static_cast<size_t>(M - 1) * h,
                   static_cast<size_t>(h) * sizeof(float));
      m_up = 1;
      pos_up = pos_start + (M - 1);
      ple_off = M - 1;
    }

    if (loop_passes > 1 && m_up != 1) {
      err = "Gemma4Engine: multi-pass upper_loop requires m_up == 1";
      return false;
    }
    if (loop_passes <= 1) {
      for (int32_t i = first_shared; i < n_l; ++i) {
        cpu_run_layer(sl, i, m_up, pos_up, ple_off);
      }
    } else {
      const int32_t loop_s = arch_.upper_loop.start_layer;
      const int32_t loop_e = arch_.upper_loop.end_layer;
      for (int32_t i = first_shared; i < loop_s; ++i) {
        cpu_run_layer(sl, i, 1, pos_up, ple_off);
      }
      std::memcpy(sl.sc.loop_base.f32_mut(), sl.sc.h.f32(), static_cast<size_t>(h) * sizeof(float));
      for (int32_t pass = 0; pass < loop_passes; ++pass) {
        if (pass > 0) {
          const float* hb = sl.sc.loop_base.f32();
          const float* hp = sl.sc.h.f32();
          float* hi = sl.sc.loop_in.f32_mut();
          if (upper_loop_g_res_len_ > 0) {
            const float* gr = upper_loop_g_res_.f32();
            for (int32_t d = 0; d < h; ++d) {
              const float g = (upper_loop_g_res_len_ == 1) ? gr[0] : gr[d];
              hi[d] = hb[d] + std::tanh(g) * (hp[d] - hb[d]);
            }
          } else {
            double sb = 0.0, sp = 0.0;
            for (int32_t d = 0; d < h; ++d) {
              sb += static_cast<double>(hb[d]) * hb[d];
              sp += static_cast<double>(hp[d]) * hp[d];
            }
            const float rms_b = static_cast<float>(std::sqrt(sb / h));
            const float rms_p = std::max(static_cast<float>(std::sqrt(sp / h)), 1e-6f);
            const float ratio = rms_b / rms_p;
            const float alpha = arch_.upper_loop.damping_alpha;
            for (int32_t d = 0; d < h; ++d) {
              hi[d] = (1.0f - alpha) * hb[d] + alpha * (hp[d] * ratio);
            }
          }
          std::memcpy(sl.sc.h.f32_mut(), hi, static_cast<size_t>(h) * sizeof(float));
        }
        for (int32_t i = loop_s; i < loop_e; ++i) {
          cpu_run_layer(sl, i, 1, pos_up, ple_off, false, 0, false, pass);
        }
      }
      for (int32_t i = loop_e; i < n_l; ++i) {
        cpu_run_layer(sl, i, 1, pos_up, ple_off);
      }
    }

    if (is_last_chunk) {
      out.last_hidden.resize(static_cast<size_t>(h));
      const float* last_h = sl.sc.h.f32() + static_cast<size_t>(m_up - 1) * h;
      detail::rmsnorm_f32_host(
          last_h, final_norm_.bf16(), out.last_hidden.data(), 1, h, arch_.rms_norm_eps);
    }
    return true;
  }

  void cpu_attention_shared_prefix(
      const Buffer* prefix_pool,
      const Buffer& tail_pool,
      const tq_kv::KvPageSoaLayout& layout,
      const float* Q,
      float* O,
      int32_t M,
      int32_t prefix_len,
      int32_t tail_local_start,
      int32_t sliding_window,
      int32_t prefix_ring_tokens) const {
    const int32_t n_q = arch_.num_attention_heads;
    const int32_t n_kv = layout.n_kv_heads;
    const int32_t rep = n_q / n_kv;
    const int32_t hd = layout.head_dim;
    const size_t page_bytes = layout.page_bytes();
    const uint8_t* pfx_base = (prefix_pool && prefix_len > 0) ? prefix_pool->u8() : nullptr;
    const uint8_t* tail_base = tail_pool.u8();

    std::vector<float> q_rot(static_cast<size_t>(hd));
    std::vector<float> k_tmp(static_cast<size_t>(hd));
    std::vector<float> v_tmp(static_cast<size_t>(hd));
    std::vector<float> acc(static_cast<size_t>(hd));

    auto dequant_kv_row = [&](const uint8_t* base, int32_t phys_pos, int32_t kh) {
      const int32_t page_idx = phys_pos / layout.page_tokens;
      const int32_t tok_in_page = phys_pos % layout.page_tokens;
      const uint8_t* page_ptr = base + static_cast<size_t>(page_idx) * page_bytes;
      const uint8_t* k_pay = page_ptr + layout.token_payload_offset(false, tok_in_page, kh);
      const uint8_t* v_pay = page_ptr + layout.token_payload_offset(true, tok_in_page, kh);
      if (layout.mode == tq_kv::VellumKvQuantMode::FP16) {
        for (int32_t d = 0; d < hd; ++d) {
          k_tmp[static_cast<size_t>(d)] =
              quant::f16_to_f32(quant::load_le16(k_pay + static_cast<size_t>(d) * 2u));
          v_tmp[static_cast<size_t>(d)] =
              quant::f16_to_f32(quant::load_le16(v_pay + static_cast<size_t>(d) * 2u));
        }
      } else if (layout.mode == tq_kv::VellumKvQuantMode::TQ8) {
        const auto* k_sc = reinterpret_cast<const uint16_t*>(
            page_ptr + layout.token_scale_offset(false, tok_in_page, kh));
        const auto* v_sc = reinterpret_cast<const uint16_t*>(
            page_ptr + layout.token_scale_offset(true, tok_in_page, kh));
        tq_kv::tq8_dequantize_n128_host(
            reinterpret_cast<const int8_t*>(k_pay), k_sc, hd, k_tmp.data());
        tq_kv::tq8_dequantize_n128_host(
            reinterpret_cast<const int8_t*>(v_pay), v_sc, hd, v_tmp.data());
      } else {
        const auto* k_sc = reinterpret_cast<const uint16_t*>(
            page_ptr + layout.token_scale_offset(false, tok_in_page, kh));
        const auto* v_sc = reinterpret_cast<const uint16_t*>(
            page_ptr + layout.token_scale_offset(true, tok_in_page, kh));
        tq_kv::tq4_dequantize_n128_host(k_pay, k_sc, hd, k_tmp.data());
        tq_kv::tq4_dequantize_n128_host(v_pay, v_sc, hd, v_tmp.data());
      }
    };

    for (int32_t m = 0; m < M; ++m) {
      const int32_t local_pos = tail_local_start + m;
      const int32_t q_pos = prefix_len + local_pos;
      const int32_t k_start =
          (sliding_window > 0 && q_pos >= sliding_window) ? (q_pos - sliding_window + 1) : 0;

      for (int32_t hq = 0; hq < n_q; ++hq) {
        const int32_t kh = hq / rep;
        const float* q_src = Q + (static_cast<size_t>(m) * n_q + hq) * hd;
        std::memcpy(q_rot.data(), q_src, static_cast<size_t>(hd) * sizeof(float));
        if (layout.mode != tq_kv::VellumKvQuantMode::FP16) {
          tq_kv::fwht_n128_host(q_rot.data(), hd, false);
        }

        std::fill(acc.begin(), acc.end(), 0.0f);
        float m_max = 0.0f;
        float l_sum = 0.0f;
        bool first_tok = true;

        auto accum_step = [&]() {
          double dot = 0.0;
          for (int32_t d = 0; d < hd; ++d) {
            dot += static_cast<double>(q_rot[static_cast<size_t>(d)]) *
                   static_cast<double>(k_tmp[static_cast<size_t>(d)]);
          }
          const float score = static_cast<float>(dot);
          if (first_tok) {
            first_tok = false;
            m_max = score;
            l_sum = 1.0f;
            for (int32_t d = 0; d < hd; ++d) acc[static_cast<size_t>(d)] = v_tmp[static_cast<size_t>(d)];
          } else {
            const float m_new = std::max(m_max, score);
            const float alpha = std::exp(m_max - m_new);
            const float p = std::exp(score - m_new);
            for (int32_t d = 0; d < hd; ++d) {
              acc[static_cast<size_t>(d)] =
                  acc[static_cast<size_t>(d)] * alpha + p * v_tmp[static_cast<size_t>(d)];
            }
            l_sum = l_sum * alpha + p;
            m_max = m_new;
          }
        };

        if (pfx_base) {
          for (int32_t k_pos = k_start; k_pos < prefix_len; ++k_pos) {
            const int32_t phys_pos =
                (prefix_ring_tokens > 0) ? (k_pos % prefix_ring_tokens) : k_pos;
            dequant_kv_row(pfx_base, phys_pos, kh);
            accum_step();
          }
        }
        const int32_t u_start = (k_start > prefix_len) ? (k_start - prefix_len) : 0;
        for (int32_t u = u_start; u <= local_pos; ++u) {
          dequant_kv_row(tail_base, u, kh);
          accum_step();
        }

        const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
        for (int32_t d = 0; d < hd; ++d) acc[static_cast<size_t>(d)] *= inv_l;
        if (layout.mode != tq_kv::VellumKvQuantMode::FP16) {
          tq_kv::fwht_n128_host(acc.data(), hd, true);
        }
        float* o_dst = O + (static_cast<size_t>(m) * n_q + hq) * hd;
        std::memcpy(o_dst, acc.data(), static_cast<size_t>(hd) * sizeof(float));
      }
    }
  }

  void cpu_run_layer_shared_prefix(
      SlotState& sl,
      std::vector<Buffer>& tail_slide_pools,
      std::vector<Buffer>& tail_full_pools,
      int32_t layer_idx,
      int32_t M,
      int32_t prefix_len,
      int32_t tail_local_start,
      int32_t ple_tok_offset) {
    const auto& lw = layers_[static_cast<size_t>(layer_idx)];
    const int32_t h = arch_.hidden_size;
    const int32_t n_q = arch_.num_attention_heads;
    const int32_t n_kv = arch_.kv_heads_for_layer(layer_idx);
    const int32_t hd = lw.head_dim;
    const int32_t ffn = arch_.mlp_dim_for_layer(layer_idx);
    const float eps = arch_.rms_norm_eps;
    const float* rope_cs = lw.is_full ? rope_full_buf_.f32() : rope_slide_buf_.f32();
    const auto& layout = lw.is_full ? full_page_layout_ : slide_page_layout_;
    const int32_t ring = lw.is_full ? 0 : slot_ring_tokens_;
    const int32_t swa = lw.is_full ? 0 : arch_.sliding_window;
    const int32_t abs_pos_start = prefix_len + tail_local_start;

    detail::rmsnorm_f32_host(sl.sc.h.f32(), lw.input_ln.bf16(), sl.sc.norm.f32_mut(), M, h, eps);
    cpu_linear(sl.sc.norm, lw.q_proj, sl.sc.q, M);
    detail::rmsnorm_f32_host(
        sl.sc.q.f32(), lw.q_norm.bf16(), sl.sc.q.f32_mut(), M * n_q, hd, eps);
    for (int32_t m = 0; m < M; ++m) {
      detail::apply_rope_split_half_host(
          sl.sc.q.f32_mut() + static_cast<size_t>(m) * n_q * hd,
          n_q, hd, rope_cs + static_cast<size_t>(abs_pos_start + m) * hd);
    }

    const int32_t prod_layer =
        (lw.is_kv_shared && !lw.has_kv_unshare) ? lw.producer_layer : layer_idx;
    const int32_t kv_idx = layer_to_kv_idx_[static_cast<size_t>(prod_layer)];
    const Buffer* pfx_pool = nullptr;
    if (prefix_len > 0) {
      pfx_pool = lw.is_full ? &sl.full_pools[static_cast<size_t>(kv_idx)]
                            : &sl.slide_pools[static_cast<size_t>(kv_idx)];
    }
    Buffer& tail_pool = lw.is_full ? tail_full_pools[static_cast<size_t>(kv_idx)]
                                   : tail_slide_pools[static_cast<size_t>(kv_idx)];

    if (!lw.is_kv_shared) {
      cpu_linear(sl.sc.norm, lw.k_proj, sl.sc.k, M);
      cpu_linear(sl.sc.norm, lw.k_eq_v ? lw.k_proj : lw.v_proj, sl.sc.v, M);
      if (kv_unshare_active_ && layer_idx == last_full_src_) {
        cpu_write_kv_unshare_upper(sl, tail_full_pools, M, abs_pos_start, tail_local_start);
      }
      detail::rmsnorm_f32_host(
          sl.sc.k.f32(), lw.k_norm.bf16(), sl.sc.k.f32_mut(), M * n_kv, hd, eps);
      for (int32_t m = 0; m < M; ++m) {
        detail::apply_rope_split_half_host(
            sl.sc.k.f32_mut() + static_cast<size_t>(m) * n_kv * hd,
            n_kv, hd, rope_cs + static_cast<size_t>(abs_pos_start + m) * hd);
      }
      detail::rmsnorm_f32_host(
          sl.sc.v.f32(), nullptr, sl.sc.v.f32_mut(), M * n_kv, hd, eps);
      cpu_kv_write(tail_pool, layout, sl.sc.k.f32(), sl.sc.v.f32(), M, tail_local_start, 0);
    }

    cpu_attention_shared_prefix(
        pfx_pool, tail_pool, layout, sl.sc.q.f32(), sl.sc.attn.f32_mut(),
        M, prefix_len, tail_local_start, swa, ring);
    cpu_linear(sl.sc.attn, lw.o_proj, sl.sc.proj, M);
    detail::rmsnorm_f32_host(
        sl.sc.proj.f32(), lw.post_attn_ln.bf16(), sl.sc.proj.f32_mut(), M, h, eps);
    for (size_t k = 0; k < static_cast<size_t>(M) * h; ++k) {
      sl.sc.h.f32_mut()[k] += sl.sc.proj.f32()[k];
    }

    detail::rmsnorm_f32_host(sl.sc.h.f32(), lw.pre_ffn_ln.bf16(), sl.sc.norm.f32_mut(), M, h, eps);
    cpu_linear(sl.sc.norm, lw.gate_proj, sl.sc.gate, M);
    cpu_linear(sl.sc.norm, lw.up_proj, sl.sc.up, M);
    for (size_t k = 0; k < static_cast<size_t>(M) * ffn; ++k) {
      sl.sc.gate.f32_mut()[k] =
          detail::gelu_pytorch_tanh_f32(sl.sc.gate.f32()[k]) * sl.sc.up.f32()[k];
    }
    cpu_linear(sl.sc.gate, lw.down_proj, sl.sc.proj, M);
    detail::rmsnorm_f32_host(
        sl.sc.proj.f32(), lw.post_ffn_ln.bf16(), sl.sc.proj.f32_mut(), M, h, eps);
    for (size_t k = 0; k < static_cast<size_t>(M) * h; ++k) {
      sl.sc.h.f32_mut()[k] += sl.sc.proj.f32()[k];
    }

    if (arch_.ple_dim > 0) {
      const int32_t ple_d = arch_.ple_dim;
      const int32_t n_l = arch_.num_hidden_layers;
      cpu_linear(sl.sc.h, lw.ple_gate, sl.sc.ple_gate, M);
      const float* ple_all = sl.sc.ple_all.f32();
      float* pg = sl.sc.ple_gate.f32_mut();
      for (int32_t m = 0; m < M; ++m) {
        const float* p_row =
            ple_all + (static_cast<size_t>(ple_tok_offset + m) * n_l + layer_idx) * ple_d;
        for (int32_t d = 0; d < ple_d; ++d) {
          pg[static_cast<size_t>(m) * ple_d + d] =
              detail::gelu_pytorch_tanh_f32(pg[static_cast<size_t>(m) * ple_d + d]) * p_row[d];
        }
      }
      cpu_linear(sl.sc.ple_gate, lw.ple_proj, sl.sc.proj, M);
      detail::rmsnorm_f32_host(
          sl.sc.proj.f32(), lw.post_ple_ln.bf16(), sl.sc.proj.f32_mut(), M, h, eps);
      for (size_t k = 0; k < static_cast<size_t>(M) * h; ++k) {
        sl.sc.h.f32_mut()[k] += sl.sc.proj.f32()[k];
      }
    }

    if (lw.layer_scalar != 1.0f) {
      for (size_t k = 0; k < static_cast<size_t>(M) * h; ++k) {
        sl.sc.h.f32_mut()[k] *= lw.layer_scalar;
      }
    }
  }

  bool eval_shared_prefix_tails_batch_cpu(
      int32_t slot,
      const Gemma4TailItem* tails,
      size_t n_tails,
      int32_t loop_passes,
      bool compute_logits,
      bool compute_choice,
      std::vector<Gemma4ForwardResult>& out_results,
      std::string& err,
      const bool* cancel_flag,
      const std::function<bool()>& cancel_cb) {
    auto& sl = slots_[static_cast<size_t>(slot)];
    std::lock_guard<std::mutex> slot_lk(sl.mu);
    const int32_t prefix_len = sl.seq_len;
    const int32_t h = arch_.hidden_size;
    const int32_t n_l = arch_.num_hidden_layers;
    const int32_t first_shared = arch_.first_kv_shared_layer();
    const size_t chunk_max = static_cast<size_t>(opts_.prefill_chunk_size);

    size_t max_tail_len = 1u;
    for (size_t q = 0; q < n_tails; ++q) max_tail_len = std::max(max_tail_len, tails[q].n_tokens);
    const size_t n_pages =
        (max_tail_len + static_cast<size_t>(kGemma4KvPageTokens) - 1u) /
        static_cast<size_t>(kGemma4KvPageTokens);

    std::vector<Buffer> tail_slide_pools(sliding_producers_.size());
    std::vector<Buffer> tail_full_pools(full_producers_.size());
    for (auto& b : tail_slide_pools) {
      b.n_bytes = n_pages * slide_page_layout_.page_bytes();
      b.host_vec.assign(b.n_bytes, 0u);
    }
    for (auto& b : tail_full_pools) {
      b.n_bytes = n_pages * full_page_layout_.page_bytes();
      b.host_vec.assign(b.n_bytes, 0u);
    }

    for (size_t q = 0; q < n_tails; ++q) {
      const auto& t = tails[q];
      std::vector<const float*> mm_ptr(t.n_tokens, nullptr);
      for (size_t s = 0; s < t.n_media_spans; ++s) {
        const auto& sp = t.media_spans[s];
        for (size_t k = 0; k < sp.length; ++k) {
          mm_ptr[sp.start_pos + k] = sp.embeddings + k * static_cast<size_t>(h);
        }
      }

      size_t offset = 0u;
      while (offset < t.n_tokens) {
        if ((cancel_flag && *cancel_flag) || (cancel_cb && cancel_cb())) {
          err = "Gemma4Engine: cancelled during CPU tail batch";
          return false;
        }
        const size_t cur_m = std::min(chunk_max, t.n_tokens - offset);
        const bool is_last = (offset + cur_m == t.n_tokens);
        const int32_t M = static_cast<int32_t>(cur_m);

        if (!gather_chunk_inputs(sl, t.token_ids + offset, mm_ptr.data() + offset, M, err)) {
          return false;
        }
        if (arch_.ple_dim > 0) {
          const int32_t ple_d = arch_.ple_dim;
          const float inv_sqrt_h = 1.0f / std::sqrt(static_cast<float>(h));
          const float inv_sqrt_2 = 1.0f / std::sqrt(2.0f);
          detail::matmul_bf16_host(sl.sc.h.f32(), ple_model_proj_.bf16(), sl.sc.ple_ctx.f32_mut(),
                                   M, n_l * ple_d, h, opts_.cpu_threads);
          detail::rmsnorm_f32_host(sl.sc.ple_ctx.f32(), ple_proj_norm_.bf16(),
                                   sl.sc.ple_ctx.f32_mut(), M * n_l, ple_d, arch_.rms_norm_eps,
                                   inv_sqrt_h);
          const float* cp = sl.sc.ple_ctx.f32();
          const float* tp = sl.sc.ple_tok.f32();
          float* op = sl.sc.ple_all.f32_mut();
          const size_t n_tot = static_cast<size_t>(M) * n_l * ple_d;
          for (size_t k = 0; k < n_tot; ++k) op[k] = (cp[k] + tp[k]) * inv_sqrt_2;
        }

        auto tok_at = [&](int32_t ap) -> uint32_t {
          if (ap < 0) return 0u;
          if (ap < prefix_len) {
            return (static_cast<size_t>(ap) < sl.token_history.size())
                       ? sl.token_history[static_cast<size_t>(ap)]
                       : 0u;
          }
          const size_t li = static_cast<size_t>(ap - prefix_len);
          return (li < t.n_tokens) ? t.token_ids[li] : 0u;
        };

        for (int32_t i = 0; i < first_shared; ++i) {
          const auto& eg = layers_[static_cast<size_t>(i)].engram;
          if (eg.active) {
            if (eg.version == 3) {
              if (!apply_engram_v3_range_host(
                      sl.sc.h.f32_mut(), prefix_len + static_cast<int32_t>(offset), M, tok_at, eg,
                      h, arch_.rms_norm_eps, 0, err)) {
                return false;
              }
            } else {
              std::vector<EngramTriple> triples(static_cast<size_t>(M));
              for (int32_t m = 0; m < M; ++m) {
                const int32_t p = prefix_len + static_cast<int32_t>(offset) + m;
                triples[static_cast<size_t>(m)] = make_engram_triple_at(p, tok_at);
              }
              if (!apply_engram_triples_host(sl.sc.h.f32_mut(), triples.data(), M, eg, h,
                                             arch_.rms_norm_eps, err)) {
                return false;
              }
            }
          }
          cpu_run_layer_shared_prefix(sl, tail_slide_pools, tail_full_pools, i, M, prefix_len,
                                      static_cast<int32_t>(offset), 0);
        }

        if (is_last) {
          if (M > 1) {
            std::memmove(sl.sc.h.f32_mut(),
                         sl.sc.h.f32() + static_cast<size_t>(M - 1) * h,
                         static_cast<size_t>(h) * sizeof(float));
          }
          const int32_t local_up = static_cast<int32_t>(offset) + (M - 1);
          const int32_t ple_off = M - 1;
          auto apply_cpu_upper_engram = [&](int32_t layer_i, int32_t loop_step) -> bool {
            const auto& eg = layers_[static_cast<size_t>(layer_i)].engram;
            if (!eg.active) return true;
            const int32_t p = prefix_len + local_up;
            if (eg.version == 3) {
              return apply_engram_v3_range_host(
                  sl.sc.h.f32_mut(), p, 1, tok_at, eg, h, arch_.rms_norm_eps, loop_step, err);
            }
            const EngramTriple tr = make_engram_triple_at(p, tok_at);
            return apply_engram_triples_host(sl.sc.h.f32_mut(), &tr, 1, eg, h,
                                             arch_.rms_norm_eps, err);
          };
          if (loop_passes <= 1) {
            for (int32_t i = first_shared; i < n_l; ++i) {
              if (!apply_cpu_upper_engram(i, 0)) return false;
              cpu_run_layer_shared_prefix(sl, tail_slide_pools, tail_full_pools, i, 1, prefix_len,
                                          local_up, ple_off);
            }
          } else {
            const int32_t loop_s = arch_.upper_loop.start_layer;
            const int32_t loop_e = arch_.upper_loop.end_layer;
            for (int32_t i = first_shared; i < loop_s; ++i) {
              if (!apply_cpu_upper_engram(i, 0)) return false;
              cpu_run_layer_shared_prefix(sl, tail_slide_pools, tail_full_pools, i, 1, prefix_len,
                                          local_up, ple_off);
            }
            std::memcpy(sl.sc.loop_base.f32_mut(), sl.sc.h.f32(),
                        static_cast<size_t>(h) * sizeof(float));
            for (int32_t pass = 0; pass < loop_passes; ++pass) {
              if (pass > 0) {
                const float* hb = sl.sc.loop_base.f32();
                const float* hp = sl.sc.h.f32();
                float* hi = sl.sc.loop_in.f32_mut();
                if (upper_loop_g_res_len_ > 0) {
                  const float* gr = upper_loop_g_res_.f32();
                  for (int32_t d = 0; d < h; ++d) {
                    const float g = (upper_loop_g_res_len_ == 1) ? gr[0] : gr[d];
                    hi[d] = hb[d] + std::tanh(g) * (hp[d] - hb[d]);
                  }
                } else {
                  double sb = 0.0, sp = 0.0;
                  for (int32_t d = 0; d < h; ++d) {
                    sb += static_cast<double>(hb[d]) * hb[d];
                    sp += static_cast<double>(hp[d]) * hp[d];
                  }
                  const float rms_b = static_cast<float>(std::sqrt(sb / h));
                  const float rms_p = std::max(static_cast<float>(std::sqrt(sp / h)), 1e-6f);
                  const float ratio = rms_b / rms_p;
                  const float alpha = arch_.upper_loop.damping_alpha;
                  for (int32_t d = 0; d < h; ++d) {
                    hi[d] = (1.0f - alpha) * hb[d] + alpha * (hp[d] * ratio);
                  }
                }
                std::memcpy(sl.sc.h.f32_mut(), hi, static_cast<size_t>(h) * sizeof(float));
              }
              for (int32_t i = loop_s; i < loop_e; ++i) {
                if (!apply_cpu_upper_engram(i, pass)) return false;
                cpu_run_layer_shared_prefix(sl, tail_slide_pools, tail_full_pools, i, 1, prefix_len,
                                            local_up, ple_off);
              }
            }
            for (int32_t i = loop_e; i < n_l; ++i) {
              if (!apply_cpu_upper_engram(i, 0)) return false;
              cpu_run_layer_shared_prefix(sl, tail_slide_pools, tail_full_pools, i, 1, prefix_len,
                                          local_up, ple_off);
            }
          }

          auto& out = out_results[q];
          out.last_hidden.resize(static_cast<size_t>(h));
          detail::rmsnorm_f32_host(sl.sc.h.f32(), final_norm_.bf16(), out.last_hidden.data(),
                                   1, h, arch_.rms_norm_eps);
          out.loop_passes_used = loop_passes;
          if (compute_choice) {
            if (!score_choice_letters(out.last_hidden.data(), out.choice_logits, out.choice_tau,
                                      err)) {
              return false;
            }
          }
          if (compute_logits) {
            if (!compute_tiled_lm_head(out.last_hidden.data(), out.logits, out.argmax_token, err)) {
              return false;
            }
          }
        }
        offset += cur_m;
      }
    }
    return true;
  }

  // -------------------------------------------------------------------------
  // Apple Metal MSL 3.1 Implementation
  // -------------------------------------------------------------------------
#if defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL
  struct MetalKernels {
    const catalyst_metal::MetalKernelInfo* matmul_q8 = nullptr;
    const catalyst_metal::MetalKernelInfo* matmul_bf16 = nullptr;
    const catalyst_metal::MetalKernelInfo* rmsnorm = nullptr;
    const catalyst_metal::MetalKernelInfo* head_norm_rope = nullptr;
    const catalyst_metal::MetalKernelInfo* kv_write = nullptr;
    const catalyst_metal::MetalKernelInfo* attn = nullptr;
    const catalyst_metal::MetalKernelInfo* geglu = nullptr;
    const catalyst_metal::MetalKernelInfo* ple_combine = nullptr;
    const catalyst_metal::MetalKernelInfo* ple_gate_mul = nullptr;
    const catalyst_metal::MetalKernelInfo* add_scale = nullptr;
    const catalyst_metal::MetalKernelInfo* softcap = nullptr;
    const catalyst_metal::MetalKernelInfo* damped_fb = nullptr;
    const catalyst_metal::MetalKernelInfo* copy_f32 = nullptr;
  } mk_;

  bool resolve_metal_kernels(const catalyst_metal::MetalModule& mod, std::string& err) {
    return mod.resolve("k_metal_g4_matmul_q8_0", mk_.matmul_q8, err) &&
           mod.resolve("k_metal_g4_matmul_bf16", mk_.matmul_bf16, err) &&
           mod.resolve("k_metal_g4_rmsnorm_f32", mk_.rmsnorm, err) &&
           mod.resolve("k_metal_g4_head_rmsnorm_rope_f32", mk_.head_norm_rope, err) &&
           mod.resolve("k_metal_g4_kv_write", mk_.kv_write, err) &&
           mod.resolve("k_metal_g4_attn_f32", mk_.attn, err) &&
           mod.resolve("k_metal_g4_geglu_f32", mk_.geglu, err) &&
           mod.resolve("k_metal_g4_ple_combine_f32", mk_.ple_combine, err) &&
           mod.resolve("k_metal_g4_ple_gate_mul_f32", mk_.ple_gate_mul, err) &&
           mod.resolve("k_metal_g4_add_scale_f32", mk_.add_scale, err) &&
           mod.resolve("k_metal_g4_softcap_f32", mk_.softcap, err) &&
           mod.resolve("k_metal_g4_damped_feedback_f32", mk_.damped_fb, err) &&
           mod.resolve("k_metal_copy_f32", mk_.copy_f32, err);
  }

  bool metal_linear(
      catalyst_metal::MetalBurstBuilder& bb,
      const void* x_dev,
      const WeightMat& w,
      void* y_dev,
      int32_t M,
      std::string& err) const {
    const uint32_t gy = static_cast<uint32_t>((M + 3) / 4);
    const catalyst_metal::MetalKernelInfo* k = w.is_q8 ? mk_.matmul_q8 : mk_.matmul_bf16;
    return bb.push_args(
        *k,
        static_cast<uint32_t>(w.out_dim),
        gy,
        1u,
        128u,
        1u,
        1u,
        true,
        err,
        x_dev,
        w.buf.dev_ptr(),
        y_dev,
        M,
        w.out_dim,
        w.in_dim);
  }

  bool metal_push_layer(
      catalyst_metal::MetalBurstBuilder& bb,
      SlotState& sl,
      int32_t layer_idx,
      int32_t M,
      int32_t pos_start,
      int32_t ple_tok_offset,
      std::string& err,
      int32_t loop_step = 0) const {
    const auto& lw = layers_[static_cast<size_t>(layer_idx)];
    const int32_t h = arch_.hidden_size;
    const int32_t n_q = arch_.num_attention_heads;
    const int32_t n_kv = arch_.kv_heads_for_layer(layer_idx);
    const int32_t hd = lw.head_dim;
    const int32_t ffn = arch_.mlp_dim_for_layer(layer_idx);
    const float eps = arch_.rms_norm_eps;
    const void* rope_cs = lw.is_full ? rope_full_buf_.dev_ptr() : rope_slide_buf_.dev_ptr();
    const auto& layout = lw.is_full ? full_page_layout_ : slide_page_layout_;
    const int32_t ring = lw.is_full ? 0 : slot_ring_tokens_;
    const int32_t swa = lw.is_full ? 0 : arch_.sliding_window;
    const uint32_t um = static_cast<uint32_t>(M);
    const uint64_t mh_elems = static_cast<uint64_t>(M) * static_cast<uint64_t>(h);
    const uint32_t mh_groups = static_cast<uint32_t>((mh_elems + 255u) / 256u);

    if (lw.engram.active) {
      if (!bb.submit_and_wait(err)) return false;
      if (!apply_slot_engram_host(
              sl.sc.h.f32_mut(), sl.token_history, pos_start, M, lw.engram, h, eps, loop_step, err)) {
        return false;
      }
      if (!bb.begin(err)) return false;
    }

    // 1. Self-attention
    if (!bb.push_args(*mk_.rmsnorm, um, 1u, 1u, 256u, 1u, 1u, true, err,
                      sl.sc.h.dev_ptr(), lw.input_ln.dev_ptr(), sl.sc.norm.dev_ptr(),
                      M, h, eps, 1.0f)) {
      return false;
    }
    if (!metal_linear(bb, sl.sc.norm.dev_ptr(), lw.q_proj, sl.sc.q.dev_ptr(), M, err)) {
      return false;
    }
    if (!bb.push_args(*mk_.head_norm_rope, static_cast<uint32_t>(n_q), um, 1u, 256u, 1u, 1u, true,
                      err, sl.sc.q.dev_ptr(), lw.q_norm.dev_ptr(), rope_cs,
                      sl.sc.q.dev_ptr(), M, n_q, hd, pos_start, eps, int32_t(1))) {
      return false;
    }

    const int32_t prod_layer =
        (lw.is_kv_shared && !lw.has_kv_unshare) ? lw.producer_layer : layer_idx;
    const int32_t kv_idx = layer_to_kv_idx_[static_cast<size_t>(prod_layer)];
    const Buffer& kv_pool = lw.is_full ? sl.full_pools[static_cast<size_t>(kv_idx)]
                                       : sl.slide_pools[static_cast<size_t>(kv_idx)];

    if (!lw.is_kv_shared) {
      if (!metal_linear(bb, sl.sc.norm.dev_ptr(), lw.k_proj, sl.sc.k.dev_ptr(), M, err)) {
        return false;
      }
      if (!bb.push_args(*mk_.head_norm_rope, static_cast<uint32_t>(n_kv), um, 1u, 256u, 1u, 1u,
                        true, err, sl.sc.k.dev_ptr(), lw.k_norm.dev_ptr(), rope_cs,
                        sl.sc.k.dev_ptr(), M, n_kv, hd, pos_start, eps, int32_t(1))) {
        return false;
      }
      if (!metal_linear(bb, sl.sc.norm.dev_ptr(), lw.v_proj, sl.sc.v.dev_ptr(), M, err)) {
        return false;
      }
      if (!bb.push_args(*mk_.head_norm_rope, static_cast<uint32_t>(n_kv), um, 1u, 256u, 1u, 1u,
                        true, err, sl.sc.v.dev_ptr(), nullptr, rope_cs,
                        sl.sc.v.dev_ptr(), M, n_kv, hd, pos_start, eps, int32_t(0))) {
        return false;
      }
      const int32_t n_blocks = hd / 128;
      if (!bb.push_args(*mk_.kv_write, static_cast<uint32_t>(n_blocks * n_kv), um, 1u, 32u, 1u, 1u,
                        true, err, sl.sc.k.dev_ptr(), sl.sc.v.dev_ptr(), kv_pool.dev_ptr(),
                        M, n_kv, hd, pos_start, ring, layout.page_tokens,
                        static_cast<int32_t>(layout.mode),
                        static_cast<uint64_t>(layout.page_bytes()),
                        static_cast<uint64_t>(layout.half_stride_bytes()),
                        static_cast<uint64_t>(layout.half_payload_bytes()))) {
        return false;
      }
    }

    const uint32_t attn_bx = static_cast<uint32_t>(32 * (hd / 128));
    if (!bb.push_args(*mk_.attn, static_cast<uint32_t>(n_q), um, 1u, attn_bx, 1u, 1u, true, err,
                      sl.sc.q.dev_ptr(), kv_pool.dev_ptr(), sl.sc.attn.dev_ptr(),
                      M, n_q, n_kv, hd, pos_start, swa, ring, layout.page_tokens,
                      static_cast<int32_t>(layout.mode),
                      static_cast<uint64_t>(layout.page_bytes()),
                      static_cast<uint64_t>(layout.half_stride_bytes()),
                      static_cast<uint64_t>(layout.half_payload_bytes()))) {
      return false;
    }

    if (!metal_linear(bb, sl.sc.attn.dev_ptr(), lw.o_proj, sl.sc.proj.dev_ptr(), M, err)) {
      return false;
    }
    if (!bb.push_args(*mk_.rmsnorm, um, 1u, 1u, 256u, 1u, 1u, true, err,
                      sl.sc.proj.dev_ptr(), lw.post_attn_ln.dev_ptr(), sl.sc.proj.dev_ptr(),
                      M, h, eps, 1.0f)) {
      return false;
    }
    if (!bb.push_args(*mk_.add_scale, mh_groups, 1u, 1u, 256u, 1u, 1u, true, err,
                      sl.sc.h.dev_ptr(), sl.sc.proj.dev_ptr(), mh_elems, 1.0f)) {
      return false;
    }

    // 2. GeGLU MLP
    if (!bb.push_args(*mk_.rmsnorm, um, 1u, 1u, 256u, 1u, 1u, true, err,
                      sl.sc.h.dev_ptr(), lw.pre_ffn_ln.dev_ptr(), sl.sc.norm.dev_ptr(),
                      M, h, eps, 1.0f)) {
      return false;
    }
    if (!metal_linear(bb, sl.sc.norm.dev_ptr(), lw.gate_proj, sl.sc.gate.dev_ptr(), M, err)) {
      return false;
    }
    if (!metal_linear(bb, sl.sc.norm.dev_ptr(), lw.up_proj, sl.sc.up.dev_ptr(), M, err)) {
      return false;
    }
    const uint64_t ffn_elems = static_cast<uint64_t>(M) * static_cast<uint64_t>(ffn);
    const uint32_t ffn_groups = static_cast<uint32_t>((ffn_elems + 255u) / 256u);
    if (!bb.push_args(*mk_.geglu, ffn_groups, 1u, 1u, 256u, 1u, 1u, true, err,
                      sl.sc.gate.dev_ptr(), sl.sc.up.dev_ptr(), sl.sc.gate.dev_ptr(),
                      ffn_elems)) {
      return false;
    }
    if (!metal_linear(bb, sl.sc.gate.dev_ptr(), lw.down_proj, sl.sc.proj.dev_ptr(), M, err)) {
      return false;
    }
    if (!bb.push_args(*mk_.rmsnorm, um, 1u, 1u, 256u, 1u, 1u, true, err,
                      sl.sc.proj.dev_ptr(), lw.post_ffn_ln.dev_ptr(), sl.sc.proj.dev_ptr(),
                      M, h, eps, 1.0f)) {
      return false;
    }
    if (!bb.push_args(*mk_.add_scale, mh_groups, 1u, 1u, 256u, 1u, 1u, true, err,
                      sl.sc.h.dev_ptr(), sl.sc.proj.dev_ptr(), mh_elems, 1.0f)) {
      return false;
    }

    // 3. PLE residual
    if (arch_.ple_dim > 0) {
      const int32_t ple_d = arch_.ple_dim;
      if (!metal_linear(bb, sl.sc.h.dev_ptr(), lw.ple_gate, sl.sc.ple_gate.dev_ptr(), M, err)) {
        return false;
      }
      const void* ple_ptr = reinterpret_cast<const void*>(
          reinterpret_cast<uintptr_t>(sl.sc.ple_all.dev_ptr()) +
          static_cast<size_t>(ple_tok_offset) * static_cast<size_t>(arch_.num_hidden_layers) *
              static_cast<size_t>(ple_d) * sizeof(float));
      const uint32_t pg_gx = static_cast<uint32_t>((ple_d + 255) / 256);
      if (!bb.push_args(*mk_.ple_gate_mul, pg_gx, um, 1u, 256u, 1u, 1u, true, err,
                        sl.sc.ple_gate.dev_ptr(), ple_ptr, sl.sc.ple_gate.dev_ptr(),
                        M, arch_.num_hidden_layers, layer_idx, ple_d)) {
        return false;
      }
      if (!metal_linear(bb, sl.sc.ple_gate.dev_ptr(), lw.ple_proj, sl.sc.proj.dev_ptr(), M, err)) {
        return false;
      }
      if (!bb.push_args(*mk_.rmsnorm, um, 1u, 1u, 256u, 1u, 1u, true, err,
                        sl.sc.proj.dev_ptr(), lw.post_ple_ln.dev_ptr(), sl.sc.proj.dev_ptr(),
                        M, h, eps, 1.0f)) {
        return false;
      }
      if (!bb.push_args(*mk_.add_scale, mh_groups, 1u, 1u, 256u, 1u, 1u, true, err,
                        sl.sc.h.dev_ptr(), sl.sc.proj.dev_ptr(), mh_elems, 1.0f)) {
        return false;
      }
    }

    // 4. Layer scalar
    if (lw.layer_scalar != 1.0f) {
      if (!bb.push_args(*mk_.add_scale, mh_groups, 1u, 1u, 256u, 1u, 1u, true, err,
                        sl.sc.h.dev_ptr(), nullptr, mh_elems, lw.layer_scalar)) {
        return false;
      }
    }
    return true;
  }

  bool run_subchunk_metal(
      SlotState& sl,
      int32_t M,
      int32_t pos_start,
      bool is_last_chunk,
      int32_t loop_passes,
      Gemma4ForwardResult& out,
      std::string& err,
      double* l14_sum_acc = nullptr,
      size_t l14_rel_start = 0u,
      size_t l14_rel_end = 0u) {
    const int32_t h = arch_.hidden_size;
    const int32_t n_l = arch_.num_hidden_layers;
    const int32_t first_shared = arch_.first_kv_shared_layer();

    catalyst_metal::MetalBurstBuilder bb(*metal_dev_);
    if (!bb.begin(err)) return false;

    if (arch_.ple_dim > 0) {
      const int32_t ple_d = arch_.ple_dim;
      const float inv_sqrt_h = 1.0f / std::sqrt(static_cast<float>(h));
      const float inv_sqrt_2 = 1.0f / std::sqrt(2.0f);
      const uint32_t gy = static_cast<uint32_t>((M + 3) / 4);
      if (!bb.push_args(*mk_.matmul_bf16, static_cast<uint32_t>(n_l * ple_d), gy, 1u,
                        128u, 1u, 1u, true, err, sl.sc.h.dev_ptr(),
                        ple_model_proj_.dev_ptr(), sl.sc.ple_ctx.dev_ptr(),
                        M, n_l * ple_d, h)) {
        return false;
      }
      if (!bb.push_args(*mk_.ple_combine, static_cast<uint32_t>(n_l), static_cast<uint32_t>(M),
                        1u, 256u, 1u, 1u, true, err, sl.sc.ple_ctx.dev_ptr(),
                        sl.sc.ple_tok.dev_ptr(), ple_proj_norm_.dev_ptr(),
                        sl.sc.ple_all.dev_ptr(), M, n_l, ple_d, inv_sqrt_h, inv_sqrt_2,
                        arch_.rms_norm_eps)) {
        return false;
      }
    }

    for (int32_t i = 0; i < first_shared; ++i) {
      if (!metal_push_layer(bb, sl, i, M, pos_start, 0, err)) return false;
    }
    if (l14_sum_acc != nullptr) {
      if (!bb.submit_and_wait(err)) return false;
      accumulate_l14_rows_range(sl.sc.h.f32(), M, h, l14_rel_start, l14_rel_end, l14_sum_acc);
      if (!is_last_chunk && !opts_.run_all_upper_tokens) {
        return true;
      }
      if (!bb.begin(err)) return false;
    }

    if (!is_last_chunk && !opts_.run_all_upper_tokens) {
      return bb.submit_and_wait(err);
    }

    int32_t m_up = M;
    int32_t pos_up = pos_start;
    int32_t ple_off = 0;
    if (!opts_.run_all_upper_tokens && M > 1) {
      const void* last_ptr = reinterpret_cast<const void*>(
          reinterpret_cast<uintptr_t>(sl.sc.h.dev_ptr()) +
          static_cast<size_t>(M - 1) * static_cast<size_t>(h) * sizeof(float));
      const uint64_t nh = static_cast<uint64_t>(h);
      const uint32_t gx = static_cast<uint32_t>(((nh / 4u) + 255u) / 256u);
      if (!bb.push_args(*mk_.copy_f32, gx, 1u, 1u, 256u, 1u, 1u, true, err,
                        last_ptr, sl.sc.h.dev_ptr(), nh)) {
        return false;
      }
      m_up = 1;
      pos_up = pos_start + (M - 1);
      ple_off = M - 1;
    }

    if (loop_passes > 1 && m_up != 1) {
      err = "Gemma4Engine: multi-pass upper_loop requires m_up == 1";
      return false;
    }
    if (loop_passes <= 1) {
      for (int32_t i = first_shared; i < n_l; ++i) {
        if (!metal_push_layer(bb, sl, i, m_up, pos_up, ple_off, err)) return false;
      }
    } else {
      const int32_t loop_s = arch_.upper_loop.start_layer;
      const int32_t loop_e = arch_.upper_loop.end_layer;
      for (int32_t i = first_shared; i < loop_s; ++i) {
        if (!metal_push_layer(bb, sl, i, 1, pos_up, ple_off, err)) return false;
      }
      const uint64_t nh = static_cast<uint64_t>(h);
      const uint32_t gx_copy = static_cast<uint32_t>(((nh / 4u) + 255u) / 256u);
      if (!bb.push_args(*mk_.copy_f32, gx_copy, 1u, 1u, 256u, 1u, 1u, true, err,
                        sl.sc.h.dev_ptr(), sl.sc.loop_base.dev_ptr(), nh)) {
        return false;
      }
      for (int32_t pass = 0; pass < loop_passes; ++pass) {
        if (pass > 0) {
          const void* gres_ptr = (upper_loop_g_res_len_ > 0) ? upper_loop_g_res_.dev_ptr() : nullptr;
          if (!bb.push_args(*mk_.damped_fb, 1u, 1u, 1u, 256u, 1u, 1u, true, err,
                            sl.sc.loop_base.dev_ptr(), sl.sc.h.dev_ptr(), gres_ptr,
                            sl.sc.loop_in.dev_ptr(), h, upper_loop_g_res_len_,
                            arch_.upper_loop.damping_alpha)) {
            return false;
          }
          if (!bb.push_args(*mk_.copy_f32, gx_copy, 1u, 1u, 256u, 1u, 1u, true, err,
                            sl.sc.loop_in.dev_ptr(), sl.sc.h.dev_ptr(), nh)) {
            return false;
          }
        }
        for (int32_t i = loop_s; i < loop_e; ++i) {
          if (!metal_push_layer(bb, sl, i, 1, pos_up, ple_off, err, pass)) return false;
        }
      }
      for (int32_t i = loop_e; i < n_l; ++i) {
        if (!metal_push_layer(bb, sl, i, 1, pos_up, ple_off, err)) return false;
      }
    }

    if (is_last_chunk) {
      const void* last_ptr = reinterpret_cast<const void*>(
          reinterpret_cast<uintptr_t>(sl.sc.h.dev_ptr()) +
          static_cast<size_t>(m_up - 1) * static_cast<size_t>(h) * sizeof(float));
      if (!bb.push_args(*mk_.rmsnorm, 1u, 1u, 1u, 256u, 1u, 1u, true, err,
                        last_ptr, final_norm_.dev_ptr(), sl.sc.proj.dev_ptr(),
                        1, h, arch_.rms_norm_eps, 1.0f)) {
        return false;
      }
    }

    if (!bb.submit_and_wait(err)) return false;
    if (is_last_chunk) {
      out.last_hidden.resize(static_cast<size_t>(h));
      std::memcpy(out.last_hidden.data(), sl.sc.proj.f32(), static_cast<size_t>(h) * sizeof(float));
    }
    return true;
  }
#endif

  // -------------------------------------------------------------------------
  // Vulkan Compute Implementation (RDNA4 / Cross-Vendor GPU)
  // -------------------------------------------------------------------------
#if ANNUL_HAS_GEMMA4_GPU_RT
  bool vk_linear(
      const kps::keel::gemma4_vulkan::VulkanBuffer& x,
      const WeightMat& w,
      const kps::keel::gemma4_vulkan::VulkanBuffer& y,
      int32_t M,
      std::string& err,
      bool same_input = false) const {
    if (w.is_q8) {
      return gpu_rt_->dispatch_gemv_q8(
          w.buf.vk_buf, x, nullptr, y, static_cast<uint32_t>(w.out_dim),
          static_cast<uint32_t>(w.in_dim), static_cast<uint32_t>(M),
          static_cast<uint32_t>(w.out_dim), err);
    }
    return gpu_rt_->dispatch_gemm(
        w.buf.vk_buf, x, nullptr, y, static_cast<uint32_t>(w.out_dim),
        static_cast<uint32_t>(w.in_dim), static_cast<uint32_t>(M),
        w.is_tiled ? kps::keel::gemma4_vulkan::GemmDtype::F16Tiles
        : w.is_f16 ? kps::keel::gemma4_vulkan::GemmDtype::F16
                   : kps::keel::gemma4_vulkan::GemmDtype::BF16,
        static_cast<uint32_t>(w.out_dim), err, same_input);
  }

  [[nodiscard]] kps::keel::gemma4_vulkan::GemmDtype ple_model_proj_dtype() const noexcept {
    using kps::keel::gemma4_vulkan::GemmDtype;
    return ple_model_proj_is_tiled_ ? GemmDtype::F16Tiles
           : ple_model_proj_is_f16_ ? GemmDtype::F16
                                    : GemmDtype::BF16;
  }

  bool vk_ensure_batch(bool& in_batch, uint32_t& batch_ops, uint32_t needed, std::string& err) const {
    const uint32_t limit =
        gpu_rt_.is_vulkan() ? (arch_.hidden_size > 3072 ? 120u : 3500u) : 8192u;
    if (in_batch && batch_ops + needed > limit) {
      if (!gpu_rt_->end_and_submit(err)) return false;
      in_batch = false;
      batch_ops = 0u;
    }
    if (!in_batch) {
      if (!gpu_rt_->begin_batch(err)) return false;
      in_batch = true;
      batch_ops = 0u;
    }
    batch_ops += needed;
    return true;
  }

  bool vk_write_kv_unshare_upper(
      const kps::keel::gemma4_vulkan::VulkanBuffer& x_ln_buf,
      const kps::keel::gemma4_vulkan::VulkanBuffer& k_raw_buf,
      const kps::keel::gemma4_vulkan::VulkanBuffer& v_raw_buf,
      const kps::keel::gemma4_vulkan::VulkanBuffer& mid_buf,
      const kps::keel::gemma4_vulkan::VulkanBuffer& tmp_buf,
      const kps::keel::gemma4_vulkan::VulkanBuffer& k_norm_buf,
      const kps::keel::gemma4_vulkan::VulkanBuffer& v_norm_buf,
      const kps::keel::gemma4_vulkan::VulkanBuffer& pos_buf,
      const std::function<const kps::keel::gemma4_vulkan::VulkanBuffer&(int32_t)>& get_dst_k,
      const std::function<const kps::keel::gemma4_vulkan::VulkanBuffer&(int32_t)>& get_dst_v,
      int32_t M,
      uint32_t kv_write_start,
      bool& in_batch,
      uint32_t& batch_ops,
      std::string& err) const {
    if (!kv_unshare_active_ || kv_unshare_layers_.empty() || last_full_src_ < 0) return true;
    using kps::keel::gemma4_vulkan::ElementwiseMode;
    using kps::keel::gemma4_vulkan::GemmDtype;
    using kps::keel::gemma4_vulkan::RmsNormMode;
    using kps::keel::gemma4_vulkan::RopeMode;

    const auto& src_lw = layers_[static_cast<size_t>(last_full_src_)];
    const uint32_t um = static_cast<uint32_t>(M);
    const uint32_t uh = static_cast<uint32_t>(arch_.hidden_size);
    const uint32_t ur = static_cast<uint32_t>(kv_unshare_rank_);
    const uint32_t n_kv = static_cast<uint32_t>(arch_.full_kv_heads());
    const uint32_t hd = static_cast<uint32_t>(src_lw.head_dim);
    const uint32_t kv_dim = n_kv * hd;
    const uint32_t mkv = um * kv_dim;
    const float eps = arch_.rms_norm_eps;
    const float theta = arch_.full_rope.theta;
    const float p_rot = arch_.full_rope.partial_rotary_factor;
    const uint32_t rot_dim =
        static_cast<uint32_t>(std::max(2, static_cast<int32_t>(std::lround(src_lw.head_dim * p_rot))));

    if (!vk_ensure_batch(in_batch, batch_ops,
                         static_cast<uint32_t>(kv_unshare_layers_.size() * 12u), err)) {
      return false;
    }
    for (const auto& u : kv_unshare_layers_) {
      const int32_t u_kv_idx = layer_to_kv_idx_[static_cast<size_t>(u.layer)];
      const auto& dst_k = get_dst_k(u_kv_idx);
      const auto& dst_v = get_dst_v(u_kv_idx);
      // K^(u) = RoPE(RMSNorm(K_raw + (x_ln @ k_a^T) @ k_b^T, w_k_norm^(src))) -> tmp_buf
      if (!gpu_rt_->dispatch_gemm(u.k_a.vk_buf, x_ln_buf, nullptr, mid_buf, ur, uh, um,
                                  GemmDtype::F32, ur, err) ||
          !gpu_rt_->dispatch_gemm(u.k_b.vk_buf, mid_buf, nullptr, tmp_buf, kv_dim, ur, um,
                                  GemmDtype::F32, kv_dim, err) ||
          !gpu_rt_->dispatch_elementwise(k_raw_buf, &tmp_buf, k_norm_buf, mkv,
                                         ElementwiseMode::ScaledResidualAdd, 1.0f, 0.0f, err) ||
          !gpu_rt_->dispatch_rmsnorm(k_norm_buf, &src_lw.k_norm.vk_buf, tmp_buf, um * n_kv, hd,
                                     RmsNormMode::ScaledBF16, eps, err) ||
          !gpu_rt_->dispatch_rope(tmp_buf, pos_buf, um, n_kv, hd, rot_dim, RopeMode::Proportional,
                                  theta, err) ||
          // V^(u) = RMSNorm(V_raw + (x_ln @ v_a^T) @ v_b^T) -> k_norm_buf
          !gpu_rt_->dispatch_gemm(u.v_a.vk_buf, x_ln_buf, nullptr, mid_buf, ur, uh, um,
                                  GemmDtype::F32, ur, err) ||
          !gpu_rt_->dispatch_gemm(u.v_b.vk_buf, mid_buf, nullptr, k_norm_buf, kv_dim, ur, um,
                                  GemmDtype::F32, kv_dim, err) ||
          !gpu_rt_->dispatch_elementwise(v_raw_buf, &k_norm_buf, v_norm_buf, mkv,
                                         ElementwiseMode::ScaledResidualAdd, 1.0f, 0.0f, err) ||
          !gpu_rt_->dispatch_rmsnorm(v_norm_buf, nullptr, k_norm_buf, um * n_kv, hd,
                                     RmsNormMode::Unscaled, eps, err) ||
          !gpu_rt_->dispatch_kv_write_fp16(tmp_buf, k_norm_buf, dst_k, dst_v, um, n_kv, hd,
                                           kv_write_start, 0u, err)) {
        return false;
      }
    }
    return true;
  }

  // Execute Engram projection (e @ W_K^T, e @ W_V^T) + fused gated residual 100% on GPU
  // in-place on `sl.sc.h.vk_buf`, using `sl.sc.norm` and `sl.sc.proj` as K_raw / V_raw scratch.
  bool vk_apply_engram_gpu(
      SlotState& sl,
      const EngramSiteWeights& eg,
      int32_t M,
      const kps::keel::gemma4_vulkan::VulkanBuffer& e_buf,
      bool& in_batch,
      uint32_t& batch_ops,
      std::string& err,
      const kps::keel::gemma4_vulkan::VulkanBuffer* h_io = nullptr) const {
    using kps::keel::gemma4_vulkan::GemmDtype;
    if (!eg.active || M <= 0) return true;
    if (!vk_ensure_batch(in_batch, batch_ops, 4u, err)) return false;
    const uint32_t uh = static_cast<uint32_t>(arch_.hidden_size);
    const uint32_t ud = static_cast<uint32_t>(kEngramDim);
    const uint32_t um = static_cast<uint32_t>(M);
    const float inv_sqrt_h = 1.0f / std::sqrt(static_cast<float>(arch_.hidden_size));

    const GemmDtype dtype = eg.is_tiled ? GemmDtype::F16Tiles : GemmDtype::F32;
    gpu_rt_->set_auto_barrier(false);
    const bool kv_ok =
        gpu_rt_->dispatch_gemm(eg.vk_w_k.vk_buf, e_buf, nullptr, sl.sc.norm.vk_buf,
                               uh, ud, um, dtype, uh, err) &&
        gpu_rt_->dispatch_gemm(eg.vk_w_v.vk_buf, e_buf, nullptr, sl.sc.proj.vk_buf,
                               uh, ud, um, dtype, uh, err, /*same_input=*/true);
    gpu_rt_->set_auto_barrier(true);
    gpu_rt_->emit_barrier();
    if (!kv_ok) return false;
    return gpu_rt_->dispatch_engram_gate(
        h_io ? *h_io : sl.sc.h.vk_buf, sl.sc.norm.vk_buf, sl.sc.proj.vk_buf,
        eg.vk_q_norm.vk_buf, eg.vk_k_norm.vk_buf,
        um, uh, arch_.rms_norm_eps, inv_sqrt_h, err);
  }

  // Execute `engram.v3` 100% GPU-resident: `W_K`/`W_V` projections (`[M, slice_dim] @ [h, slice_dim]^T`)
  // + fused GPU `sconv(k=4) + SiLU + loop_gamma` gated residual in-place on `sl.sc.h.vk_buf` with
  // ZERO host syncs and ZERO `h`/`k_raw`/`u_ctx` PCIe round-trips.
  // When `preuploaded_e_buf != nullptr`, `pos_start` MUST be `0` (`lead == 0`) and `preuploaded_e_buf`
  // already holds `[M, eg.slice_dim]` on GPU. Falls back to host gate ONLY if running an older cubin
  // lacking `gemma4_engram_v3_gate_sconv_f32`.
  bool vk_apply_engram_v3_gpu(
      SlotState& sl,
      const EngramSiteWeights& eg,
      int32_t pos_start,
      int32_t M,
      int32_t loop_step,
      const kps::keel::gemma4_vulkan::VulkanBuffer* preuploaded_e_buf,
      bool& in_batch,
      uint32_t& batch_ops,
      std::string& err) const {
    using kps::keel::gemma4_vulkan::GemmDtype;
    if (!eg.active || M <= 0) return true;
    const int32_t h = arch_.hidden_size;
    const size_t uh = static_cast<size_t>(h);
    const size_t sd = eg.slice_dim;
    const uint32_t um = static_cast<uint32_t>(M);
    const uint32_t uh_u32 = static_cast<uint32_t>(h);
    const uint32_t usd = static_cast<uint32_t>(sd);
    const float inv_sqrt_h = 1.0f / std::sqrt(static_cast<float>(h));
    const uint32_t k_idx = static_cast<uint32_t>(
        std::min<int32_t>(std::max<int32_t>(loop_step, 0), kEngramV3LoopGammaLen - 1));

    const bool gpu_fused_gate = gpu_rt_.has_engram_v3_gate() &&
                                eg.vk_sconv_dw.vk_buf.valid() &&
                                eg.vk_loop_gamma.vk_buf.valid();

    int32_t lead = 0;
    std::vector<float> e_ctx;
    const kps::keel::gemma4_vulkan::VulkanBuffer* e_gpu = preuploaded_e_buf;
    if (e_gpu == nullptr) {
      auto tok_at = [&](int32_t ap) -> uint32_t {
        return (ap >= 0 && static_cast<size_t>(ap) < sl.token_history.size())
                   ? sl.token_history[static_cast<size_t>(ap)]
                   : 0u;
      };
      if (!gather_engram_v3_embeddings_host(pos_start, M, tok_at, eg, lead, e_ctx, err)) {
        return false;
      }
      if (in_batch) {
        if (!gpu_rt_->end_and_submit(err)) return false;
        in_batch = false;
        batch_ops = 0u;
      }
      if (gpu_fused_gate) {
        if (!gpu_rt_->upload(sl.sc.engram_e.vk_buf, e_ctx.data(),
                             static_cast<size_t>(lead + M) * sd * sizeof(float), 0u, err)) {
          return false;
        }
      } else {
        const float* e_active = e_ctx.data() + static_cast<size_t>(lead) * sd;
        if (!gpu_rt_->upload(sl.sc.engram_e.vk_buf, e_active,
                             static_cast<size_t>(M) * sd * sizeof(float), 0u, err)) {
          return false;
        }
      }
      e_gpu = &sl.sc.engram_e.vk_buf;
    }

    if (gpu_fused_gate) {
      const uint32_t u_rows = static_cast<uint32_t>(lead + M);
      const uint64_t lead_bytes = static_cast<uint64_t>(lead) * sd * sizeof(float);
      kps::keel::gemma4_vulkan::VulkanBuffer e_k_view = *e_gpu;
      uint32_t k_rows = um;
      uint32_t k_lead = 0u;
      if (lead > 0) {
        if ((lead_bytes & 255u) == 0u) {
          e_k_view.offset += lead_bytes;
          if (e_k_view.size > lead_bytes) e_k_view.size -= lead_bytes;
        } else {
          k_rows = u_rows;
          k_lead = static_cast<uint32_t>(lead);
        }
      }
      if (!vk_ensure_batch(in_batch, batch_ops, 4u, err)) return false;
      gpu_rt_->set_auto_barrier(false);
      const bool kv_ok =
          gpu_rt_->dispatch_gemm(eg.vk_w_k.vk_buf, e_k_view, nullptr, sl.sc.norm.vk_buf,
                                 uh_u32, usd, k_rows, GemmDtype::F32, uh_u32, err) &&
          gpu_rt_->dispatch_gemm(eg.vk_w_v.vk_buf, *e_gpu, nullptr, sl.sc.proj.vk_buf,
                                 uh_u32, usd, u_rows, GemmDtype::F32, uh_u32, err);
      gpu_rt_->set_auto_barrier(true);
      gpu_rt_->emit_barrier();
      if (!kv_ok) return false;
      return gpu_rt_->dispatch_engram_v3_gate(
          sl.sc.h.vk_buf, sl.sc.norm.vk_buf, sl.sc.proj.vk_buf,
          eg.vk_q_norm.vk_buf, eg.vk_k_norm.vk_buf,
          eg.vk_sconv_dw.vk_buf, eg.vk_loop_gamma.vk_buf,
          um, uh_u32, static_cast<uint32_t>(lead), k_lead, k_idx,
          arch_.rms_norm_eps, inv_sqrt_h, err);
    }

    if (!vk_ensure_batch(in_batch, batch_ops, 4u, err)) return false;
    gpu_rt_->set_auto_barrier(false);
    const bool kv_ok =
        gpu_rt_->dispatch_gemm(eg.vk_w_k.vk_buf, *e_gpu, nullptr, sl.sc.norm.vk_buf,
                               uh_u32, usd, um, GemmDtype::F32, uh_u32, err) &&
        gpu_rt_->dispatch_gemm(eg.vk_w_v.vk_buf, *e_gpu, nullptr, sl.sc.proj.vk_buf,
                               uh_u32, usd, um, GemmDtype::F32, uh_u32, err);
    gpu_rt_->set_auto_barrier(true);
    gpu_rt_->emit_barrier();
    if (!kv_ok) return false;
    if (!gpu_rt_->end_and_submit(err)) return false;
    in_batch = false;
    batch_ops = 0u;

    const size_t mh = static_cast<size_t>(M) * uh;
    const size_t mh_bytes = mh * sizeof(float);
    const size_t m_ctx_h = static_cast<size_t>(lead + M) * uh;
    if (sl.sc.vk_host_h.size() < mh) sl.sc.vk_host_h.resize(mh);
    if (sl.sc.vk_host_engram_k.size() < mh) sl.sc.vk_host_engram_k.resize(mh);
    if (sl.sc.vk_host_engram_u.size() < m_ctx_h) sl.sc.vk_host_engram_u.resize(m_ctx_h);

    if (!gpu_rt_->download(sl.sc.vk_host_h.data(), sl.sc.h.vk_buf, mh_bytes, 0u, err) ||
        !gpu_rt_->download(sl.sc.vk_host_engram_k.data(), sl.sc.norm.vk_buf, mh_bytes, 0u, err) ||
        !gpu_rt_->download(sl.sc.vk_host_engram_u.data() + static_cast<size_t>(lead) * uh,
                           sl.sc.proj.vk_buf, mh_bytes, 0u, err)) {
      return false;
    }

    for (int32_t r = 0; r < lead; ++r) {
      const float* er = e_ctx.data() + static_cast<size_t>(r) * sd;
      float* ur = sl.sc.vk_host_engram_u.data() + static_cast<size_t>(r) * uh;
      for (size_t d = 0u; d < uh; ++d) {
        const float* wv = eg.w_v.data() + d * sd;
        float acc = 0.0f;
        for (size_t j = 0u; j < sd; ++j) acc += er[j] * wv[j];
        ur[d] = acc;
      }
    }

    apply_engram_v3_gate_sconv_host(
        sl.sc.vk_host_h.data(), sl.sc.vk_host_engram_k.data(), sl.sc.vk_host_engram_u.data(),
        lead, M, eg, h, arch_.rms_norm_eps, loop_step);

    return gpu_rt_->upload(sl.sc.h.vk_buf, sl.sc.vk_host_h.data(), mh_bytes, 0u, err);
  }

  // One stretch of a packed pass, as a layer sees it.
  struct PassView {
    kps::keel::gemma4_vulkan::VulkanBuffer h;      // this stretch's hidden states, read and written
    kps::keel::gemma4_vulkan::VulkanBuffer spans;  // KvSpan per query of this stretch
    const std::array<std::vector<kps::keel::gemma4_vulkan::VulkanBuffer>, 4>* planes = nullptr;
    uint32_t kv_words = 0u;
    int32_t ple_first_layer = 0;
    // Keys and values of the last layer of each kind that wrote them, in 16x16 tiles: sliding K, V;
    // full K, V. The upper layers read what the last lower ones left. Null: attention goes by rows.
    const std::array<kps::keel::gemma4_vulkan::VulkanBuffer, 4>* tiles = nullptr;
    uint32_t width = 0u;  // tiles that a group of this stretch's queries reads at most
    [[nodiscard]] const kps::keel::gemma4_vulkan::VulkanBuffer& kv(bool full, bool value,
                                                                   int32_t idx) const {
      return (*planes)[(full ? 2u : 0u) + (value ? 1u : 0u)][static_cast<size_t>(idx)];
    }
  };

  // Words [from, from + n) of one layer's keys and values, laid in tiles behind their writing.
  bool vk_tile_kv(const PassView& pass, bool full, int32_t kv_idx, int32_t head_dim, int32_t from, int32_t n,
                  std::string& err) const {
    for (const bool value : {false, true}) {
      if (!gpu_rt_.vk_tile_kv(pass.kv(full, value, kv_idx), (*pass.tiles)[(full ? 2u : 0u) + (value ? 1u : 0u)],
                              static_cast<uint32_t>(head_dim), static_cast<uint32_t>(from), static_cast<uint32_t>(n), err)) {
        return false;
      }
    }
    return true;
  }

  bool vk_run_layer(
      SlotState& sl,
      int32_t layer_idx,
      int32_t M,
      int32_t pos_start,
      const kps::keel::gemma4_vulkan::VulkanBuffer& pos_buf,
      const kps::keel::gemma4_vulkan::VulkanBuffer& ple_layer_buf,
      size_t ple_layer_stride_f32,
      bool& in_batch,
      uint32_t& batch_ops,
      std::string& err,
      bool skip_kv_write = false,
      uint32_t bidir_kv_len = 0u,
      bool skip_engram = false,
      int32_t loop_step = 0,
      const PassView* pass = nullptr) const {
    using kps::keel::gemma4_vulkan::ElementwiseMode;
    using kps::keel::gemma4_vulkan::RmsNormMode;
    using kps::keel::gemma4_vulkan::RopeMode;

    if (!vk_ensure_batch(in_batch, batch_ops, 30u, err)) return false;

    const auto& lw = layers_[static_cast<size_t>(layer_idx)];
    const int32_t h = arch_.hidden_size;
    const int32_t n_q = arch_.num_attention_heads;
    const int32_t n_kv = arch_.kv_heads_for_layer(layer_idx);
    const int32_t hd = lw.head_dim;
    const int32_t ffn = arch_.mlp_dim_for_layer(layer_idx);
    const float eps = arch_.rms_norm_eps;
    const uint32_t um = static_cast<uint32_t>(M);
    const uint32_t mh = static_cast<uint32_t>(M * h);
    // One prompt keeps its hidden states in the scratch and its KV in its slot; a packed pass
    // brings its own of both, linear, and names what each query may read.
    const auto& h_io = pass ? pass->h : sl.sc.h.vk_buf;
    const uint32_t ring = (pass || lw.is_full) ? 0u : static_cast<uint32_t>(slot_ring_tokens_);
    const uint32_t swa = lw.is_full ? 0u : static_cast<uint32_t>(arch_.sliding_window);
    const RopeMode rope_mode = lw.is_full ? RopeMode::Proportional : RopeMode::DefaultFull;
    const float theta = lw.is_full ? arch_.full_rope.theta : arch_.sliding_rope.theta;
    const float p_rot =
        lw.is_full ? arch_.full_rope.partial_rotary_factor : arch_.sliding_rope.partial_rotary_factor;
    const uint32_t rot_dim =
        static_cast<uint32_t>(std::max(2, static_cast<int32_t>(std::lround(hd * p_rot))));

    if (lw.engram.active && !skip_engram) {
      if (lw.engram.version == 3) {
        if (lw.engram.gpu_site_idx >= 0 && sl.sc.engram_e.vk_buf.valid()) {
          if (!vk_apply_engram_v3_gpu(sl, lw.engram, pos_start, M, loop_step,
                                      /*preuploaded_e_buf=*/nullptr, in_batch, batch_ops, err) ||
              !vk_ensure_batch(in_batch, batch_ops, 30u, err)) {
            return false;
          }
        } else {
          if (in_batch) {
            if (!gpu_rt_->end_and_submit(err)) return false;
            in_batch = false;
            batch_ops = 0u;
          }
          const size_t h_bytes = static_cast<size_t>(mh) * sizeof(float);
          if (sl.sc.vk_host_h.size() < static_cast<size_t>(mh)) {
            sl.sc.vk_host_h.resize(static_cast<size_t>(mh));
          }
          if (!gpu_rt_->download(sl.sc.vk_host_h.data(), sl.sc.h.vk_buf, h_bytes, 0u, err) ||
              !apply_slot_engram_host(sl.sc.vk_host_h.data(), sl.token_history, pos_start, M,
                                      lw.engram, h, eps, loop_step, err) ||
              !gpu_rt_->upload(sl.sc.h.vk_buf, sl.sc.vk_host_h.data(), h_bytes, 0u, err) ||
              !vk_ensure_batch(in_batch, batch_ops, 30u, err)) {
            return false;
          }
        }
      } else {
        std::vector<EngramTriple> triples;
        build_slot_engram_triples(sl.token_history, pos_start, M, triples);
        if (gpu_rt_.has_engram_gate() && lw.engram.gpu_site_idx >= 0 &&
            sl.sc.engram_e.vk_buf.valid()) {
          if (in_batch) {
            if (!gpu_rt_->end_and_submit(err)) return false;
            in_batch = false;
            batch_ops = 0u;
          }
          const size_t e_elems = static_cast<size_t>(M) * static_cast<size_t>(kEngramDim);
          if (sl.sc.vk_host_engram_e.size() < e_elems) sl.sc.vk_host_engram_e.resize(e_elems);
          if (!gather_engram_embeddings_host(triples.data(), M, lw.engram,
                                             sl.sc.vk_host_engram_e.data(), err) ||
              !gpu_rt_->upload(sl.sc.engram_e.vk_buf, sl.sc.vk_host_engram_e.data(),
                               e_elems * sizeof(float), 0u, err) ||
              !vk_apply_engram_gpu(sl, lw.engram, M, sl.sc.engram_e.vk_buf, in_batch, batch_ops,
                                   err) ||
              !vk_ensure_batch(in_batch, batch_ops, 30u, err)) {
            return false;
          }
        } else {
          if (in_batch) {
            if (!gpu_rt_->end_and_submit(err)) return false;
            in_batch = false;
            batch_ops = 0u;
          }
          const size_t h_bytes = static_cast<size_t>(mh) * sizeof(float);
          if (sl.sc.vk_host_h.size() < static_cast<size_t>(mh)) {
            sl.sc.vk_host_h.resize(static_cast<size_t>(mh));
          }
          if (!gpu_rt_->download(sl.sc.vk_host_h.data(), sl.sc.h.vk_buf, h_bytes, 0u, err) ||
              !apply_engram_triples_host(sl.sc.vk_host_h.data(), triples.data(), M, lw.engram, h,
                                         eps, err) ||
              !gpu_rt_->upload(sl.sc.h.vk_buf, sl.sc.vk_host_h.data(), h_bytes, 0u, err) ||
              !vk_ensure_batch(in_batch, batch_ops, 30u, err)) {
            return false;
          }
        }
      }
    }

    // 1. Attention
    if (!gpu_rt_->dispatch_rmsnorm(h_io, &lw.input_ln.vk_buf,
                                      sl.sc.norm.vk_buf, um, static_cast<uint32_t>(h),
                                      RmsNormMode::ScaledBF16, eps, err) ||
        !vk_linear(sl.sc.norm.vk_buf, lw.q_proj, sl.sc.q.vk_buf, M, err) ||
        !gpu_rt_->dispatch_rmsnorm(sl.sc.q.vk_buf, &lw.q_norm.vk_buf,
                                      sl.sc.q_norm.vk_buf, um * static_cast<uint32_t>(n_q),
                                      static_cast<uint32_t>(hd), RmsNormMode::ScaledBF16, eps,
                                      err) ||
        !gpu_rt_->dispatch_rope(sl.sc.q_norm.vk_buf, pos_buf, um,
                                   static_cast<uint32_t>(n_q), static_cast<uint32_t>(hd),
                                   rot_dim, rope_mode, theta, err)) {
      return false;
    }

    const int32_t prod_layer =
        (lw.is_kv_shared && !lw.has_kv_unshare) ? lw.producer_layer : layer_idx;
    const int32_t kv_idx = layer_to_kv_idx_[static_cast<size_t>(prod_layer)];
    const auto& kv_k = pass         ? pass->kv(lw.is_full, false, kv_idx)
                       : lw.is_full ? sl.vk_full_k[static_cast<size_t>(kv_idx)].vk_buf
                                    : sl.vk_slide_k[static_cast<size_t>(kv_idx)].vk_buf;
    const auto& kv_v = pass         ? pass->kv(lw.is_full, true, kv_idx)
                       : lw.is_full ? sl.vk_full_v[static_cast<size_t>(kv_idx)].vk_buf
                                    : sl.vk_slide_v[static_cast<size_t>(kv_idx)].vk_buf;

    if (!lw.is_kv_shared && !skip_kv_write) {
      // Q, K and V read the same normed words.
      if (!vk_linear(sl.sc.norm.vk_buf, lw.k_proj, sl.sc.k.vk_buf, M, err, /*same_input=*/true) ||
          !gpu_rt_->dispatch_rmsnorm(sl.sc.k.vk_buf, &lw.k_norm.vk_buf,
                                        sl.sc.k_norm.vk_buf,
                                        um * static_cast<uint32_t>(n_kv),
                                        static_cast<uint32_t>(hd), RmsNormMode::ScaledBF16, eps,
                                        err) ||
          !gpu_rt_->dispatch_rope(sl.sc.k_norm.vk_buf, pos_buf, um,
                                     static_cast<uint32_t>(n_kv), static_cast<uint32_t>(hd),
                                     rot_dim, rope_mode, theta, err) ||
          !vk_linear(sl.sc.norm.vk_buf, lw.k_eq_v ? lw.k_proj : lw.v_proj, sl.sc.v.vk_buf, M, err,
                     /*same_input=*/true) ||
          !gpu_rt_->dispatch_rmsnorm(sl.sc.v.vk_buf, nullptr, sl.sc.v_norm.vk_buf,
                                        um * static_cast<uint32_t>(n_kv),
                                        static_cast<uint32_t>(hd), RmsNormMode::Unscaled, eps,
                                        err) ||
          !gpu_rt_->dispatch_kv_write_fp16(sl.sc.k_norm.vk_buf, sl.sc.v_norm.vk_buf,
                                              kv_k, kv_v, um, static_cast<uint32_t>(n_kv),
                                              static_cast<uint32_t>(hd),
                                              static_cast<uint32_t>(pos_start), ring, err)) {
        return false;
      }
      if (pass && pass->tiles && !vk_tile_kv(*pass, lw.is_full, kv_idx, hd, pos_start, M, err)) return false;
      if (kv_unshare_active_ && layer_idx == last_full_src_) {
        if (!vk_write_kv_unshare_upper(
                sl.sc.norm.vk_buf, sl.sc.k.vk_buf, sl.sc.v.vk_buf,
                sl.sc.kv_unshare_mid.vk_buf, sl.sc.kv_unshare_tmp.vk_buf,
                sl.sc.k_norm.vk_buf, sl.sc.v_norm.vk_buf, pos_buf,
                [&](int32_t kvi) -> const auto& { return sl.vk_full_k[static_cast<size_t>(kvi)].vk_buf; },
                [&](int32_t kvi) -> const auto& { return sl.vk_full_v[static_cast<size_t>(kvi)].vk_buf; },
                M, static_cast<uint32_t>(pos_start), in_batch, batch_ops, err)) {
          return false;
        }
      }
    }

    const uint32_t attn_kv_len = (bidir_kv_len > 0u) ? bidir_kv_len : static_cast<uint32_t>(pos_start + M);
    const uint32_t attn_swa = (bidir_kv_len > 0u) ? 0xFFFFFFFFu : swa;
    const bool attn_ok =
        pass && pass->tiles
            ? gpu_rt_.vk_attn_tiles(sl.sc.q_norm.vk_buf, (*pass->tiles)[lw.is_full ? 2u : 0u],
                                    (*pass->tiles)[lw.is_full ? 3u : 1u], pass->spans, sl.sc.attn.vk_buf,
                                    static_cast<uint32_t>(n_q), static_cast<uint32_t>(hd), pass->kv_words, um,
                                    pass->width, err)
        : pass ? gpu_rt_->dispatch_attn_rows(
                   sl.sc.q_norm.vk_buf, kv_k, kv_v, pass->spans, sl.sc.attn.vk_buf,
                   static_cast<uint32_t>(n_q), static_cast<uint32_t>(n_kv),
                   static_cast<uint32_t>(hd), pass->kv_words, um, 1.0f, err)
             : gpu_rt_->dispatch_attn(
                   sl.sc.q_norm.vk_buf, kv_k, kv_v, sl.sc.attn.vk_buf, static_cast<uint32_t>(n_q),
                   static_cast<uint32_t>(n_kv), static_cast<uint32_t>(hd), attn_kv_len,
                   static_cast<uint32_t>(pos_start), um, attn_swa, ring, 1.0f, err);
    if (!attn_ok ||
        !vk_linear(sl.sc.attn.vk_buf, lw.o_proj, sl.sc.proj.vk_buf, M, err) ||
        !gpu_rt_->dispatch_rmsnorm(sl.sc.proj.vk_buf, &lw.post_attn_ln.vk_buf,
                                      sl.sc.proj_norm.vk_buf, um, static_cast<uint32_t>(h),
                                      RmsNormMode::ScaledBF16, eps, err) ||
        !gpu_rt_->dispatch_elementwise(h_io, &sl.sc.proj_norm.vk_buf,
                                          sl.sc.h2.vk_buf, mh,
                                          ElementwiseMode::ScaledResidualAdd, 1.0f, 0.0f, err)) {
      return false;
    }

    // 2. GeGLU MLP (sl.sc.h2 -> sl.sc.h); gate_proj & up_proj are independent
    if (!gpu_rt_->dispatch_rmsnorm(sl.sc.h2.vk_buf, &lw.pre_ffn_ln.vk_buf,
                                      sl.sc.norm.vk_buf, um, static_cast<uint32_t>(h),
                                      RmsNormMode::ScaledBF16, eps, err)) {
      return false;
    }
    gpu_rt_->set_auto_barrier(false);
    const bool mlp_gu_ok =
        vk_linear(sl.sc.norm.vk_buf, lw.gate_proj, sl.sc.gate.vk_buf, M, err) &&
        vk_linear(sl.sc.norm.vk_buf, lw.up_proj, sl.sc.up.vk_buf, M, err, /*same_input=*/true);
    gpu_rt_->set_auto_barrier(true);
    gpu_rt_->emit_barrier();
    if (!mlp_gu_ok ||
        !gpu_rt_->dispatch_elementwise(sl.sc.gate.vk_buf, &sl.sc.up.vk_buf,
                                          sl.sc.gate_act.vk_buf,
                                          static_cast<uint32_t>(M * ffn), ElementwiseMode::GeGLU,
                                          0.0f, 0.0f, err) ||
        !vk_linear(sl.sc.gate_act.vk_buf, lw.down_proj, sl.sc.proj.vk_buf, M, err) ||
        !gpu_rt_->dispatch_rmsnorm(sl.sc.proj.vk_buf, &lw.post_ffn_ln.vk_buf,
                                      sl.sc.proj_norm.vk_buf, um, static_cast<uint32_t>(h),
                                      RmsNormMode::ScaledBF16, eps, err) ||
        !gpu_rt_->dispatch_elementwise(sl.sc.h2.vk_buf, &sl.sc.proj_norm.vk_buf,
                                          h_io, mh,
                                          ElementwiseMode::ScaledResidualAdd, 1.0f, 0.0f, err)) {
      return false;
    }

    // 3. PLE residual & 4. layer_scalar (offset guaranteed 256-byte aligned).
    if (arch_.ple_dim > 0) {
      const int32_t ple_d = arch_.ple_dim;
      auto ple_slice = ple_layer_buf;
      ple_slice.offset +=
          static_cast<uint64_t>(layer_idx - (pass ? pass->ple_first_layer : 0)) *
          static_cast<uint64_t>(ple_layer_stride_f32) *
          sizeof(float);
      if (!vk_linear(h_io, lw.ple_gate, sl.sc.ple_gate.vk_buf, M, err) ||
          !gpu_rt_->dispatch_elementwise(sl.sc.ple_gate.vk_buf, &ple_slice,
                                            sl.sc.ple_gate_act.vk_buf,
                                            static_cast<uint32_t>(M * ple_d),
                                            ElementwiseMode::GeGLU, 0.0f, 0.0f, err) ||
          !vk_linear(sl.sc.ple_gate_act.vk_buf, lw.ple_proj, sl.sc.proj.vk_buf, M, err) ||
          !gpu_rt_->dispatch_rmsnorm(sl.sc.proj.vk_buf, &lw.post_ple_ln.vk_buf,
                                        sl.sc.proj_norm.vk_buf, um, static_cast<uint32_t>(h),
                                        RmsNormMode::ScaledBF16, eps, err) ||
          !gpu_rt_->dispatch_elementwise(h_io, &sl.sc.proj_norm.vk_buf,
                                            sl.sc.h2.vk_buf, mh,
                                            ElementwiseMode::ScaledResidualAdd, 1.0f, 0.0f, err) ||
          !gpu_rt_->dispatch_elementwise(scratch_zero_.vk_buf, &sl.sc.h2.vk_buf,
                                            h_io, mh,
                                            ElementwiseMode::ScaledResidualAdd, lw.layer_scalar,
                                            0.0f, err)) {
        return false;
      }
    } else if (lw.layer_scalar != 1.0f) {
      if (!gpu_rt_->dispatch_elementwise(scratch_zero_.vk_buf, &h_io,
                                            sl.sc.h2.vk_buf, mh,
                                            ElementwiseMode::ScaledResidualAdd, lw.layer_scalar,
                                            0.0f, err) ||
          !gpu_rt_->dispatch_elementwise(scratch_zero_.vk_buf, &sl.sc.h2.vk_buf,
                                            h_io, mh,
                                            ElementwiseMode::ScaledResidualAdd, 1.0f, 0.0f, err)) {
        return false;
      }
    }
    return true;
  }
#endif

  // Exact per-row upper-loop feedback shared across CPU and Vulkan paths:
  //   with trained g_res: h_out = h_base + tanh(g_res) * (h_prev - h_base)
  //   without g_res:      RMS-matched damping (1 - alpha) * h_base + alpha * h_prev * (rms_b / rms_p)
  // Aliasing-safe for `h_out == h_prev`.
  void apply_upper_loop_feedback_host(const float* h_base,
                                      const float* h_prev,
                                      float* h_out,
                                      int32_t rows) const {
    const int32_t h = arch_.hidden_size;
#if ANNUL_HAS_GEMMA4_GPU_RT
    const bool use_host_vec = !upper_loop_g_res_host_.empty();
    const float* gr = use_host_vec ? upper_loop_g_res_host_.data()
                                   : ((upper_loop_g_res_len_ > 0) ? upper_loop_g_res_.f32() : nullptr);
    const int32_t glen = use_host_vec ? static_cast<int32_t>(upper_loop_g_res_host_.size())
                                      : upper_loop_g_res_len_;
#else
    const float* gr = (upper_loop_g_res_len_ > 0) ? upper_loop_g_res_.f32() : nullptr;
    const int32_t glen = upper_loop_g_res_len_;
#endif
    for (int32_t r = 0; r < rows; ++r) {
      const float* rb = h_base + static_cast<size_t>(r) * h;
      const float* rp = h_prev + static_cast<size_t>(r) * h;
      float* ro = h_out + static_cast<size_t>(r) * h;
      if (gr != nullptr && glen > 0) {
        for (int32_t d = 0; d < h; ++d) {
          const float g = (glen == 1) ? gr[0] : gr[d];
          ro[d] = rb[d] + std::tanh(g) * (rp[d] - rb[d]);
        }
      } else {
        double sb = 0.0, sp = 0.0;
        for (int32_t d = 0; d < h; ++d) {
          sb += static_cast<double>(rb[d]) * rb[d];
          sp += static_cast<double>(rp[d]) * rp[d];
        }
        const float rms_b = static_cast<float>(std::sqrt(sb / h));
        const float rms_p = std::max(static_cast<float>(std::sqrt(sp / h)), 1e-6f);
        const float ratio = rms_b / rms_p;
        const float alpha = arch_.upper_loop.damping_alpha;
        for (int32_t d = 0; d < h; ++d) {
          ro[d] = (1.0f - alpha) * rb[d] + alpha * (rp[d] * ratio);
        }
      }
    }
  }

#if ANNUL_HAS_GEMMA4_GPU_RT
  // Shared GPU-resident upper KV-shared layer runner (with optional multi-pass upper_loop
  // feedback) + final RMSNorm + single D2H download. Used by both the single-chunk fast path
  // and the multi-chunk choice_span upper path.
  bool vk_run_upper_tail_and_final_norm(
      SlotState& sl,
      int32_t tail_start,
      int32_t tail_k,
      bool is_span,
      int32_t loop_passes,
      const kps::keel::gemma4_vulkan::VulkanBuffer& pos_up_buf,
      const kps::keel::gemma4_vulkan::VulkanBuffer& ple_up_buf,
      size_t ple_up_stride_f32,
      bool& in_b,
      uint32_t& b_ops,
      Gemma4ForwardResult& out,
      std::vector<float>* out_span_h_tail,
      std::string& err) {
    using kps::keel::gemma4_vulkan::RmsNormMode;
    const int32_t h = arch_.hidden_size;
    const int32_t n_l = arch_.num_hidden_layers;
    const int32_t first_shared = arch_.first_kv_shared_layer();
    const float eps = arch_.rms_norm_eps;
    const size_t tail_h_bytes =
        static_cast<size_t>(tail_k) * static_cast<size_t>(h) * sizeof(float);

    auto flush_b = [&]() -> bool {
      if (!in_b) return true;
      in_b = false;
      b_ops = 0u;
      return gpu_rt_->end_and_submit(err);
    };
    auto run_upper_gpu = [&](int32_t ls, int32_t le, int32_t loop_step) -> bool {
      for (int32_t i = ls; i < le; ++i) {
        if (!vk_run_layer(sl, i, tail_k, tail_start, pos_up_buf, ple_up_buf, ple_up_stride_f32,
                          in_b, b_ops, err,
                          /*skip_kv_write=*/is_span, /*bidir_kv_len=*/0u, /*skip_engram=*/false,
                          loop_step)) {
          return false;
        }
      }
      return true;
    };

    if (loop_passes <= 1) {
      if (!run_upper_gpu(first_shared, n_l, 0)) {
        (void)flush_b();
        return false;
      }
    } else {
      const int32_t loop_s = arch_.upper_loop.start_layer;
      const int32_t loop_e = arch_.upper_loop.end_layer;
      if (!run_upper_gpu(first_shared, loop_s, 0) || !flush_b()) {
        (void)flush_b();
        return false;
      }
      std::vector<float> hb(static_cast<size_t>(tail_k) * static_cast<size_t>(h));
      std::vector<float> hp(hb.size());
      std::vector<float> hi(hb.size());
      if (!gpu_rt_->download(hb.data(), sl.sc.h.vk_buf, tail_h_bytes, 0u, err)) return false;
      for (int32_t pass = 0; pass < loop_passes; ++pass) {
        if (pass > 0) {
          if (!flush_b() ||
              !gpu_rt_->download(hp.data(), sl.sc.h.vk_buf, tail_h_bytes, 0u, err)) {
            return false;
          }
          apply_upper_loop_feedback_host(hb.data(), hp.data(), hi.data(), tail_k);
          if (!gpu_rt_->upload(sl.sc.h.vk_buf, hi.data(), tail_h_bytes, 0u, err)) return false;
        }
        if (!run_upper_gpu(loop_s, loop_e, pass)) {
          (void)flush_b();
          return false;
        }
      }
      if (!run_upper_gpu(loop_e, n_l, 0)) {
        (void)flush_b();
        return false;
      }
    }

    if (!vk_ensure_batch(in_b, b_ops, 2u, err) ||
        !gpu_rt_->dispatch_rmsnorm(sl.sc.h.vk_buf, &final_norm_.vk_buf, sl.sc.norm.vk_buf,
                                   static_cast<uint32_t>(tail_k), static_cast<uint32_t>(h),
                                   RmsNormMode::ScaledBF16, eps, err) ||
        !flush_b()) {
      (void)flush_b();
      return false;
    }

    if (is_span) {
      out_span_h_tail->resize(static_cast<size_t>(tail_k) * static_cast<size_t>(h));
      if (!gpu_rt_->download(out_span_h_tail->data(), sl.sc.norm.vk_buf, tail_h_bytes, 0u, err)) {
        return false;
      }
      out.last_hidden.assign(
          out_span_h_tail->data() + static_cast<size_t>(tail_k - 1) * static_cast<size_t>(h),
          out_span_h_tail->data() + static_cast<size_t>(tail_k) * static_cast<size_t>(h));
      return true;
    }
    out.last_hidden.resize(static_cast<size_t>(h));
    return gpu_rt_->download(out.last_hidden.data(), sl.sc.norm.vk_buf, tail_h_bytes, 0u, err);
  }

  // K and V of `M` words of a full-attention layer, from hidden states on the GPU. A two-way layer
  // needs them of every word it may read before its first query runs.
  bool vk_write_full_kv(
      SlotState& sl,
      const LayerWeights& lw,
      const kps::keel::gemma4_vulkan::VulkanBuffer& h_in,
      const kps::keel::gemma4_vulkan::VulkanBuffer& pos_buf,
      int32_t M,
      uint32_t kv_start,
      const kps::keel::gemma4_vulkan::VulkanBuffer& kv_k,
      const kps::keel::gemma4_vulkan::VulkanBuffer& kv_v,
      bool& in_b,
      uint32_t& b_ops,
      std::string& err) const {
    using kps::keel::gemma4_vulkan::RmsNormMode;
    using kps::keel::gemma4_vulkan::RopeMode;
    const uint32_t um = static_cast<uint32_t>(M);
    const uint32_t h = static_cast<uint32_t>(arch_.hidden_size);
    const uint32_t hd = static_cast<uint32_t>(lw.head_dim);
    const uint32_t n_kv = static_cast<uint32_t>(arch_.full_kv_heads());
    const float eps = arch_.rms_norm_eps;
    const uint32_t rot_dim = static_cast<uint32_t>(std::max(
        2, static_cast<int32_t>(std::lround(lw.head_dim * arch_.full_rope.partial_rotary_factor))));
    return vk_ensure_batch(in_b, b_ops, 16u, err) &&
           gpu_rt_->dispatch_rmsnorm(h_in, &lw.input_ln.vk_buf, sl.sc.norm.vk_buf, um, h,
                                     RmsNormMode::ScaledBF16, eps, err) &&
           vk_linear(sl.sc.norm.vk_buf, lw.k_proj, sl.sc.k.vk_buf, M, err) &&
           gpu_rt_->dispatch_rmsnorm(sl.sc.k.vk_buf, &lw.k_norm.vk_buf, sl.sc.k_norm.vk_buf,
                                     um * n_kv, hd, RmsNormMode::ScaledBF16, eps, err) &&
           gpu_rt_->dispatch_rope(sl.sc.k_norm.vk_buf, pos_buf, um, n_kv, hd, rot_dim,
                                  RopeMode::Proportional, arch_.full_rope.theta, err) &&
           vk_linear(sl.sc.norm.vk_buf, lw.k_eq_v ? lw.k_proj : lw.v_proj, sl.sc.v.vk_buf, M, err,
                     /*same_input=*/true) &&
           gpu_rt_->dispatch_rmsnorm(sl.sc.v.vk_buf, nullptr, sl.sc.v_norm.vk_buf, um * n_kv, hd,
                                     RmsNormMode::Unscaled, eps, err) &&
           gpu_rt_->dispatch_kv_write_fp16(sl.sc.k_norm.vk_buf, sl.sc.v_norm.vk_buf, kv_k, kv_v, um,
                                           n_kv, hd, kv_start, 0u, err);
  }

  // -------------------------------------------------------------------------
  // Packed passes: every waiting prompt of a two-way model in one forward pass
  // -------------------------------------------------------------------------
  using GpuBuf = kps::keel::gemma4_vulkan::VulkanBuffer;

  // The host side of one row, filled by its own caller before the pass. Reused, never cleared:
  // a row writes and uploads exactly its own words.
  struct PackHost {
    std::vector<float> h;
    std::vector<float> ple_tok;
    std::vector<float> engram;
    [[nodiscard]] size_t bytes() const noexcept {
      return (h.capacity() + ple_tok.capacity() + engram.capacity()) * sizeof(float);
    }
  };

  // One prompt that waits for a pass.
  struct PackTicket {
    PackTicket(const Gemma4RowRequest& request, PromptPlan&& p, SlotState* slot,
               const bool* flag, const std::function<bool()>* cb)
        : rq(request), plan(std::move(p)), keep(slot), cancel_flag(flag), cancel_cb(cb),
          n(static_cast<int32_t>(request.n_tokens)), words(whole_tiles(n)) {}
    [[nodiscard]] bool cancelled() const {
      return (cancel_flag && *cancel_flag) || (cancel_cb && *cancel_cb && (*cancel_cb)());
    }
    [[nodiscard]] int32_t tail_start() const noexcept {
      return plan.use_span ? static_cast<int32_t>(plan.options_start) : n - 1;
    }

    const Gemma4RowRequest rq;
    PromptPlan plan;
    SlotState* keep = nullptr;  // this row's KV is left in the slot, so that it can be continued
    const bool* cancel_flag = nullptr;
    const std::function<bool()>* cancel_cb = nullptr;
    int32_t n = 0;      // tokens
    int32_t words = 0;  // room in a pass: tokens up to a whole tile, the rest is zeros that nobody reads
    bool done = false;

    std::unique_ptr<PackHost> host;
    std::vector<float> tail_h;    // final hidden states of the tail
    std::vector<float> l14_rows;  // hidden states the L14 mean is taken over
    bool ok = false;
    std::string err;
  };

  // Device buffers of the running pass and of no one else. Working space inside a layer is slot 0's
  // scratch; both are used only while `vulkan_exec_mu_` is held.
  struct PassBuffers {
    GpuBuf h, tail_h, ple, tail_ple, pos, spans;
    std::array<std::vector<GpuBuf>, 4> planes;  // sliding K, V; full K, V
    std::array<GpuBuf, 4> tiles;                // the same of one layer each, for attention in tiles
  };

  static constexpr size_t kPackMaxRows = 64u;
  static constexpr int32_t kPackAlign = 64;  // words: keeps every per-word view 256-byte aligned

  // Words of one stretch: the scratch holds this many at a time.
  [[nodiscard]] int32_t pack_stretch() const noexcept {
    return (opts_.prefill_chunk_size / kPackAlign) * kPackAlign;
  }

  // The word budget this model and device run packed passes with; 0 when a feature needs a prompt
  // to itself (context across words on the host, unshared upper KV, an older kernel module).
  [[nodiscard]] int32_t packable_words() const noexcept {
    bool ok = opts_.packed_pass_words > 0 && is_gpu_rt() && arch_.bidirectional_full &&
              !kv_unshare_active_ && pack_stretch() > 0 && gpu_rt_.has_attn_rows() &&
              gpu_rt_.has_layout_ops();
    const int32_t first_shared = arch_.first_kv_shared_layer();
    for (int32_t i = 0; ok && i < arch_.num_hidden_layers; ++i) {
      const auto& eg = layers_[static_cast<size_t>(i)].engram;
      if (eg.active) {
        ok = i < first_shared && eg.version != 3 && eg.gpu_site_idx >= 0 && gpu_rt_.has_engram_gate();
      }
    }
    return ok ? whole_tiles(std::min(opts_.packed_pass_words, opts_.max_full_ctx * 64)) : 0;
  }

  void free_pass_buffers() noexcept {
    for (GpuBuf* b : {&pass_.h, &pass_.tail_h, &pass_.ple, &pass_.tail_ple, &pass_.pos, &pass_.spans}) {
      if (b->valid()) gpu_rt_.free_buffer(*b);
    }
    for (GpuBuf& b : pass_.tiles) {
      if (b.valid()) gpu_rt_.free_buffer(b);
      b = {};
    }
    for (auto& set : pass_.planes) {
      for (auto& b : set) {
        if (b.valid()) gpu_rt_.free_buffer(b);
      }
      set.clear();
    }
    pack_words_ = 0;
    pack_hosts_.clear();
    pack_hosts_bytes_ = 0u;
  }

  // What the buffers of a full pass and its host copies can add up to.
  [[nodiscard]] uint64_t pass_bytes_at_most() const noexcept {
    const uint64_t h = static_cast<uint64_t>(arch_.hidden_size) * sizeof(float);
    const uint64_t ple = static_cast<uint64_t>(arch_.ple_dim) * sizeof(float);
    const uint64_t layers = static_cast<uint64_t>(arch_.num_hidden_layers);
    const uint64_t kv = 2u * sizeof(uint16_t) *
                        (sliding_producers_.size() * static_cast<uint64_t>(arch_.num_key_value_heads) *
                             static_cast<uint64_t>(arch_.head_dim) +
                         full_producers_.size() * static_cast<uint64_t>(arch_.full_kv_heads()) *
                             static_cast<uint64_t>(arch_.global_head_dim));
    const uint64_t engram = static_cast<uint64_t>(num_engram_sites_) * kEngramDim * sizeof(float);
    // Tiles of keys and values, and the scores and weights of one stretch that reads the whole pass.
    const uint64_t tiles = attention_in_tiles()
                               ? 4u * sizeof(uint16_t) * static_cast<uint64_t>(arch_.head_dim + arch_.global_head_dim) +
                                     static_cast<uint64_t>(pack_stretch()) * static_cast<uint64_t>(arch_.num_attention_heads) * 6u
                               : 0u;
    // On the device: hidden states twice, per-layer rows twice, KV. On the host side of a batch: all
    // inputs once and what is read back, each in a buffer that may have doubled.
    const uint64_t per_word = tiles + 2u * h + 2u * layers * ple + kv + 64u + 2u * (3u * h + 2u * layers * ple + engram);
    return (static_cast<uint64_t>(pack_words_) + 8u * kPackAlign) * per_word;
  }

  // Grows in quarters of the budget, so a quiet server holds little and a busy one settles at once.
  bool ensure_pass_buffer(GpuBuf& b, size_t bytes_per_word, int32_t words, std::string& err) {
    const size_t step = static_cast<size_t>(std::max(kPackAlign, pack_words_ / 4));
    const size_t rows = (static_cast<size_t>(words) + step - 1u) / step * step;
    if (b.valid() && b.size >= rows * bytes_per_word) return true;
    if (b.valid()) gpu_rt_.free_buffer(b);
    return gpu_rt_.alloc_buffer(rows * bytes_per_word, false, b, err);
  }

  [[nodiscard]] bool attention_in_tiles() const noexcept {
    const auto q = static_cast<uint32_t>(arch_.num_attention_heads);
    return !kv_unshare_active_ &&
           gpu_rt_.supports_attn_tiles(q, static_cast<uint32_t>(arch_.num_key_value_heads), static_cast<uint32_t>(arch_.head_dim)) &&
           gpu_rt_.supports_attn_tiles(q, static_cast<uint32_t>(arch_.full_kv_heads()), static_cast<uint32_t>(arch_.global_head_dim));
  }

  bool ensure_tiles(int32_t words, std::string& err) {
    if (!attention_in_tiles()) return true;
    for (size_t k = 0u; k < pass_.tiles.size(); ++k) {
      const auto hd = static_cast<size_t>(k < 2u ? arch_.head_dim : arch_.global_head_dim);
      if (!ensure_pass_buffer(pass_.tiles[k], hd * sizeof(uint16_t), words, err)) return false;
    }
    return true;
  }

  std::unique_ptr<PackHost> take_pack_host() {
    std::lock_guard<std::mutex> lk(pack_host_mu_);
    if (pack_hosts_.empty()) return std::make_unique<PackHost>();
    auto host = std::move(pack_hosts_.back());
    pack_hosts_.pop_back();
    pack_hosts_bytes_ -= host->bytes();
    return host;
  }

  // Kept for the next row, up to what one full pass needs; more than that goes back to the system.
  void return_pack_host(std::unique_ptr<PackHost> host) {
    if (!host) return;
    const size_t word = (static_cast<size_t>(arch_.hidden_size) +
                         static_cast<size_t>(arch_.num_hidden_layers) * static_cast<size_t>(arch_.ple_dim) +
                         static_cast<size_t>(num_engram_sites_) * kEngramDim) * sizeof(float);
    std::lock_guard<std::mutex> lk(pack_host_mu_);
    if (pack_hosts_bytes_ + host->bytes() > static_cast<size_t>(pack_words_) * word) return;
    pack_hosts_bytes_ += host->bytes();
    pack_hosts_.push_back(std::move(host));
  }

  // Everything the host does for a row, on its caller's thread and without the device.
  bool prepare_ticket(PackTicket& t, std::string& err) {
    const auto n = static_cast<size_t>(t.n), words = static_cast<size_t>(t.words);
    // `sets` times `words` rows of `width` numbers; those behind the prompt are zeros.
    auto room = [&](std::vector<float>& v, size_t sets, size_t width) {
      if (v.size() < sets * words * width) v.resize(sets * words * width);
      for (size_t i = 0u; i < sets; ++i) {
        std::fill_n(v.data() + (i * words + n) * width, (words - n) * width, 0.0f);
      }
      return v.data();
    };
    t.host = take_pack_host();
    float* h = room(t.host->h, 1u, static_cast<size_t>(arch_.hidden_size));
    float* ple = arch_.ple_dim > 0
                     ? room(t.host->ple_tok, 1u, static_cast<size_t>(arch_.num_hidden_layers) *
                                                      static_cast<size_t>(arch_.ple_dim))
                     : nullptr;
    if (!gather_inputs(t.rq.token_ids, t.plan.mm_ptr.data(), t.n, t.plan.xval_ptr(), 0u, h, ple,
                       err)) {
      return false;
    }
    if (num_engram_sites_ == 0) return true;
    const std::vector<uint32_t> history(t.rq.token_ids, t.rq.token_ids + n);
    std::vector<EngramTriple> triples;
    build_slot_engram_triples(history, 0, t.n, triples);
    float* e = room(t.host->engram, static_cast<size_t>(num_engram_sites_), kEngramDim);
    for (int32_t i = 0; i < arch_.first_kv_shared_layer(); ++i) {
      const auto& eg = layers_[static_cast<size_t>(i)].engram;
      if (eg.active &&
          !gather_engram_embeddings_host(triples.data(), t.n, eg,
                                         e + static_cast<size_t>(eg.gpu_site_idx) * words * kEngramDim,
                                         err)) {
        return false;
      }
    }
    return true;
  }

  bool finish_ticket(PackTicket& t, std::string& err) {
    auto& out = *t.rq.out;
    const size_t h = static_cast<size_t>(arch_.hidden_size);
    out.last_hidden.assign(t.tail_h.end() - static_cast<ptrdiff_t>(h), t.tail_h.end());
    out.l14_mean_hidden.clear();
    out.choice_span_h_opts.clear();
    if (t.rq.capture_l14_mean) {
      const size_t rows = t.l14_rows.size() / h;
      compute_l14_mean_from_seq(t.l14_rows.data(), static_cast<int32_t>(rows), arch_.hidden_size, 0u,
                                rows, out.l14_mean_hidden);
    }
    out.loop_passes_used = 1;
    return score_whole_prompt(t.tail_h, t.rq.n_tokens, t.plan.use_span, t.plan.options_start,
                              t.rq.choice_spans, t.rq.n_choice_spans, t.rq.compute_logits,
                              t.rq.compute_choice, out, err);
  }

  // A call may bring more prompts than one pass carries. They are prepared and run a passful at a
  // time, and all callers together never hold more than a few passes' worth of prepared words.
  bool run_tickets(std::span<PackTicket* const> mine, std::string& err) {
    const uint64_t place = pack_room_.place();
    for (size_t from = 0u; from < mine.size();) {
      size_t n = 1u;
      int32_t words = mine[from]->words;
      while (from + n < mine.size() && n < kPackMaxRows && mine[from + n]->words <= pack_words_ - words) {
        words += mine[from + n]->words;
        ++n;
      }
      if (!run_ticket_group(mine.subspan(from, n), place, words, err)) return false;
      from += n;
    }
    return true;
  }

  bool run_ticket_group(std::span<PackTicket* const> group, uint64_t place, int32_t words,
                        std::string& err) {
    {
      const WordBudget::Share room(pack_room_, place, words, 3 * pack_words_);
      for (PackTicket* t : group) {
        if (!prepare_ticket(*t, err)) return false;
      }
      gatherer_.submit(group, vulkan_exec_mu_, pack_words_, kPackMaxRows,
                       [this](std::vector<PackTicket*>& batch) noexcept { run_batch(batch); });
      for (PackTicket* t : group) return_pack_host(std::move(t->host));
    }
    for (const PackTicket* t : group) {
      if (!t->ok) {
        err = t->err;
        return false;
      }
    }
    for (PackTicket* t : group) {
      if (!finish_ticket(*t, err)) return false;
    }
    return true;
  }

  // The leader's turn: the device is held, and every ticket of `batch` leaves with `ok` or `err`.
  void run_batch(std::vector<PackTicket*>& batch) noexcept {
    std::vector<PackTicket*> rows;
    std::string err;
    bool ok = false;
    try {
      for (PackTicket* t : batch) {
        if (t->cancelled()) {
          t->err = "Gemma4Engine: cancelled before its pass";
        } else if (t->keep &&
                   (!ensure_slide_pages(*t->keep, t->err, /*device_held=*/true) ||
                    (opts_.elastic_global_kv &&
                     !grow_full(*t->keep, t->rq.n_tokens, t->err, /*device_held=*/true)))) {
          continue;
        } else {
          rows.push_back(t);
        }
      }
      ok = rows.empty() || run_pass(rows, err);
    } catch (const std::exception& e) {
      err = std::string("Gemma4Engine: packed pass failed: ") + e.what();
      ok = false;
    }
    if (!ok) gpu_rt_.abandon_batch();
    for (PackTicket* t : rows) {
      t->ok = ok;
      if (!ok) t->err = err;
    }
  }

  bool run_pass(const std::vector<PackTicket*>& rows, std::string& err) {
    using kps::keel::gemma4_vulkan::CopyPiece;
    using kps::keel::gemma4_vulkan::HostPiece;
    using kps::keel::gemma4_vulkan::ReadPiece;
    using kps::keel::gemma4_vulkan::RmsNormMode;

    bool in_b = false;
    uint32_t b_ops = 0u;
    std::vector<PackRowShape> shapes;
    for (const PackTicket* t : rows) shapes.push_back({t->n, t->tail_start()});
    const PackPlan plan = plan_pack(shapes, arch_.sliding_window);

    const int32_t W = plan.words;
    const int32_t T = plan.tail_words;
    const int32_t n_l = arch_.num_hidden_layers;
    const int32_t first_shared = arch_.first_kv_shared_layer();
    const size_t h_bytes = static_cast<size_t>(arch_.hidden_size) * sizeof(float);
    const size_t ple_bytes = static_cast<size_t>(arch_.ple_dim) * sizeof(float);
    auto aligned = [](int32_t words) { return (words + kPackAlign - 1) / kPackAlign * kPackAlign; };
    auto at = [](const GpuBuf& b, size_t bytes) {
      GpuBuf v = b;
      v.offset += bytes;
      return v;
    };
    auto stretches = [&](int32_t words, auto&& fn) {
      const int32_t step = pack_stretch();
      for (int32_t m0 = 0; m0 < words; m0 += step) {
        if (!fn(m0, std::min(step, words - m0))) return false;
      }
      return true;
    };
    // The part of each row that lies in [m0, m0 + m): fn(row, first word in the row, words, first word in the stretch).
    auto rows_in = [&](const std::vector<int32_t>& base, bool tails, int32_t m0, int32_t m, auto&& fn) {
      for (size_t r = 0u; r < rows.size(); ++r) {
        const int32_t len = tails ? rows[r]->n - rows[r]->tail_start() : rows[r]->words;
        const int32_t lo = std::max(m0, base[r]);
        const int32_t hi = std::min(m0 + m, base[r] + len);
        if (lo < hi) fn(*rows[r], lo - base[r], hi - lo, lo - m0);
      }
    };

    // Buffers of the pass.
    const int32_t WA = aligned(W);
    const int32_t TA = aligned(T);
    const size_t slide_word = static_cast<size_t>(arch_.num_key_value_heads) *
                              static_cast<size_t>(arch_.head_dim) * sizeof(uint16_t);
    const size_t full_word = static_cast<size_t>(arch_.full_kv_heads()) *
                             static_cast<size_t>(arch_.global_head_dim) * sizeof(uint16_t);
    for (size_t k = 0u; k < 4u; ++k) {
      pass_.planes[k].resize(k < 2u ? sliding_producers_.size() : full_producers_.size());
      for (auto& b : pass_.planes[k]) {
        if (!ensure_pass_buffer(b, k < 2u ? slide_word : full_word, WA, err)) return false;
      }
    }
    const int32_t ple_w = aligned(W) + kPackAlign;  // per-layer stride, in words
    const int32_t ple_t = aligned(T) + kPackAlign;
    if (!ensure_pass_buffer(pass_.h, h_bytes, WA, err) ||
        !ensure_pass_buffer(pass_.tail_h, h_bytes, TA, err) ||
        !ensure_pass_buffer(pass_.pos, sizeof(int32_t), WA + TA, err) ||
        !ensure_pass_buffer(pass_.spans, 2u * sizeof(KvSpan), WA + TA, err) || !ensure_tiles(WA, err)) {
      return false;
    }
    if (arch_.ple_dim > 0 &&
        (!ensure_pass_buffer(pass_.ple, static_cast<size_t>(first_shared) * ple_bytes, ple_w, err) ||
         !ensure_pass_buffer(pass_.tail_ple, static_cast<size_t>(n_l) * ple_bytes, ple_t, err))) {
      return false;
    }

    const uint64_t up_bytes =
        static_cast<uint64_t>(W) * (h_bytes + static_cast<uint64_t>(first_shared) * ple_bytes +
                                    static_cast<uint64_t>(num_engram_sites_) * kEngramDim * sizeof(float) + 64u) +
        static_cast<uint64_t>(T) * (static_cast<uint64_t>(n_l) * ple_bytes + 64u) + (1u << 16u);
    uint64_t down_bytes = static_cast<uint64_t>(T) * h_bytes + (1u << 16u);
    for (const PackTicket* t : rows) {
      if (t->rq.capture_l14_mean) down_bytes += (t->plan.l14_end - t->plan.l14_start) * h_bytes;
    }
    if (!gpu_rt_.reserve_batch_host(up_bytes, down_bytes, err)) return false;

    // Inputs: hidden states, places, and what each query may read.
    const size_t spans_w = static_cast<size_t>(WA) * sizeof(KvSpan);
    const size_t spans_t = static_cast<size_t>(TA) * sizeof(KvSpan);
    const GpuBuf both_ways = pass_.spans;
    const GpuBuf window = at(pass_.spans, spans_w);
    const GpuBuf tail_full = at(pass_.spans, 2u * spans_w);
    const GpuBuf tail_window = at(pass_.spans, 2u * spans_w + spans_t);
    const GpuBuf tail_pos = at(pass_.pos, static_cast<size_t>(WA) * sizeof(int32_t));
    std::vector<HostPiece> h_in;
    std::vector<CopyPiece> tails;
    for (size_t r = 0u; r < rows.size(); ++r) {
      const size_t base = static_cast<size_t>(plan.base[r]);
      const size_t skip = static_cast<size_t>(rows[r]->tail_start());
      h_in.push_back({rows[r]->host->h.data(), base * h_bytes, rows[r]->rq.n_tokens * h_bytes});
      tails.push_back({(base + skip) * h_bytes, static_cast<size_t>(plan.tail_base[r]) * h_bytes,
                       (rows[r]->rq.n_tokens - skip) * h_bytes});
    }
    auto put = [&](const GpuBuf& dst, const void* src, size_t bytes) {
      const HostPiece p{src, 0u, bytes};
      return gpu_rt_.batch_upload(dst, &p, 1u, err);
    };
    if (!vk_ensure_batch(in_b, b_ops, 8u, err) ||
        !gpu_rt_.batch_upload(pass_.h, h_in.data(), h_in.size(), err) ||
        !put(pass_.pos, plan.pos.data(), plan.pos.size() * sizeof(int32_t)) ||
        !put(tail_pos, plan.tail_pos.data(), plan.tail_pos.size() * sizeof(int32_t)) ||
        !put(both_ways, plan.both_ways.data(), plan.both_ways.size() * sizeof(KvSpan)) ||
        !put(window, plan.window.data(), plan.window.size() * sizeof(KvSpan)) ||
        !put(tail_full, plan.tail_full.data(), plan.tail_full.size() * sizeof(KvSpan)) ||
        !put(tail_window, plan.tail_window.data(), plan.tail_window.size() * sizeof(KvSpan))) {
      return false;
    }

    // Per-layer embeddings: the lower layers' for every word, the upper layers' for the tails only.
    auto ple_part = [&](const GpuBuf& h_src, const std::vector<int32_t>& base, bool is_tail,
                        int32_t words, int32_t lo, int32_t hi, const GpuBuf& dst, int32_t stride) {
      return stretches(words, [&](int32_t m0, int32_t m) {
        std::vector<HostPiece> tok;
        const size_t part = static_cast<size_t>(hi - lo) * ple_bytes;
        rows_in(base, is_tail, m0, m, [&](PackTicket& t, int32_t from, int32_t n, int32_t to) {
          const int32_t first = from + (is_tail ? t.tail_start() : 0);
          for (int32_t w = 0; w < n; ++w) {
            tok.push_back({t.host->ple_tok.data() +
                               (static_cast<size_t>(first + w) * static_cast<size_t>(n_l) +
                                static_cast<size_t>(lo)) *
                                   static_cast<size_t>(arch_.ple_dim),
                           static_cast<size_t>(to + w) * part, part});
          }
        });
        return vk_ensure_batch(in_b, b_ops, 8u, err) &&
               gpu_rt_.batch_upload(slots_[0].sc.ple_tok.vk_buf, tok.data(), tok.size(), err) &&
               vk_mix_ple(at(h_src, static_cast<size_t>(m0) * h_bytes), m, lo, hi,
                          at(dst, static_cast<size_t>(m0) * ple_bytes), stride * arch_.ple_dim, err);
      });
    };
    // The upper layers' slice of the projection is bound at an offset where the device allows it.
    const size_t upper_off = static_cast<size_t>(first_shared) * ple_bytes / sizeof(float) *
                             static_cast<size_t>(arch_.hidden_size) * sizeof(uint16_t);
    const int32_t tail_ple_lo = (upper_off % 256u) == 0u ? first_shared : 0;
    if (arch_.ple_dim > 0 &&
        (!gpu_rt_.batch_copy(pass_.h, pass_.tail_h, tails.data(), tails.size(), err) ||
         !ple_part(pass_.h, plan.base, false, W, 0, first_shared, pass_.ple, ple_w) ||
         !ple_part(pass_.tail_h, plan.tail_base, true, T, tail_ple_lo, n_l, pass_.tail_ple, ple_t))) {
      return false;
    }

    // Lower layers, every word.
    SlotState& work = slots_[0];
    PassView view;
    view.planes = &pass_.planes;
    const bool in_tiles = attention_in_tiles();
    if (in_tiles) view.tiles = &pass_.tiles;
    auto width_of = [&](const std::vector<KvSpan>& spans, int32_t m0, int32_t m) {
      return in_tiles ? widest_group(std::span<const KvSpan>(spans).subspan(static_cast<size_t>(m0), static_cast<size_t>(m)),
                                     16u / static_cast<uint32_t>(arch_.num_attention_heads))
                      : 0u;
    };
    view.kv_words = static_cast<uint32_t>(W);
    for (int32_t i = 0; i < first_shared; ++i) {
      const auto& lw = layers_[static_cast<size_t>(i)];
      const size_t kv_idx = static_cast<size_t>(layer_to_kv_idx_[static_cast<size_t>(i)]);
      const bool lower_ok =
          (!lw.engram.active || stretches(W, [&](int32_t m0, int32_t m) {
             std::vector<HostPiece> e;
             rows_in(plan.base, false, m0, m, [&](PackTicket& t, int32_t from, int32_t n, int32_t to) {
               const size_t row = static_cast<size_t>(lw.engram.gpu_site_idx) * static_cast<size_t>(t.words) +
                                  static_cast<size_t>(from);
               e.push_back({t.host->engram.data() + row * kEngramDim,
                            static_cast<size_t>(to) * kEngramDim * sizeof(float),
                            static_cast<size_t>(n) * kEngramDim * sizeof(float)});
             });
             const GpuBuf h_io = at(pass_.h, static_cast<size_t>(m0) * h_bytes);
             return vk_ensure_batch(in_b, b_ops, 1u, err) &&
                    gpu_rt_.batch_upload(work.sc.engram_e.vk_buf, e.data(), e.size(), err) &&
                    vk_apply_engram_gpu(work, lw.engram, m, work.sc.engram_e.vk_buf, in_b, b_ops, err,
                                        &h_io);
           })) &&
          (!lw.is_full || stretches(W, [&](int32_t m0, int32_t m) {
             return vk_write_full_kv(work, lw, at(pass_.h, static_cast<size_t>(m0) * h_bytes),
                                     at(pass_.pos, static_cast<size_t>(m0) * sizeof(int32_t)), m,
                                     static_cast<uint32_t>(m0), pass_.planes[2][kv_idx],
                                     pass_.planes[3][kv_idx], in_b, b_ops, err) &&
                    (!in_tiles || vk_tile_kv(view, true, static_cast<int32_t>(kv_idx), arch_.global_head_dim, m0, m, err));
           })) &&
          stretches(W, [&](int32_t m0, int32_t m) {
            view.h = at(pass_.h, static_cast<size_t>(m0) * h_bytes);
            view.spans = at(lw.is_full ? both_ways : window, static_cast<size_t>(m0) * sizeof(KvSpan));
            view.width = width_of(lw.is_full ? plan.both_ways : plan.window, m0, m);
            view.ple_first_layer = 0;
            return vk_run_layer(work, i, m, m0, at(pass_.pos, static_cast<size_t>(m0) * sizeof(int32_t)),
                                at(pass_.ple, static_cast<size_t>(m0) * ple_bytes),
                                static_cast<size_t>(ple_w) * static_cast<size_t>(arch_.ple_dim), in_b,
                                b_ops, err, /*skip_kv_write=*/lw.is_full, /*bidir_kv_len=*/0u,
                                /*skip_engram=*/true, /*loop_step=*/0, &view);
          });
      if (!lower_ok) return false;
    }

    // What is read between the halves, then the tails move up.
    std::vector<ReadPiece> mids;
    for (size_t r = 0u; r < rows.size(); ++r) {
      if (!rows[r]->rq.capture_l14_mean) continue;
      const size_t lo = rows[r]->plan.l14_start;
      const size_t bytes = (rows[r]->plan.l14_end - lo) * h_bytes;
      rows[r]->l14_rows.resize(bytes / sizeof(float));
      mids.push_back({rows[r]->l14_rows.data(), (static_cast<size_t>(plan.base[r]) + lo) * h_bytes, bytes});
    }
    if (!vk_ensure_batch(in_b, b_ops, 2u, err) ||
        (!mids.empty() && !gpu_rt_.batch_read(pass_.h, mids.data(), mids.size(), err)) ||
        !gpu_rt_.batch_copy(pass_.h, pass_.tail_h, tails.data(), tails.size(), err)) {
      return false;
    }

    // Upper layers and the final norm, tails only.
    for (int32_t i = first_shared; i < n_l; ++i) {
      const bool full = layers_[static_cast<size_t>(i)].is_full;
      if (!stretches(T, [&](int32_t m0, int32_t m) {
            view.h = at(pass_.tail_h, static_cast<size_t>(m0) * h_bytes);
            view.spans = at(full ? tail_full : tail_window, static_cast<size_t>(m0) * sizeof(KvSpan));
            view.width = width_of(full ? plan.tail_full : plan.tail_window, m0, m);
            view.ple_first_layer = tail_ple_lo;
            return vk_run_layer(work, i, m, m0, at(tail_pos, static_cast<size_t>(m0) * sizeof(int32_t)),
                                at(pass_.tail_ple, static_cast<size_t>(m0) * ple_bytes),
                                static_cast<size_t>(ple_t) * static_cast<size_t>(arch_.ple_dim), in_b,
                                b_ops, err, /*skip_kv_write=*/true, /*bidir_kv_len=*/0u,
                                /*skip_engram=*/true, /*loop_step=*/0, &view);
          })) {
        return false;
      }
    }
    for (PackTicket* t : rows) {
      t->tail_h.resize(static_cast<size_t>(t->n - t->tail_start()) *
                       static_cast<size_t>(arch_.hidden_size));
    }
    if (!stretches(T, [&](int32_t m0, int32_t m) {
          std::vector<ReadPiece> out;
          rows_in(plan.tail_base, true, m0, m, [&](PackTicket& t, int32_t from, int32_t n, int32_t to) {
            out.push_back({t.tail_h.data() + static_cast<size_t>(from) * static_cast<size_t>(arch_.hidden_size),
                           static_cast<size_t>(to) * h_bytes, static_cast<size_t>(n) * h_bytes});
          });
          return vk_ensure_batch(in_b, b_ops, 2u, err) &&
                 gpu_rt_->dispatch_rmsnorm(at(pass_.tail_h, static_cast<size_t>(m0) * h_bytes),
                                           &final_norm_.vk_buf, work.sc.norm.vk_buf,
                                           static_cast<uint32_t>(m),
                                           static_cast<uint32_t>(arch_.hidden_size),
                                           RmsNormMode::ScaledBF16, arch_.rms_norm_eps, err) &&
                 gpu_rt_.batch_read(work.sc.norm.vk_buf, out.data(), out.size(), err);
        })) {
      return false;
    }

    // Rows that will be continued leave their KV in their slot, in the slot's own ring order.
    for (size_t r = 0u; r < rows.size(); ++r) {
      if (rows[r]->keep && !copy_row_kv(*rows[r]->keep, plan.base[r], rows[r]->n, slide_word,
                                        full_word, in_b, b_ops, err)) {
        return false;
      }
    }
    in_b = false;
    b_ops = 0u;
    if (!gpu_rt_.end_and_submit(err)) return false;

    pack_passes_.fetch_add(1u, std::memory_order_relaxed);
    pack_rows_.fetch_add(rows.size(), std::memory_order_relaxed);
    pack_words_run_.fetch_add(static_cast<uint64_t>(W), std::memory_order_relaxed);
    if (rows.size() > pack_most_rows_.load(std::memory_order_relaxed)) {
      pack_most_rows_.store(rows.size(), std::memory_order_relaxed);
    }
    return true;
  }

  bool copy_row_kv(SlotState& to, int32_t base, int32_t n, size_t slide_word, size_t full_word,
                   bool& in_b, uint32_t& b_ops, std::string& err) const {
    using kps::keel::gemma4_vulkan::CopyPiece;
    const int32_t ring = slot_ring_tokens_;
    std::vector<CopyPiece> slide;
    for (int32_t p = std::max(0, n - ring); p < n;) {
      const int32_t run = std::min(n - p, ring - p % ring);
      slide.push_back({static_cast<size_t>(base + p) * slide_word, static_cast<size_t>(p % ring) * slide_word,
                       static_cast<size_t>(run) * slide_word});
      p += run;
    }
    const CopyPiece full{static_cast<size_t>(base) * full_word, 0u, static_cast<size_t>(n) * full_word};
    const std::array<const std::vector<Buffer>*, 4> dst{&to.vk_slide_k, &to.vk_slide_v, &to.vk_full_k,
                                                        &to.vk_full_v};
    for (size_t k = 0u; k < 4u; ++k) {
      for (size_t i = 0u; i < pass_.planes[k].size(); ++i) {
        const bool ok = vk_ensure_batch(in_b, b_ops, 1u, err) &&
                        (k < 2u ? gpu_rt_.batch_copy(pass_.planes[k][i], (*dst[k])[i].vk_buf, slide.data(),
                                                     slide.size(), err)
                                : gpu_rt_.batch_copy(pass_.planes[k][i], (*dst[k])[i].vk_buf, &full, 1u, err));
        if (!ok) return false;
      }
    }
    return true;
  }

  // Per-layer embeddings of layers [lo, hi) for `M` words: the projected hidden states and the
  // token rows waiting in the scratch, mixed and laid out by layer.
  bool vk_mix_ple(const GpuBuf& h_in, int32_t M, int32_t lo, int32_t hi, const GpuBuf& dst,
                  int32_t stride_f32, std::string& err) const {
    using kps::keel::gemma4_vulkan::ElementwiseMode;
    using kps::keel::gemma4_vulkan::GemmDtype;
    using kps::keel::gemma4_vulkan::RmsNormMode;
    const auto& sc = slots_[0].sc;
    const uint32_t um = static_cast<uint32_t>(M);
    const uint32_t n_part = static_cast<uint32_t>(hi - lo);
    const uint32_t ple_d = static_cast<uint32_t>(arch_.ple_dim);
    const uint32_t h = static_cast<uint32_t>(arch_.hidden_size);
    const uint32_t count = um * n_part * ple_d;
    GpuBuf proj = ple_model_proj_.vk_buf;
    proj.offset += static_cast<uint64_t>(lo) * ple_d * h * sizeof(uint16_t);
    const auto scaled_add = [&](const GpuBuf& a, const GpuBuf& b, const GpuBuf& to, float scale) {
      return gpu_rt_->dispatch_elementwise(a, &b, to, count, ElementwiseMode::ScaledResidualAdd, scale,
                                           0.0f, err);
    };
    return gpu_rt_->dispatch_gemm(proj, h_in, nullptr, sc.ple_ctx.vk_buf, n_part * ple_d, h, um,
                                  ple_model_proj_dtype(),
                                  n_part * ple_d, err) &&
           scaled_add(scratch_zero_.vk_buf, sc.ple_ctx.vk_buf, sc.ple_tmp.vk_buf,
                      1.0f / std::sqrt(static_cast<float>(h))) &&
           gpu_rt_->dispatch_rmsnorm(sc.ple_tmp.vk_buf, &ple_proj_norm_.vk_buf, sc.ple_ctx.vk_buf,
                                     um * n_part, ple_d, RmsNormMode::ScaledBF16, arch_.rms_norm_eps,
                                     err) &&
           scaled_add(sc.ple_ctx.vk_buf, sc.ple_tok.vk_buf, sc.ple_tmp.vk_buf, 1.0f) &&
           scaled_add(scratch_zero_.vk_buf, sc.ple_tmp.vk_buf, sc.ple_ctx.vk_buf,
                      1.0f / std::sqrt(2.0f)) &&
           gpu_rt_->dispatch_layout_ops(sc.ple_ctx.vk_buf, nullptr, dst, 0u, um, n_part, ple_d,
                                        static_cast<uint32_t>(stride_f32), 0u, count, err);
  }

  // 100% GPU-resident fast path for `bidirectional_full` when the entire sequence fits in one
  // prefill chunk (`n_tokens <= chunk_max`): uploads h/pos/engram_e/ple_tok ONCE before layer 0,
  // keeps hidden states GPU-resident across all 35 layers (0 host touches across layers 0..34
  // except optional L14 mean capture or multi-pass upper_loop feedback), and downloads final output ONCE.
  bool prefill_and_eval_bidir_full_gpu_resident(
      SlotState& sl,
      const uint32_t* token_ids,
      const float* const* mm_embeds,
      int32_t n_tokens,
      int32_t loop_passes,
      Gemma4ForwardResult& out,
      std::string& err,
      const bool* cancel_flag,
      const std::function<bool()>& cancel_cb,
      const float* xval_feats,
      int32_t span_options_start,
      std::vector<float>* out_span_h_tail,
      bool capture_l14_mean,
      size_t l14_pool_start,
      size_t l14_pool_end) {
    using kps::keel::gemma4_vulkan::ElementwiseMode;
    using kps::keel::gemma4_vulkan::GemmDtype;
    using kps::keel::gemma4_vulkan::RmsNormMode;

    if ((cancel_flag && *cancel_flag) || (cancel_cb && cancel_cb())) {
      err = "Gemma4Engine: cancelled during bidir embed";
      return false;
    }
    if (!gather_chunk_inputs(sl, token_ids, mm_embeds, n_tokens, err, xval_feats, 0u)) {
      return false;
    }

    const int32_t h = arch_.hidden_size;
    const int32_t n_l = arch_.num_hidden_layers;
    const int32_t first_shared = arch_.first_kv_shared_layer();
    const int32_t ple_d = arch_.ple_dim;
    const float eps = arch_.rms_norm_eps;
    const uint32_t un = static_cast<uint32_t>(n_tokens);
    const size_t h_seq_bytes = static_cast<size_t>(n_tokens) * static_cast<size_t>(h) * sizeof(float);

    DeviceTurn turn(*this);

    std::vector<int32_t> pos_arr(static_cast<size_t>(n_tokens));
    for (int32_t m = 0; m < n_tokens; ++m) pos_arr[static_cast<size_t>(m)] = m;
    if (!gpu_rt_->upload(sl.sc.h.vk_buf, sl.sc.vk_host_h.data(), h_seq_bytes, 0u, err) ||
        !gpu_rt_->upload(sl.sc.vk_pos_buf.vk_buf, pos_arr.data(),
                         static_cast<size_t>(n_tokens) * sizeof(int32_t), 0u, err)) {
      return false;
    }

    bool in_b = false;
    uint32_t b_ops = 0u;
    auto flush_batch = [&]() -> bool {
      if (!in_b) return true;
      in_b = false;
      b_ops = 0u;
      return gpu_rt_->end_and_submit(err);
    };

    // Pre-gather & upload ALL active lower Engram table rows ONCE before `begin_batch()` so
    // PLE + layers 0..first_shared-1 run with zero redundant gathers (and zero host round-trips
    // on `engram.v1`/`v2`, or GPU-accelerated `W_K`/`W_V` projections on `engram.v3`).
    const bool use_gpu_engram_v3 =
        (engram_version_ == 3 && num_engram_sites_ > 0 && sl.sc.engram_e.vk_buf.valid());
    const bool use_gpu_engram =
        (engram_version_ != 3 && num_engram_sites_ > 0 && gpu_rt_.has_engram_gate() &&
         sl.sc.engram_e.vk_buf.valid());
    const size_t engram_dim =
        std::max<size_t>(max_engram_slice_dim_, static_cast<size_t>(kEngramDim));
    const size_t engram_site_stride_f32 =
        (((static_cast<size_t>(n_tokens) * engram_dim) + 63u) / 64u) * 64u;
    if (use_gpu_engram || use_gpu_engram_v3) {
      int32_t max_lower_site = -1;
      for (int32_t i = 0; i < first_shared; ++i) {
        const auto& eg = layers_[static_cast<size_t>(i)].engram;
        if (eg.active && eg.gpu_site_idx >= 0) {
          max_lower_site = std::max(max_lower_site, eg.gpu_site_idx);
        }
      }
      if (max_lower_site >= 0) {
        const size_t need_elems =
            static_cast<size_t>(max_lower_site + 1) * engram_site_stride_f32;
        if (sl.sc.vk_host_engram_e.size() < need_elems) {
          sl.sc.vk_host_engram_e.resize(need_elems);
        }
        if (use_gpu_engram_v3) {
          auto tok_at = [&](int32_t ap) -> uint32_t {
            return (ap >= 0 && static_cast<size_t>(ap) < sl.token_history.size())
                       ? sl.token_history[static_cast<size_t>(ap)]
                       : 0u;
          };
          std::vector<float> e_tmp;
          for (int32_t i = 0; i < first_shared; ++i) {
            const auto& eg = layers_[static_cast<size_t>(i)].engram;
            if (eg.active && eg.gpu_site_idx >= 0) {
              int32_t lead = 0;
              if (!gather_engram_v3_embeddings_host(0, n_tokens, tok_at, eg, lead, e_tmp, err)) {
                return false;
              }
              float* dst = sl.sc.vk_host_engram_e.data() +
                           static_cast<size_t>(eg.gpu_site_idx) * engram_site_stride_f32;
              std::memcpy(dst, e_tmp.data(), e_tmp.size() * sizeof(float));
            }
          }
        } else {
          std::vector<EngramTriple> triples;
          build_slot_engram_triples(sl.token_history, 0, n_tokens, triples);
          for (int32_t i = 0; i < first_shared; ++i) {
            const auto& eg = layers_[static_cast<size_t>(i)].engram;
            if (eg.active && eg.gpu_site_idx >= 0) {
              float* dst = sl.sc.vk_host_engram_e.data() +
                           static_cast<size_t>(eg.gpu_site_idx) * engram_site_stride_f32;
              if (!gather_engram_embeddings_host(triples.data(), n_tokens, eg, dst, err)) {
                return false;
              }
            }
          }
        }
        if (!gpu_rt_->upload(sl.sc.engram_e.vk_buf, sl.sc.vk_host_engram_e.data(),
                             need_elems * sizeof(float), 0u, err)) {
          return false;
        }
      }
    }

    size_t ple_layer_stride_f32 = 0u;
    if (ple_d > 0) {
      const size_t ple_count =
          static_cast<size_t>(n_tokens) * static_cast<size_t>(n_l) * static_cast<size_t>(ple_d);
      ple_layer_stride_f32 =
          ((static_cast<size_t>(n_tokens) * static_cast<size_t>(ple_d) + 63u) / 64u) * 64u;
      const float inv_sqrt_h = 1.0f / std::sqrt(static_cast<float>(h));
      const float inv_sqrt_2 = 1.0f / std::sqrt(2.0f);
      if (!gpu_rt_->upload(sl.sc.ple_tok.vk_buf, sl.sc.vk_host_ple_tok.data(),
                           ple_count * sizeof(float), 0u, err) ||
          !vk_ensure_batch(in_b, b_ops, 8u, err) ||
          !gpu_rt_->dispatch_gemm(ple_model_proj_.vk_buf, sl.sc.h.vk_buf, nullptr,
                                  sl.sc.ple_ctx.vk_buf, static_cast<uint32_t>(n_l * ple_d),
                                  static_cast<uint32_t>(h), un,
                                  ple_model_proj_dtype(),
                                  static_cast<uint32_t>(n_l * ple_d), err) ||
          !gpu_rt_->dispatch_elementwise(scratch_zero_.vk_buf, &sl.sc.ple_ctx.vk_buf,
                                         sl.sc.ple_tmp.vk_buf, static_cast<uint32_t>(ple_count),
                                         ElementwiseMode::ScaledResidualAdd, inv_sqrt_h, 0.0f,
                                         err) ||
          !gpu_rt_->dispatch_rmsnorm(sl.sc.ple_tmp.vk_buf, &ple_proj_norm_.vk_buf,
                                     sl.sc.ple_ctx.vk_buf, static_cast<uint32_t>(n_tokens * n_l),
                                     static_cast<uint32_t>(ple_d), RmsNormMode::ScaledBF16, eps,
                                     err) ||
          !gpu_rt_->dispatch_elementwise(sl.sc.ple_ctx.vk_buf, &sl.sc.ple_tok.vk_buf,
                                         sl.sc.ple_tmp.vk_buf, static_cast<uint32_t>(ple_count),
                                         ElementwiseMode::ScaledResidualAdd, 1.0f, 0.0f, err) ||
          !gpu_rt_->dispatch_elementwise(scratch_zero_.vk_buf, &sl.sc.ple_tmp.vk_buf,
                                         sl.sc.ple_ctx.vk_buf, static_cast<uint32_t>(ple_count),
                                         ElementwiseMode::ScaledResidualAdd, inv_sqrt_2, 0.0f,
                                         err)) {
        (void)flush_batch();
        return false;
      }
      if (gpu_rt_.has_layout_ops()) {
        if (!gpu_rt_->dispatch_layout_ops(
                sl.sc.ple_ctx.vk_buf, nullptr, sl.sc.ple_all.vk_buf, 0u, un,
                static_cast<uint32_t>(n_l), static_cast<uint32_t>(ple_d),
                static_cast<uint32_t>(ple_layer_stride_f32), 0u,
                static_cast<uint32_t>(ple_count), err)) {
          (void)flush_batch();
          return false;
        }
      } else {
        if (!flush_batch() ||
            !gpu_rt_->download(sl.sc.vk_host_ple_tmp.data(), sl.sc.ple_ctx.vk_buf,
                               ple_count * sizeof(float), 0u, err)) {
          return false;
        }
        std::fill(sl.sc.vk_host_ple_all.begin(),
                  sl.sc.vk_host_ple_all.begin() + static_cast<size_t>(n_l) * ple_layer_stride_f32,
                  0.0f);
        for (int32_t m = 0; m < n_tokens; ++m) {
          for (int32_t li = 0; li < n_l; ++li) {
            const float* src_p =
                sl.sc.vk_host_ple_tmp.data() +
                (static_cast<size_t>(m) * static_cast<size_t>(n_l) + static_cast<size_t>(li)) *
                    static_cast<size_t>(ple_d);
            float* dst_p = sl.sc.vk_host_ple_all.data() +
                           static_cast<size_t>(li) * ple_layer_stride_f32 +
                           static_cast<size_t>(m) * static_cast<size_t>(ple_d);
            std::memcpy(dst_p, src_p, static_cast<size_t>(ple_d) * sizeof(float));
          }
        }
        if (!gpu_rt_->upload(sl.sc.ple_all.vk_buf, sl.sc.vk_host_ple_all.data(),
                             static_cast<size_t>(n_l) * ple_layer_stride_f32 * sizeof(float), 0u,
                             err)) {
          return false;
        }
      }
    }

    // Lower KV-producing layers 0..first_shared-1: 100% GPU-resident!
    for (int32_t i = 0; i < first_shared; ++i) {
      if ((cancel_flag && *cancel_flag) || (cancel_cb && cancel_cb())) {
        (void)flush_batch();
        err = "Gemma4Engine: cancelled during bidir layer";
        return false;
      }
      const auto& lw = layers_[static_cast<size_t>(i)];
      if (lw.engram.active) {
        if (lw.engram.version == 3) {
          if (use_gpu_engram_v3 && lw.engram.gpu_site_idx >= 0) {
            auto e_view = sl.sc.engram_e.vk_buf;
            e_view.offset += static_cast<uint64_t>(lw.engram.gpu_site_idx) *
                             static_cast<uint64_t>(engram_site_stride_f32) * sizeof(float);
            if (!vk_apply_engram_v3_gpu(sl, lw.engram, /*pos_start=*/0, n_tokens, /*loop_step=*/0,
                                        &e_view, in_b, b_ops, err)) {
              (void)flush_batch();
              return false;
            }
          } else {
            if (!flush_batch() ||
                !gpu_rt_->download(sl.sc.vk_host_h.data(), sl.sc.h.vk_buf, h_seq_bytes, 0u, err) ||
                !apply_slot_engram_host(sl.sc.vk_host_h.data(), sl.token_history, 0, n_tokens,
                                        lw.engram, h, eps, 0, err) ||
                !gpu_rt_->upload(sl.sc.h.vk_buf, sl.sc.vk_host_h.data(), h_seq_bytes, 0u, err)) {
              return false;
            }
          }
        } else if (use_gpu_engram && lw.engram.gpu_site_idx >= 0) {
          auto e_view = sl.sc.engram_e.vk_buf;
          e_view.offset += static_cast<uint64_t>(lw.engram.gpu_site_idx) *
                           static_cast<uint64_t>(engram_site_stride_f32) * sizeof(float);
          if (!vk_apply_engram_gpu(sl, lw.engram, n_tokens, e_view, in_b, b_ops, err)) {
            (void)flush_batch();
            return false;
          }
        } else {
          if (!flush_batch() ||
              !gpu_rt_->download(sl.sc.vk_host_h.data(), sl.sc.h.vk_buf, h_seq_bytes, 0u, err) ||
              !apply_slot_engram_host(sl.sc.vk_host_h.data(), sl.token_history, 0, n_tokens,
                                      lw.engram, h, eps, 0, err) ||
              !gpu_rt_->upload(sl.sc.h.vk_buf, sl.sc.vk_host_h.data(), h_seq_bytes, 0u, err)) {
            return false;
          }
        }
      }
      if (lw.is_full) {
        // Pass 1: write K & V (+ optional kv_unshare_upper) directly from GPU-resident h & pos.
        const int32_t kv_idx = layer_to_kv_idx_[static_cast<size_t>(i)];
        if (!vk_write_full_kv(sl, lw, sl.sc.h.vk_buf, sl.sc.vk_pos_buf.vk_buf, n_tokens, 0u,
                              sl.vk_full_k[static_cast<size_t>(kv_idx)].vk_buf,
                              sl.vk_full_v[static_cast<size_t>(kv_idx)].vk_buf, in_b, b_ops, err)) {
          (void)flush_batch();
          return false;
        }
        if (kv_unshare_active_ && i == last_full_src_) {
          if (!vk_write_kv_unshare_upper(
                  sl.sc.norm.vk_buf, sl.sc.k.vk_buf, sl.sc.v.vk_buf,
                  sl.sc.kv_unshare_mid.vk_buf, sl.sc.kv_unshare_tmp.vk_buf,
                  sl.sc.k_norm.vk_buf, sl.sc.v_norm.vk_buf, sl.sc.vk_pos_buf.vk_buf,
                  [&](int32_t kvi) -> const auto& { return sl.vk_full_k[static_cast<size_t>(kvi)].vk_buf; },
                  [&](int32_t kvi) -> const auto& { return sl.vk_full_v[static_cast<size_t>(kvi)].vk_buf; },
                  n_tokens, 0u, in_b, b_ops, err)) {
            (void)flush_batch();
            return false;
          }
        }
      }
      // Pass 2 (full: skip_kv_write + bidir_kv_len=n_tokens) or single pass (sliding: causal).
      if (!vk_run_layer(sl, i, n_tokens, 0, sl.sc.vk_pos_buf.vk_buf, sl.sc.ple_all.vk_buf,
                        ple_layer_stride_f32, in_b, b_ops, err,
                        /*skip_kv_write=*/lw.is_full,
                        /*bidir_kv_len=*/lw.is_full ? un : 0u,
                        /*skip_engram=*/true)) {
        (void)flush_batch();
        return false;
      }
    }

    if (capture_l14_mean) {
      if (!flush_batch()) return false;
      const size_t n_u = static_cast<size_t>(n_tokens);
      const size_t lo = (l14_pool_end > l14_pool_start && l14_pool_end <= n_u) ? l14_pool_start : 0u;
      const size_t hi = (l14_pool_end > l14_pool_start && l14_pool_end <= n_u) ? l14_pool_end : n_u;
      const size_t n_rows = hi - lo;
      if (!gpu_rt_->download(sl.sc.vk_host_h.data(), sl.sc.h.vk_buf,
                             n_rows * static_cast<size_t>(h) * sizeof(float),
                             lo * static_cast<size_t>(h) * sizeof(float), err)) {
        return false;
      }
      compute_l14_mean_from_seq(sl.sc.vk_host_h.data(), static_cast<int32_t>(n_rows), h, 0u, n_rows,
                                out.l14_mean_hidden);
    }

    // Upper KV-shared layers first_shared..n_l-1: unified GPU-resident path for BOTH
    // choice_span tail `[span_options_start..n_tokens)` and single final token `[n_tokens-1]`.
    const bool is_span = (span_options_start >= 0 && out_span_h_tail != nullptr);
    const int32_t tail_start = is_span ? span_options_start : (n_tokens - 1);
    const int32_t tail_k = n_tokens - tail_start;
    const size_t tail_h_bytes = static_cast<size_t>(tail_k) * static_cast<size_t>(h) * sizeof(float);

    // 1. Slice h[tail_start .. tail_start + tail_k) -> h[0 .. tail_k) on GPU (zero PCIe when aligned).
    if (tail_start > 0) {
      const uint64_t h_off_bytes =
          static_cast<uint64_t>(tail_start) * static_cast<uint64_t>(h) * sizeof(float);
      if (!gpu_rt_.is_vulkan() || (h_off_bytes % 256u) == 0u) {
        auto h_src_view = sl.sc.h.vk_buf;
        h_src_view.offset += h_off_bytes;
        const uint32_t tail_h_elems = static_cast<uint32_t>(tail_k * h);
        if (!vk_ensure_batch(in_b, b_ops, 2u, err) ||
            !gpu_rt_->dispatch_elementwise(scratch_zero_.vk_buf, &h_src_view, sl.sc.h2.vk_buf,
                                           tail_h_elems, ElementwiseMode::ScaledResidualAdd, 1.0f,
                                           0.0f, err) ||
            !gpu_rt_->dispatch_elementwise(scratch_zero_.vk_buf, &sl.sc.h2.vk_buf, sl.sc.h.vk_buf,
                                           tail_h_elems, ElementwiseMode::ScaledResidualAdd, 1.0f,
                                           0.0f, err)) {
          (void)flush_batch();
          return false;
        }
      } else {
        if (!flush_batch() ||
            !gpu_rt_->download(sl.sc.vk_host_h.data(), sl.sc.h.vk_buf, tail_h_bytes, h_off_bytes,
                               err) ||
            !gpu_rt_->upload(sl.sc.h.vk_buf, sl.sc.vk_host_h.data(), tail_h_bytes, 0u, err)) {
          return false;
        }
      }
    }

    // 2. Slice pos_buf for [tail_start .. n_tokens) (zero PCIe on CUDA or 256B-aligned Vulkan).
    auto pos_up_buf = sl.sc.vk_pos_buf.vk_buf;
    const uint64_t pos_off_bytes = static_cast<uint64_t>(tail_start) * sizeof(int32_t);
    if (!gpu_rt_.is_vulkan() || (pos_off_bytes % 256u) == 0u) {
      pos_up_buf.offset += pos_off_bytes;
    } else {
      if (!flush_batch()) return false;
      if (tail_k == 1) {
        const int32_t p_val = tail_start;
        if (!gpu_rt_->upload(sl.sc.vk_pos_up_buf.vk_buf, &p_val, sizeof(int32_t), 0u, err)) {
          return false;
        }
        pos_up_buf = sl.sc.vk_pos_up_buf.vk_buf;
      } else {
        if (!gpu_rt_->upload(sl.sc.vk_pos_buf.vk_buf, pos_arr.data() + tail_start,
                             static_cast<size_t>(tail_k) * sizeof(int32_t), 0u, err)) {
          return false;
        }
        pos_up_buf = sl.sc.vk_pos_buf.vk_buf;
      }
    }

    // 3. Slice ple_all for [tail_start .. n_tokens) (zero PCIe on CUDA or 256B-aligned Vulkan).
    auto ple_up_buf = sl.sc.ple_all.vk_buf;
    size_t ple_up_stride_f32 = ple_layer_stride_f32;
    if (ple_d > 0 && tail_start > 0) {
      const uint64_t ple_off_bytes =
          static_cast<uint64_t>(tail_start) * static_cast<uint64_t>(ple_d) * sizeof(float);
      if (!gpu_rt_.is_vulkan() || (ple_off_bytes % 256u) == 0u) {
        ple_up_buf.offset += ple_off_bytes;
      } else {
        // Rare tiny-model Vulkan fallback where tail_start * ple_d * 4 is not 256B-aligned.
        const size_t ple_count =
            static_cast<size_t>(n_tokens) * static_cast<size_t>(n_l) * static_cast<size_t>(ple_d);
        if (!flush_batch() ||
            !gpu_rt_->download(sl.sc.vk_host_ple_tmp.data(), sl.sc.ple_ctx.vk_buf,
                               ple_count * sizeof(float), 0u, err)) {
          return false;
        }
        ple_up_stride_f32 =
            ((static_cast<size_t>(tail_k) * static_cast<size_t>(ple_d) + 63u) / 64u) * 64u;
        std::fill(sl.sc.vk_host_ple_all.begin(),
                  sl.sc.vk_host_ple_all.begin() + static_cast<size_t>(n_l) * ple_up_stride_f32,
                  0.0f);
        for (int32_t m = 0; m < tail_k; ++m) {
          for (int32_t li = 0; li < n_l; ++li) {
            const float* src_p = sl.sc.vk_host_ple_tmp.data() +
                                 (static_cast<size_t>(tail_start + m) * static_cast<size_t>(n_l) +
                                  static_cast<size_t>(li)) *
                                     static_cast<size_t>(ple_d);
            float* dst_p = sl.sc.vk_host_ple_all.data() +
                           static_cast<size_t>(li) * ple_up_stride_f32 +
                           static_cast<size_t>(m) * static_cast<size_t>(ple_d);
            std::memcpy(dst_p, src_p, static_cast<size_t>(ple_d) * sizeof(float));
          }
        }
        if (!gpu_rt_->upload(sl.sc.ple_all.vk_buf, sl.sc.vk_host_ple_all.data(),
                             static_cast<size_t>(n_l) * ple_up_stride_f32 * sizeof(float), 0u,
                             err)) {
          return false;
        }
        ple_up_buf = sl.sc.ple_all.vk_buf;
      }
    }

    // 4. Run all upper layers first_shared..n_l-1 + final_norm GPU-resident in ONE batch!
    return vk_run_upper_tail_and_final_norm(
        sl, tail_start, tail_k, is_span, loop_passes, pos_up_buf, ple_up_buf, ple_up_stride_f32,
        in_b, b_ops, out, out_span_h_tail, err);
  }
#endif

  // Exact full-sequence prefill for `bidirectional_full` Gemma-4 models (global full_attention
  // layers attend bidirectionally across [0, n_tokens); sliding local layers remain causal).
  // Uses the 100% GPU-resident fast path whenever `n_tokens <= prefill_chunk_size`, and falls back
  // to constant-VRAM chunked prefill for longer sequences.
  bool prefill_and_eval_bidir_full(
      SlotState& sl,
      const uint32_t* token_ids,
      const float* const* mm_embeds,
      int32_t n_tokens,
      int32_t loop_passes,
      Gemma4ForwardResult& out,
      std::string& err,
      const bool* cancel_flag,
      const std::function<bool()>& cancel_cb,
      const float* xval_feats = nullptr,
      int32_t span_options_start = -1,
      std::vector<float>* out_span_h_tail = nullptr,
      bool capture_l14_mean = false,
      size_t l14_pool_start = 0u,
      size_t l14_pool_end = 0u) {
    const int32_t chunk_max = std::max(1, opts_.prefill_chunk_size);
#if ANNUL_HAS_GEMMA4_GPU_RT
    if (is_gpu_rt() && n_tokens <= chunk_max) {
      return prefill_and_eval_bidir_full_gpu_resident(
          sl, token_ids, mm_embeds, n_tokens, loop_passes, out, err, cancel_flag, cancel_cb,
          xval_feats, span_options_start, out_span_h_tail, capture_l14_mean, l14_pool_start,
          l14_pool_end);
    }
#endif
    const int32_t h = arch_.hidden_size;
    const int32_t n_l = arch_.num_hidden_layers;
    const int32_t first_shared = arch_.first_kv_shared_layer();
    const int32_t ple_d = arch_.ple_dim;
    const int32_t n_kv_full = arch_.full_kv_heads();
    const float eps = arch_.rms_norm_eps;
    const size_t u_tok = static_cast<size_t>(n_tokens);

    std::vector<float> h_seq(u_tok * static_cast<size_t>(h));
    // Layer-major PLE cache `[n_l][n_tokens * ple_d]` when PLE is active.
    std::vector<std::vector<float>> ple_by_layer;
    if (ple_d > 0) {
      ple_by_layer.resize(static_cast<size_t>(n_l));
      for (int32_t li = 0; li < n_l; ++li) {
        ple_by_layer[static_cast<size_t>(li)].resize(u_tok * static_cast<size_t>(ple_d));
      }
    }

    // 1. Gather embeddings & compute per-layer PLE across all chunks.
    for (int32_t c = 0; c < n_tokens; c += chunk_max) {
      if ((cancel_flag && *cancel_flag) || (cancel_cb && cancel_cb())) {
        err = "Gemma4Engine: cancelled during bidir embed";
        return false;
      }
      const int32_t cur_m = std::min(chunk_max, n_tokens - c);
      if (!gather_chunk_inputs(sl, token_ids + c, mm_embeds + c, cur_m, err,
                               xval_feats, static_cast<size_t>(c))) {
        return false;
      }
      const float* h_src =
#if ANNUL_HAS_GEMMA4_GPU_RT
          is_gpu_rt() ? sl.sc.vk_host_h.data() :
#endif
                      sl.sc.h.f32();
      std::memcpy(h_seq.data() + static_cast<size_t>(c) * h, h_src,
                  static_cast<size_t>(cur_m * h) * sizeof(float));
      if (ple_d > 0) {
        const float* ple_tok_src =
#if ANNUL_HAS_GEMMA4_GPU_RT
            is_gpu_rt() ? sl.sc.vk_host_ple_tok.data() :
#endif
                        sl.sc.ple_tok.f32();
        const float inv_sqrt_h = 1.0f / std::sqrt(static_cast<float>(h));
        const float inv_sqrt_2 = 1.0f / std::sqrt(2.0f);
        std::vector<float> ple_ctx(static_cast<size_t>(cur_m) * n_l * ple_d);
#if ANNUL_HAS_GEMMA4_GPU_RT
        if (is_gpu_rt()) {
          using kps::keel::gemma4_vulkan::ElementwiseMode;
          using kps::keel::gemma4_vulkan::GemmDtype;
          using kps::keel::gemma4_vulkan::RmsNormMode;
          DeviceTurn turn(*this);
          const size_t ple_count = static_cast<size_t>(cur_m) * n_l * ple_d;
          bool in_b = false;
          uint32_t b_ops = 0u;
          if (!gpu_rt_->upload(sl.sc.h.vk_buf, h_src,
                               static_cast<size_t>(cur_m * h) * sizeof(float), 0u, err) ||
              !gpu_rt_->upload(sl.sc.ple_tok.vk_buf, ple_tok_src,
                               ple_count * sizeof(float), 0u, err) ||
              !vk_ensure_batch(in_b, b_ops, 8u, err) ||
              !gpu_rt_->dispatch_gemm(ple_model_proj_.vk_buf, sl.sc.h.vk_buf, nullptr,
                                      sl.sc.ple_ctx.vk_buf, static_cast<uint32_t>(n_l * ple_d),
                                      static_cast<uint32_t>(h), static_cast<uint32_t>(cur_m),
                                      ple_model_proj_dtype(),
                                      static_cast<uint32_t>(n_l * ple_d), err) ||
              !gpu_rt_->dispatch_elementwise(scratch_zero_.vk_buf, &sl.sc.ple_ctx.vk_buf,
                                             sl.sc.ple_tmp.vk_buf, static_cast<uint32_t>(ple_count),
                                             ElementwiseMode::ScaledResidualAdd, inv_sqrt_h, 0.0f,
                                             err) ||
              !gpu_rt_->dispatch_rmsnorm(sl.sc.ple_tmp.vk_buf, &ple_proj_norm_.vk_buf,
                                         sl.sc.ple_ctx.vk_buf, static_cast<uint32_t>(cur_m * n_l),
                                         static_cast<uint32_t>(ple_d), RmsNormMode::ScaledBF16, eps,
                                         err) ||
              !gpu_rt_->dispatch_elementwise(sl.sc.ple_ctx.vk_buf, &sl.sc.ple_tok.vk_buf,
                                             sl.sc.ple_tmp.vk_buf, static_cast<uint32_t>(ple_count),
                                             ElementwiseMode::ScaledResidualAdd, 1.0f, 0.0f, err) ||
              !gpu_rt_->dispatch_elementwise(scratch_zero_.vk_buf, &sl.sc.ple_tmp.vk_buf,
                                             sl.sc.ple_ctx.vk_buf, static_cast<uint32_t>(ple_count),
                                             ElementwiseMode::ScaledResidualAdd, inv_sqrt_2, 0.0f,
                                             err) ||
              !gpu_rt_->end_and_submit(err) ||
              !gpu_rt_->download(ple_ctx.data(), sl.sc.ple_ctx.vk_buf,
                                 ple_count * sizeof(float), 0u, err)) {
            return false;
          }
        } else
#endif
        {
          detail::matmul_bf16_host(h_src, ple_model_proj_.bf16(), ple_ctx.data(),
                                   cur_m, n_l * ple_d, h, opts_.cpu_threads);
          detail::rmsnorm_f32_host(ple_ctx.data(), ple_proj_norm_.bf16(), ple_ctx.data(),
                                   cur_m * n_l, ple_d, eps, inv_sqrt_h);
          const size_t n_tot = static_cast<size_t>(cur_m) * n_l * ple_d;
          for (size_t k = 0; k < n_tot; ++k) ple_ctx[k] = (ple_ctx[k] + ple_tok_src[k]) * inv_sqrt_2;
        }
        for (int32_t m = 0; m < cur_m; ++m) {
          for (int32_t li = 0; li < n_l; ++li) {
            const float* src_p =
                ple_ctx.data() + (static_cast<size_t>(m) * n_l + li) * static_cast<size_t>(ple_d);
            float* dst_p =
                ple_by_layer[static_cast<size_t>(li)].data() +
                static_cast<size_t>(c + m) * static_cast<size_t>(ple_d);
            std::memcpy(dst_p, src_p, static_cast<size_t>(ple_d) * sizeof(float));
          }
        }
      }
    }

#if ANNUL_HAS_GEMMA4_GPU_RT
    if (is_gpu_rt()) {
      using kps::keel::gemma4_vulkan::ElementwiseMode;
      using kps::keel::gemma4_vulkan::RmsNormMode;
      using kps::keel::gemma4_vulkan::RopeMode;
      DeviceTurn turn(*this);

      for (int32_t i = 0; i < first_shared; ++i) {
        if ((cancel_flag && *cancel_flag) || (cancel_cb && cancel_cb())) {
          err = "Gemma4Engine: cancelled during bidir layer";
          return false;
        }
        const auto& lw = layers_[static_cast<size_t>(i)];
        if (lw.engram.active) {
          if (!apply_slot_engram_host(h_seq.data(), sl.token_history, 0, n_tokens, lw.engram, h,
                                      eps, 0, err)) {
            return false;
          }
        }
        if (lw.is_full) {
          const int32_t hd = lw.head_dim;
          const int32_t kv_idx = layer_to_kv_idx_[static_cast<size_t>(i)];
          const auto& kv_k = sl.vk_full_k[static_cast<size_t>(kv_idx)].vk_buf;
          const auto& kv_v = sl.vk_full_v[static_cast<size_t>(kv_idx)].vk_buf;
          const float theta = arch_.full_rope.theta;
          const float p_rot = arch_.full_rope.partial_rotary_factor;
          const uint32_t rot_dim =
              static_cast<uint32_t>(std::max(2, static_cast<int32_t>(std::lround(hd * p_rot))));
          // Pass 1: write K & V for all [0, n_tokens) into full KV cache.
          for (int32_t c = 0; c < n_tokens; c += chunk_max) {
            const int32_t cur_m = std::min(chunk_max, n_tokens - c);
            const uint32_t um = static_cast<uint32_t>(cur_m);
            std::vector<int32_t> pos_arr(static_cast<size_t>(cur_m));
            for (int32_t m = 0; m < cur_m; ++m) pos_arr[static_cast<size_t>(m)] = c + m;
            bool in_b = false;
            uint32_t b_ops = 0u;
            if (!gpu_rt_->upload(sl.sc.h.vk_buf, h_seq.data() + static_cast<size_t>(c) * h,
                                 static_cast<size_t>(cur_m * h) * sizeof(float), 0u, err) ||
                !gpu_rt_->upload(sl.sc.vk_pos_buf.vk_buf, pos_arr.data(),
                                 static_cast<size_t>(cur_m) * sizeof(int32_t), 0u, err) ||
                !vk_ensure_batch(in_b, b_ops, 16u, err) ||
                !gpu_rt_->dispatch_rmsnorm(sl.sc.h.vk_buf, &lw.input_ln.vk_buf,
                                           sl.sc.norm.vk_buf, um, static_cast<uint32_t>(h),
                                           RmsNormMode::ScaledBF16, eps, err) ||
                !vk_linear(sl.sc.norm.vk_buf, lw.k_proj, sl.sc.k.vk_buf, cur_m, err) ||
                !gpu_rt_->dispatch_rmsnorm(sl.sc.k.vk_buf, &lw.k_norm.vk_buf,
                                           sl.sc.k_norm.vk_buf,
                                           um * static_cast<uint32_t>(n_kv_full),
                                           static_cast<uint32_t>(hd), RmsNormMode::ScaledBF16, eps,
                                           err) ||
                !gpu_rt_->dispatch_rope(sl.sc.k_norm.vk_buf, sl.sc.vk_pos_buf.vk_buf, um,
                                        static_cast<uint32_t>(n_kv_full), static_cast<uint32_t>(hd),
                                        rot_dim, RopeMode::Proportional, theta, err) ||
                !vk_linear(sl.sc.norm.vk_buf, lw.k_eq_v ? lw.k_proj : lw.v_proj, sl.sc.v.vk_buf, cur_m, err) ||
                !gpu_rt_->dispatch_rmsnorm(sl.sc.v.vk_buf, nullptr, sl.sc.v_norm.vk_buf,
                                           um * static_cast<uint32_t>(n_kv_full),
                                           static_cast<uint32_t>(hd), RmsNormMode::Unscaled, eps,
                                           err) ||
                !gpu_rt_->dispatch_kv_write_fp16(sl.sc.k_norm.vk_buf, sl.sc.v_norm.vk_buf,
                                                 kv_k, kv_v, um, static_cast<uint32_t>(n_kv_full),
                                                 static_cast<uint32_t>(hd),
                                                 static_cast<uint32_t>(c), 0u, err)) {
              return false;
            }
            if (kv_unshare_active_ && i == last_full_src_) {
              if (!vk_write_kv_unshare_upper(
                      sl.sc.norm.vk_buf, sl.sc.k.vk_buf, sl.sc.v.vk_buf,
                      sl.sc.kv_unshare_mid.vk_buf, sl.sc.kv_unshare_tmp.vk_buf,
                      sl.sc.k_norm.vk_buf, sl.sc.v_norm.vk_buf, sl.sc.vk_pos_buf.vk_buf,
                      [&](int32_t kvi) -> const auto& { return sl.vk_full_k[static_cast<size_t>(kvi)].vk_buf; },
                      [&](int32_t kvi) -> const auto& { return sl.vk_full_v[static_cast<size_t>(kvi)].vk_buf; },
                      cur_m, static_cast<uint32_t>(c), in_b, b_ops, err)) {
                return false;
              }
            }
            if (in_b && !gpu_rt_->end_and_submit(err)) {
              return false;
            }
          }
        }
        // Pass 2 (for full: skip_kv_write + full bidir) or single pass (for sliding: causal).
        for (int32_t c = 0; c < n_tokens; c += chunk_max) {
          const int32_t cur_m = std::min(chunk_max, n_tokens - c);
          std::vector<int32_t> pos_arr(static_cast<size_t>(cur_m));
          for (int32_t m = 0; m < cur_m; ++m) pos_arr[static_cast<size_t>(m)] = c + m;
          if (!gpu_rt_->upload(sl.sc.h.vk_buf, h_seq.data() + static_cast<size_t>(c) * h,
                               static_cast<size_t>(cur_m * h) * sizeof(float), 0u, err) ||
              !gpu_rt_->upload(sl.sc.vk_pos_buf.vk_buf, pos_arr.data(),
                               static_cast<size_t>(cur_m) * sizeof(int32_t), 0u, err)) {
            return false;
          }
          if (ple_d > 0) {
            if (!gpu_rt_->upload(sl.sc.ple_all.vk_buf,
                                 ple_by_layer[static_cast<size_t>(i)].data() +
                                     static_cast<size_t>(c) * ple_d,
                                 static_cast<size_t>(cur_m * ple_d) * sizeof(float), 0u, err)) {
              return false;
            }
          }
          bool in_b = false;
          uint32_t b_ops = 0u;
          if (!vk_run_layer(sl, i, cur_m, c, sl.sc.vk_pos_buf.vk_buf, sl.sc.ple_all.vk_buf,
                            /*ple_layer_stride_f32=*/0u, in_b, b_ops, err,
                            /*skip_kv_write=*/lw.is_full,
                            /*bidir_kv_len=*/lw.is_full ? static_cast<uint32_t>(n_tokens) : 0u,
                            /*skip_engram=*/true) ||
              (in_b && !gpu_rt_->end_and_submit(err)) ||
              !gpu_rt_->download(h_seq.data() + static_cast<size_t>(c) * h, sl.sc.h.vk_buf,
                                 static_cast<size_t>(cur_m * h) * sizeof(float), 0u, err)) {
            return false;
          }
        }
      }
      if (capture_l14_mean) {
        compute_l14_mean_from_seq(
            h_seq.data(), n_tokens, h, l14_pool_start, l14_pool_end, out.l14_mean_hidden);
      }

      // Upper KV-shared layers: tail `[span_options_start .. n_tokens)` for choice_span.v1,
      // else the single final token `n_tokens - 1`.
      if (span_options_start >= 0 && out_span_h_tail != nullptr) {
        const int32_t tail_k = n_tokens - span_options_start;
        if (tail_k <= chunk_max) {
          // GPU-resident upper span even when lower prefill spanned multiple chunks!
          const size_t tail_h_bytes =
              static_cast<size_t>(tail_k) * static_cast<size_t>(h) * sizeof(float);
          std::vector<int32_t> pos_arr(static_cast<size_t>(tail_k));
          for (int32_t m = 0; m < tail_k; ++m) pos_arr[static_cast<size_t>(m)] = span_options_start + m;
          if (!gpu_rt_->upload(sl.sc.h.vk_buf,
                               h_seq.data() + static_cast<size_t>(span_options_start) * h,
                               tail_h_bytes, 0u, err) ||
              !gpu_rt_->upload(sl.sc.vk_pos_buf.vk_buf, pos_arr.data(),
                               static_cast<size_t>(tail_k) * sizeof(int32_t), 0u, err)) {
            return false;
          }
          size_t ple_tail_stride_f32 = 0u;
          if (ple_d > 0) {
            ple_tail_stride_f32 =
                ((static_cast<size_t>(tail_k) * static_cast<size_t>(ple_d) + 63u) / 64u) * 64u;
            std::fill(sl.sc.vk_host_ple_all.begin(),
                      sl.sc.vk_host_ple_all.begin() + static_cast<size_t>(n_l) * ple_tail_stride_f32,
                      0.0f);
            for (int32_t li = first_shared; li < n_l; ++li) {
              std::memcpy(sl.sc.vk_host_ple_all.data() + static_cast<size_t>(li) * ple_tail_stride_f32,
                          ple_by_layer[static_cast<size_t>(li)].data() +
                              static_cast<size_t>(span_options_start) * static_cast<size_t>(ple_d),
                          static_cast<size_t>(tail_k) * static_cast<size_t>(ple_d) * sizeof(float));
            }
            if (!gpu_rt_->upload(sl.sc.ple_all.vk_buf, sl.sc.vk_host_ple_all.data(),
                                 static_cast<size_t>(n_l) * ple_tail_stride_f32 * sizeof(float), 0u,
                                 err)) {
              return false;
            }
          }
          bool in_b = false;
          uint32_t b_ops = 0u;
          return vk_run_upper_tail_and_final_norm(
              sl, span_options_start, tail_k, /*is_span=*/true, loop_passes,
              sl.sc.vk_pos_buf.vk_buf, sl.sc.ple_all.vk_buf, ple_tail_stride_f32, in_b, b_ops, out,
              out_span_h_tail, err);
        }
        auto run_upper_span_vk = [&](int32_t ls, int32_t le, int32_t loop_step) -> bool {
          for (int32_t i = ls; i < le; ++i) {
            for (int32_t c = span_options_start; c < n_tokens; c += chunk_max) {
              const int32_t cur_m = std::min(chunk_max, n_tokens - c);
              std::vector<int32_t> pos_arr(static_cast<size_t>(cur_m));
              for (int32_t m = 0; m < cur_m; ++m) pos_arr[static_cast<size_t>(m)] = c + m;
              if (!gpu_rt_->upload(sl.sc.h.vk_buf, h_seq.data() + static_cast<size_t>(c) * h,
                                   static_cast<size_t>(cur_m * h) * sizeof(float), 0u, err) ||
                  !gpu_rt_->upload(sl.sc.vk_pos_buf.vk_buf, pos_arr.data(),
                                   static_cast<size_t>(cur_m) * sizeof(int32_t), 0u, err)) {
                return false;
              }
              if (ple_d > 0) {
                if (!gpu_rt_->upload(sl.sc.ple_all.vk_buf,
                                     ple_by_layer[static_cast<size_t>(i)].data() +
                                         static_cast<size_t>(c) * ple_d,
                                     static_cast<size_t>(cur_m * ple_d) * sizeof(float), 0u, err)) {
                  return false;
                }
              }
              bool in_b = false;
              uint32_t b_ops = 0u;
              if (!vk_run_layer(sl, i, cur_m, c, sl.sc.vk_pos_buf.vk_buf, sl.sc.ple_all.vk_buf,
                                /*ple_layer_stride_f32=*/0u, in_b, b_ops, err,
                                /*skip_kv_write=*/true, /*bidir_kv_len=*/0u, /*skip_engram=*/false,
                                loop_step) ||
                  (in_b && !gpu_rt_->end_and_submit(err)) ||
                  !gpu_rt_->download(h_seq.data() + static_cast<size_t>(c) * h, sl.sc.h.vk_buf,
                                     static_cast<size_t>(cur_m * h) * sizeof(float), 0u, err)) {
                return false;
              }
            }
          }
          return true;
        };
        if (loop_passes <= 1) {
          if (!run_upper_span_vk(first_shared, n_l, 0)) return false;
        } else {
          const int32_t loop_s = arch_.upper_loop.start_layer;
          const int32_t loop_e = arch_.upper_loop.end_layer;
          if (!run_upper_span_vk(first_shared, loop_s, 0)) return false;
          const size_t tail_off = static_cast<size_t>(span_options_start) * static_cast<size_t>(h);
          std::vector<float> h_base(h_seq.data() + tail_off,
                                    h_seq.data() + tail_off + static_cast<size_t>(tail_k) * h);
          for (int32_t pass = 0; pass < loop_passes; ++pass) {
            if (pass > 0) {
              apply_upper_loop_feedback_host(h_base.data(), h_seq.data() + tail_off,
                                             h_seq.data() + tail_off, tail_k);
            }
            if (!run_upper_span_vk(loop_s, loop_e, pass)) return false;
          }
          if (!run_upper_span_vk(loop_e, n_l, 0)) return false;
        }
        out_span_h_tail->resize(static_cast<size_t>(tail_k) * static_cast<size_t>(h));
        for (int32_t c = span_options_start; c < n_tokens; c += chunk_max) {
          const int32_t cur_m = std::min(chunk_max, n_tokens - c);
          bool in_b = false;
          uint32_t b_ops = 0u;
          if (!gpu_rt_->upload(sl.sc.h.vk_buf, h_seq.data() + static_cast<size_t>(c) * h,
                               static_cast<size_t>(cur_m * h) * sizeof(float), 0u, err) ||
              !vk_ensure_batch(in_b, b_ops, 2u, err) ||
              !gpu_rt_->dispatch_rmsnorm(sl.sc.h.vk_buf, &final_norm_.vk_buf, sl.sc.norm.vk_buf,
                                         static_cast<uint32_t>(cur_m), static_cast<uint32_t>(h),
                                         RmsNormMode::ScaledBF16, eps, err) ||
              !gpu_rt_->end_and_submit(err) ||
              !gpu_rt_->download(
                  out_span_h_tail->data() + static_cast<size_t>(c - span_options_start) * h,
                  sl.sc.norm.vk_buf, static_cast<size_t>(cur_m * h) * sizeof(float), 0u, err)) {
            return false;
          }
        }
        out.last_hidden.assign(
            out_span_h_tail->data() + static_cast<size_t>(tail_k - 1) * h,
            out_span_h_tail->data() + static_cast<size_t>(tail_k) * h);
        return true;
      }

      const int32_t pos_up = n_tokens - 1;
      const size_t padded_row_f32 =
          (ple_d > 0) ? (((static_cast<size_t>(ple_d) + 63u) / 64u) * 64u) : 0u;
      if (!gpu_rt_->upload(sl.sc.h.vk_buf, h_seq.data() + static_cast<size_t>(pos_up) * h,
                           static_cast<size_t>(h) * sizeof(float), 0u, err) ||
          !gpu_rt_->upload(sl.sc.vk_pos_up_buf.vk_buf, &pos_up, sizeof(int32_t), 0u, err)) {
        return false;
      }
      if (ple_d > 0) {
        std::fill(sl.sc.vk_host_ple_last.begin(), sl.sc.vk_host_ple_last.end(), 0.0f);
        for (int32_t li = 0; li < n_l; ++li) {
          std::memcpy(sl.sc.vk_host_ple_last.data() + static_cast<size_t>(li) * padded_row_f32,
                      ple_by_layer[static_cast<size_t>(li)].data() +
                          static_cast<size_t>(pos_up) * ple_d,
                      static_cast<size_t>(ple_d) * sizeof(float));
        }
        if (!gpu_rt_->upload(sl.sc.ple_last.vk_buf, sl.sc.vk_host_ple_last.data(),
                             static_cast<size_t>(n_l) * padded_row_f32 * sizeof(float), 0u, err)) {
          return false;
        }
      }
      bool in_b = false;
      uint32_t b_ops = 0u;
      auto run_upper_one_vk = [&](int32_t ls, int32_t le, int32_t loop_step) -> bool {
        for (int32_t i = ls; i < le; ++i) {
          if (!vk_run_layer(sl, i, 1, pos_up, sl.sc.vk_pos_up_buf.vk_buf, sl.sc.ple_last.vk_buf,
                            padded_row_f32, in_b, b_ops, err,
                            /*skip_kv_write=*/false, /*bidir_kv_len=*/0u, /*skip_engram=*/false,
                            loop_step)) {
            return false;
          }
        }
        return true;
      };
      if (loop_passes <= 1) {
        if (!run_upper_one_vk(first_shared, n_l, 0)) return false;
      } else {
        const int32_t loop_s = arch_.upper_loop.start_layer;
        const int32_t loop_e = arch_.upper_loop.end_layer;
        if (!run_upper_one_vk(first_shared, loop_s, 0)) return false;
        if (in_b) {
          if (!gpu_rt_->end_and_submit(err)) return false;
          in_b = false;
          b_ops = 0u;
        }
        std::vector<float> hb(static_cast<size_t>(h));
        std::vector<float> hp(static_cast<size_t>(h));
        std::vector<float> hi(static_cast<size_t>(h));
        if (!gpu_rt_->download(hb.data(), sl.sc.h.vk_buf,
                               static_cast<size_t>(h) * sizeof(float), 0u, err)) {
          return false;
        }
        for (int32_t pass = 0; pass < loop_passes; ++pass) {
          if (pass > 0) {
            if (in_b) {
              if (!gpu_rt_->end_and_submit(err)) return false;
              in_b = false;
              b_ops = 0u;
            }
            if (!gpu_rt_->download(hp.data(), sl.sc.h.vk_buf,
                                   static_cast<size_t>(h) * sizeof(float), 0u, err)) {
              return false;
            }
            apply_upper_loop_feedback_host(hb.data(), hp.data(), hi.data(), 1);
            if (!gpu_rt_->upload(sl.sc.h.vk_buf, hi.data(),
                                 static_cast<size_t>(h) * sizeof(float), 0u, err)) {
              return false;
            }
          }
          if (!run_upper_one_vk(loop_s, loop_e, pass)) return false;
        }
        if (!run_upper_one_vk(loop_e, n_l, 0)) return false;
      }
      if (!vk_ensure_batch(in_b, b_ops, 2u, err) ||
          !gpu_rt_->dispatch_rmsnorm(sl.sc.h.vk_buf, &final_norm_.vk_buf, sl.sc.norm.vk_buf,
                                     1u, static_cast<uint32_t>(h), RmsNormMode::ScaledBF16, eps,
                                     err) ||
          !gpu_rt_->end_and_submit(err)) {
        return false;
      }
      out.last_hidden.resize(static_cast<size_t>(h));
      return gpu_rt_->download(out.last_hidden.data(), sl.sc.norm.vk_buf,
                               static_cast<size_t>(h) * sizeof(float), 0u, err);
    }
#endif

    // CPU bidirectional full-attention prefill.
    for (int32_t i = 0; i < first_shared; ++i) {
      if ((cancel_flag && *cancel_flag) || (cancel_cb && cancel_cb())) {
        err = "Gemma4Engine: cancelled during cpu bidir layer";
        return false;
      }
      const auto& lw = layers_[static_cast<size_t>(i)];
      if (lw.engram.active) {
        if (!apply_slot_engram_host(h_seq.data(), sl.token_history, 0, n_tokens, lw.engram, h, eps,
                                    0, err)) {
          return false;
        }
      }
      if (lw.is_full) {
        const int32_t hd = lw.head_dim;
        const int32_t kv_idx = layer_to_kv_idx_[static_cast<size_t>(i)];
        Buffer& kv_pool = sl.full_pools[static_cast<size_t>(kv_idx)];
        const float* rope_cs = rope_full_buf_.f32();
        for (int32_t c = 0; c < n_tokens; c += chunk_max) {
          const int32_t cur_m = std::min(chunk_max, n_tokens - c);
          std::memcpy(sl.sc.h.f32_mut(), h_seq.data() + static_cast<size_t>(c) * h,
                      static_cast<size_t>(cur_m * h) * sizeof(float));
          detail::rmsnorm_f32_host(sl.sc.h.f32(), lw.input_ln.bf16(), sl.sc.norm.f32_mut(),
                                   cur_m, h, eps);
          cpu_linear(sl.sc.norm, lw.k_proj, sl.sc.k, cur_m);
          cpu_linear(sl.sc.norm, lw.k_eq_v ? lw.k_proj : lw.v_proj, sl.sc.v, cur_m);
          if (kv_unshare_active_ && i == last_full_src_) {
            cpu_write_kv_unshare_upper(sl, sl.full_pools, cur_m, c, c);
          }
          detail::rmsnorm_f32_host(sl.sc.k.f32(), lw.k_norm.bf16(), sl.sc.k.f32_mut(),
                                   cur_m * n_kv_full, hd, eps);
          for (int32_t m = 0; m < cur_m; ++m) {
            detail::apply_rope_split_half_host(
                sl.sc.k.f32_mut() + static_cast<size_t>(m) * n_kv_full * hd, n_kv_full, hd,
                rope_cs + static_cast<size_t>(c + m) * hd);
          }
          detail::rmsnorm_f32_host(sl.sc.v.f32(), nullptr, sl.sc.v.f32_mut(), cur_m * n_kv_full, hd,
                                   eps);
          cpu_kv_write(kv_pool, full_page_layout_, sl.sc.k.f32(), sl.sc.v.f32(), cur_m, c, 0);
        }
      }
      for (int32_t c = 0; c < n_tokens; c += chunk_max) {
        const int32_t cur_m = std::min(chunk_max, n_tokens - c);
        std::memcpy(sl.sc.h.f32_mut(), h_seq.data() + static_cast<size_t>(c) * h,
                    static_cast<size_t>(cur_m * h) * sizeof(float));
        if (ple_d > 0) {
          for (int32_t m = 0; m < cur_m; ++m) {
            std::memcpy(sl.sc.ple_all.f32_mut() + (static_cast<size_t>(m) * n_l + i) * ple_d,
                        ple_by_layer[static_cast<size_t>(i)].data() +
                            static_cast<size_t>(c + m) * ple_d,
                        static_cast<size_t>(ple_d) * sizeof(float));
          }
        }
        cpu_run_layer(sl, i, cur_m, c, 0, /*skip_kv_write=*/lw.is_full,
                      /*bidir_kv_len=*/lw.is_full ? n_tokens : 0, /*skip_engram=*/true);
        std::memcpy(h_seq.data() + static_cast<size_t>(c) * h, sl.sc.h.f32(),
                    static_cast<size_t>(cur_m * h) * sizeof(float));
      }
    }
    if (capture_l14_mean) {
      compute_l14_mean_from_seq(
          h_seq.data(), n_tokens, h, l14_pool_start, l14_pool_end, out.l14_mean_hidden);
    }

    if (span_options_start >= 0 && out_span_h_tail != nullptr) {
      const int32_t tail_k = n_tokens - span_options_start;
      auto run_upper_span_cpu = [&](int32_t ls, int32_t le, int32_t loop_step) {
        for (int32_t i = ls; i < le; ++i) {
          for (int32_t c = span_options_start; c < n_tokens; c += chunk_max) {
            const int32_t cur_m = std::min(chunk_max, n_tokens - c);
            std::memcpy(sl.sc.h.f32_mut(), h_seq.data() + static_cast<size_t>(c) * h,
                        static_cast<size_t>(cur_m * h) * sizeof(float));
            if (ple_d > 0) {
              for (int32_t m = 0; m < cur_m; ++m) {
                std::memcpy(sl.sc.ple_all.f32_mut() + (static_cast<size_t>(m) * n_l + i) * ple_d,
                            ple_by_layer[static_cast<size_t>(i)].data() +
                                static_cast<size_t>(c + m) * ple_d,
                            static_cast<size_t>(ple_d) * sizeof(float));
              }
            }
            cpu_run_layer(sl, i, cur_m, c, 0, /*skip_kv_write=*/true,
                          /*bidir_kv_len=*/0, /*skip_engram=*/false, loop_step);
            std::memcpy(h_seq.data() + static_cast<size_t>(c) * h, sl.sc.h.f32(),
                        static_cast<size_t>(cur_m * h) * sizeof(float));
          }
        }
      };
      if (loop_passes <= 1) {
        run_upper_span_cpu(first_shared, n_l, 0);
      } else {
        const int32_t loop_s = arch_.upper_loop.start_layer;
        const int32_t loop_e = arch_.upper_loop.end_layer;
        run_upper_span_cpu(first_shared, loop_s, 0);
        const size_t tail_off = static_cast<size_t>(span_options_start) * static_cast<size_t>(h);
        std::vector<float> h_base(h_seq.data() + tail_off,
                                  h_seq.data() + tail_off + static_cast<size_t>(tail_k) * h);
        for (int32_t pass = 0; pass < loop_passes; ++pass) {
          if (pass > 0) {
            apply_upper_loop_feedback_host(h_base.data(), h_seq.data() + tail_off,
                                           h_seq.data() + tail_off, tail_k);
          }
          run_upper_span_cpu(loop_s, loop_e, pass);
        }
        run_upper_span_cpu(loop_e, n_l, 0);
      }
      out_span_h_tail->resize(static_cast<size_t>(tail_k) * static_cast<size_t>(h));
      detail::rmsnorm_f32_host(
          h_seq.data() + static_cast<size_t>(span_options_start) * h,
          final_norm_.bf16(), out_span_h_tail->data(), tail_k, h, eps);
      out.last_hidden.assign(
          out_span_h_tail->data() + static_cast<size_t>(tail_k - 1) * h,
          out_span_h_tail->data() + static_cast<size_t>(tail_k) * h);
      return true;
    }

    const int32_t pos_up = n_tokens - 1;
    std::memcpy(sl.sc.h.f32_mut(), h_seq.data() + static_cast<size_t>(pos_up) * h,
                static_cast<size_t>(h) * sizeof(float));
    if (ple_d > 0) {
      for (int32_t li = 0; li < n_l; ++li) {
        std::memcpy(sl.sc.ple_all.f32_mut() + static_cast<size_t>(li) * ple_d,
                    ple_by_layer[static_cast<size_t>(li)].data() +
                        static_cast<size_t>(pos_up) * ple_d,
                    static_cast<size_t>(ple_d) * sizeof(float));
      }
    }
    auto run_upper_one_cpu = [&](int32_t ls, int32_t le, int32_t loop_step) {
      for (int32_t i = ls; i < le; ++i) {
        cpu_run_layer(sl, i, 1, pos_up, 0, /*skip_kv_write=*/false,
                      /*bidir_kv_len=*/0, /*skip_engram=*/false, loop_step);
      }
    };
    if (loop_passes <= 1) {
      run_upper_one_cpu(first_shared, n_l, 0);
    } else {
      const int32_t loop_s = arch_.upper_loop.start_layer;
      const int32_t loop_e = arch_.upper_loop.end_layer;
      run_upper_one_cpu(first_shared, loop_s, 0);
      std::memcpy(sl.sc.loop_base.f32_mut(), sl.sc.h.f32(), static_cast<size_t>(h) * sizeof(float));
      for (int32_t pass = 0; pass < loop_passes; ++pass) {
        if (pass > 0) {
          apply_upper_loop_feedback_host(sl.sc.loop_base.f32(), sl.sc.h.f32(),
                                         sl.sc.loop_in.f32_mut(), 1);
          std::memcpy(sl.sc.h.f32_mut(), sl.sc.loop_in.f32(), static_cast<size_t>(h) * sizeof(float));
        }
        run_upper_one_cpu(loop_s, loop_e, pass);
      }
      run_upper_one_cpu(loop_e, n_l, 0);
    }
    out.last_hidden.resize(static_cast<size_t>(h));
    detail::rmsnorm_f32_host(sl.sc.h.f32(), final_norm_.bf16(), out.last_hidden.data(), 1, h, eps);
    return true;
  }

#if ANNUL_HAS_GEMMA4_GPU_RT
  bool run_subchunk_vulkan(
      SlotState& sl,
      int32_t M,
      int32_t pos_start,
      bool is_last_chunk,
      int32_t loop_passes,
      Gemma4ForwardResult& out,
      std::string& err,
      double* l14_sum_acc = nullptr,
      size_t l14_rel_start = 0u,
      size_t l14_rel_end = 0u) {
    using kps::keel::gemma4_vulkan::ElementwiseMode;
    using kps::keel::gemma4_vulkan::GemmDtype;
    using kps::keel::gemma4_vulkan::RmsNormMode;

    DeviceTurn turn(*this);

    const int32_t h = arch_.hidden_size;
    const int32_t n_l = arch_.num_hidden_layers;
    const int32_t first_shared = arch_.first_kv_shared_layer();

    // H2D chunk inputs before batch begins.
    if (!gpu_rt_->upload(sl.sc.h.vk_buf, sl.sc.vk_host_h.data(),
                            static_cast<size_t>(M * h) * sizeof(float), 0u, err)) {
      return false;
    }
    std::vector<int32_t> pos_arr(static_cast<size_t>(M));
    for (int32_t m = 0; m < M; ++m) pos_arr[static_cast<size_t>(m)] = pos_start + m;
    if (!gpu_rt_->upload(sl.sc.vk_pos_buf.vk_buf, pos_arr.data(),
                            static_cast<size_t>(M) * sizeof(int32_t), 0u, err)) {
      return false;
    }
    const int32_t pos_up_val = pos_start + (M - 1);
    if (!gpu_rt_->upload(sl.sc.vk_pos_up_buf.vk_buf, &pos_up_val, sizeof(int32_t), 0u, err)) {
      return false;
    }
    const uint32_t last_idx_val = static_cast<uint32_t>(M - 1);
    const uint32_t zero_idx_val = 0u;
    if (gpu_rt_.has_layout_ops() && !opts_.run_all_upper_tokens && M > 1) {
      if (!gpu_rt_->upload(sl.sc.vk_last_idx_buf.vk_buf, &last_idx_val, sizeof(uint32_t), 0u, err) ||
          !gpu_rt_->upload(sl.sc.vk_zero_idx_buf.vk_buf, &zero_idx_val, sizeof(uint32_t), 0u, err)) {
        return false;
      }
    }

    bool in_batch = false;
    uint32_t batch_ops = 0u;
    size_t ple_layer_stride_f32 = 0u;
    size_t ple_up_stride_f32 = 0u;
    kps::keel::gemma4_vulkan::VulkanBuffer ple_up_buf{};

    if (arch_.ple_dim > 0) {
      const int32_t ple_d = arch_.ple_dim;
      const size_t ple_count =
          static_cast<size_t>(M) * static_cast<size_t>(n_l) * static_cast<size_t>(ple_d);
      const size_t padded_row_f32 =
          ((static_cast<size_t>(ple_d) + 63u) / 64u) * 64u;  // multiple of 256 bytes
      ple_layer_stride_f32 =
          ((static_cast<size_t>(M) * static_cast<size_t>(ple_d) + 63u) / 64u) * 64u;
      const float inv_sqrt_h = 1.0f / std::sqrt(static_cast<float>(h));
      const float inv_sqrt_2 = 1.0f / std::sqrt(2.0f);

      if (!gpu_rt_->upload(sl.sc.ple_tok.vk_buf, sl.sc.vk_host_ple_tok.data(),
                              ple_count * sizeof(float), 0u, err)) {
        return false;
      }
      if (!vk_ensure_batch(in_batch, batch_ops, 8u, err)) return false;
      const bool need_transpose = (M > 1 || (static_cast<size_t>(ple_d) % 64u) != 0u);
      const auto& ple_combined_dst =
          (need_transpose && gpu_rt_.has_layout_ops()) ? sl.sc.ple_ctx.vk_buf : sl.sc.ple_all.vk_buf;
      if (!gpu_rt_->dispatch_gemm(ple_model_proj_.vk_buf, sl.sc.h.vk_buf, nullptr,
                                     sl.sc.ple_ctx.vk_buf,
                                     static_cast<uint32_t>(n_l * ple_d),
                                     static_cast<uint32_t>(h), static_cast<uint32_t>(M),
                                     ple_model_proj_dtype(),
                                     static_cast<uint32_t>(n_l * ple_d), err) ||
          !gpu_rt_->dispatch_elementwise(scratch_zero_.vk_buf, &sl.sc.ple_ctx.vk_buf,
                                            sl.sc.ple_tmp.vk_buf,
                                            static_cast<uint32_t>(ple_count),
                                            ElementwiseMode::ScaledResidualAdd, inv_sqrt_h, 0.0f,
                                            err) ||
          !gpu_rt_->dispatch_rmsnorm(sl.sc.ple_tmp.vk_buf, &ple_proj_norm_.vk_buf,
                                        sl.sc.ple_ctx.vk_buf,
                                        static_cast<uint32_t>(M * n_l),
                                        static_cast<uint32_t>(ple_d), RmsNormMode::ScaledBF16,
                                        arch_.rms_norm_eps, err) ||
          !gpu_rt_->dispatch_elementwise(sl.sc.ple_ctx.vk_buf, &sl.sc.ple_tok.vk_buf,
                                            sl.sc.ple_tmp.vk_buf,
                                            static_cast<uint32_t>(ple_count),
                                            ElementwiseMode::ScaledResidualAdd, 1.0f, 0.0f, err) ||
          !gpu_rt_->dispatch_elementwise(scratch_zero_.vk_buf, &sl.sc.ple_tmp.vk_buf,
                                            ple_combined_dst,
                                            static_cast<uint32_t>(ple_count),
                                            ElementwiseMode::ScaledResidualAdd, inv_sqrt_2, 0.0f,
                                            err)) {
        return false;
      }

      if (need_transpose && gpu_rt_.has_layout_ops()) {
        // Pure on-GPU PLE layer-major transpose + optional last-row gather (zero CPU sync).
        if (!gpu_rt_->dispatch_layout_ops(
                sl.sc.ple_ctx.vk_buf, nullptr, sl.sc.ple_all.vk_buf,
                0u, static_cast<uint32_t>(M), static_cast<uint32_t>(n_l),
                static_cast<uint32_t>(ple_d), static_cast<uint32_t>(ple_layer_stride_f32), 0u,
                static_cast<uint32_t>(ple_count), err)) {
          return false;
        }
        if (!opts_.run_all_upper_tokens && M > 1) {
          if (!gpu_rt_->dispatch_layout_ops(
                  sl.sc.ple_ctx.vk_buf, &sl.sc.vk_last_idx_buf.vk_buf, sl.sc.ple_last.vk_buf,
                  2u, 1u, static_cast<uint32_t>(n_l), static_cast<uint32_t>(ple_d),
                  static_cast<uint32_t>(padded_row_f32), 0u,
                  static_cast<uint32_t>(n_l * ple_d), err)) {
            return false;
          }
          ple_up_buf = sl.sc.ple_last.vk_buf;
          ple_up_stride_f32 = padded_row_f32;
        } else {
          ple_up_buf = sl.sc.ple_all.vk_buf;
          ple_up_stride_f32 = ple_layer_stride_f32;
        }
      } else if (need_transpose) {
        if (!gpu_rt_->end_and_submit(err)) return false;
        in_batch = false;
        batch_ops = 0u;
        if (!gpu_rt_->download(sl.sc.vk_host_ple_tmp.data(), sl.sc.ple_all.vk_buf,
                                  ple_count * sizeof(float), 0u, err)) {
          return false;
        }
        std::fill(sl.sc.vk_host_ple_all.begin(), sl.sc.vk_host_ple_all.end(), 0.0f);
        for (int32_t m = 0; m < M; ++m) {
          for (int32_t li = 0; li < n_l; ++li) {
            const float* src_p =
                sl.sc.vk_host_ple_tmp.data() +
                (static_cast<size_t>(m) * static_cast<size_t>(n_l) + static_cast<size_t>(li)) *
                    static_cast<size_t>(ple_d);
            float* dst_p =
                sl.sc.vk_host_ple_all.data() +
                static_cast<size_t>(li) * ple_layer_stride_f32 +
                static_cast<size_t>(m) * static_cast<size_t>(ple_d);
            std::memcpy(dst_p, src_p, static_cast<size_t>(ple_d) * sizeof(float));
          }
        }
        if (!gpu_rt_->upload(sl.sc.ple_all.vk_buf, sl.sc.vk_host_ple_all.data(),
                                static_cast<size_t>(n_l) * ple_layer_stride_f32 * sizeof(float),
                                0u, err)) {
          return false;
        }
        if (!opts_.run_all_upper_tokens && M > 1) {
          std::fill(sl.sc.vk_host_ple_last.begin(), sl.sc.vk_host_ple_last.end(), 0.0f);
          for (int32_t li = 0; li < n_l; ++li) {
            const float* src_p =
                sl.sc.vk_host_ple_tmp.data() +
                (static_cast<size_t>(M - 1) * static_cast<size_t>(n_l) + static_cast<size_t>(li)) *
                    static_cast<size_t>(ple_d);
            std::memcpy(sl.sc.vk_host_ple_last.data() + static_cast<size_t>(li) * padded_row_f32,
                        src_p, static_cast<size_t>(ple_d) * sizeof(float));
          }
          if (!gpu_rt_->upload(sl.sc.ple_last.vk_buf, sl.sc.vk_host_ple_last.data(),
                                  static_cast<size_t>(n_l) * padded_row_f32 * sizeof(float),
                                  0u, err)) {
            return false;
          }
          ple_up_buf = sl.sc.ple_last.vk_buf;
          ple_up_stride_f32 = padded_row_f32;
        } else {
          ple_up_buf = sl.sc.ple_all.vk_buf;
          ple_up_stride_f32 = ple_layer_stride_f32;
        }
      } else {
        ple_up_buf = sl.sc.ple_all.vk_buf;
        ple_up_stride_f32 = ple_layer_stride_f32;
      }
    }

    for (int32_t i = 0; i < first_shared; ++i) {
      if (!vk_run_layer(sl, i, M, pos_start, sl.sc.vk_pos_buf.vk_buf, sl.sc.ple_all.vk_buf,
                        ple_layer_stride_f32, in_batch, batch_ops, err)) {
        return false;
      }
    }
    if (l14_sum_acc != nullptr) {
      if (in_batch) {
        if (!gpu_rt_->end_and_submit(err)) return false;
        in_batch = false;
        batch_ops = 0u;
      }
      if (!gpu_rt_->download(sl.sc.vk_host_h.data(), sl.sc.h.vk_buf,
                             static_cast<size_t>(M * h) * sizeof(float), 0u, err)) {
        return false;
      }
      accumulate_l14_rows_range(
          sl.sc.vk_host_h.data(), M, h, l14_rel_start, l14_rel_end, l14_sum_acc);
    }

    if (!is_last_chunk && !opts_.run_all_upper_tokens) {
      if (in_batch && !gpu_rt_->end_and_submit(err)) return false;
      return true;
    }

    int32_t m_up = M;
    int32_t pos_up = pos_start;
    const auto* pos_buf_up = &sl.sc.vk_pos_buf.vk_buf;
    if (!opts_.run_all_upper_tokens && M > 1) {
      if (gpu_rt_.has_layout_ops()) {
        if (!vk_ensure_batch(in_batch, batch_ops, 2u, err) ||
            !gpu_rt_->dispatch_layout_ops(
                sl.sc.h.vk_buf, &sl.sc.vk_last_idx_buf.vk_buf, sl.sc.h2.vk_buf,
                1u, 1u, static_cast<uint32_t>(h), 0u, 0u, 0u, static_cast<uint32_t>(h), err) ||
            !gpu_rt_->dispatch_layout_ops(
                sl.sc.h2.vk_buf, &sl.sc.vk_zero_idx_buf.vk_buf, sl.sc.h.vk_buf,
                1u, 1u, static_cast<uint32_t>(h), 0u, 0u, 0u, static_cast<uint32_t>(h), err)) {
          return false;
        }
      } else {
        if (in_batch) {
          if (!gpu_rt_->end_and_submit(err)) return false;
          in_batch = false;
          batch_ops = 0u;
        }
        if (!gpu_rt_->download(sl.sc.vk_host_h.data(), sl.sc.h.vk_buf,
                                  static_cast<size_t>(h) * sizeof(float),
                                  static_cast<uint64_t>((M - 1) * h) * sizeof(float), err) ||
            !gpu_rt_->upload(sl.sc.h.vk_buf, sl.sc.vk_host_h.data(),
                                static_cast<size_t>(h) * sizeof(float), 0u, err)) {
          return false;
        }
      }
      m_up = 1;
      pos_up = pos_start + (M - 1);
      pos_buf_up = &sl.sc.vk_pos_up_buf.vk_buf;
    }

    if (loop_passes > 1 && m_up != 1) {
      if (in_batch) (void)gpu_rt_->end_and_submit(err);
      err = "Gemma4Engine: multi-pass upper_loop requires m_up == 1";
      return false;
    }
    if (loop_passes <= 1) {
      for (int32_t i = first_shared; i < n_l; ++i) {
        if (!vk_run_layer(sl, i, m_up, pos_up, *pos_buf_up, ple_up_buf, ple_up_stride_f32,
                          in_batch, batch_ops, err)) {
          return false;
        }
      }
    } else {
      const int32_t loop_s = arch_.upper_loop.start_layer;
      const int32_t loop_e = arch_.upper_loop.end_layer;
      for (int32_t i = first_shared; i < loop_s; ++i) {
        if (!vk_run_layer(sl, i, 1, pos_up, *pos_buf_up, ple_up_buf, ple_up_stride_f32,
                          in_batch, batch_ops, err)) {
          return false;
        }
      }
      if (in_batch) {
        if (!gpu_rt_->end_and_submit(err)) return false;
        in_batch = false;
        batch_ops = 0u;
      }
      std::vector<float> hb(static_cast<size_t>(h));
      std::vector<float> hp(static_cast<size_t>(h));
      std::vector<float> hi(static_cast<size_t>(h));
      if (!gpu_rt_->download(hb.data(), sl.sc.h.vk_buf,
                                static_cast<size_t>(h) * sizeof(float), 0u, err)) {
        return false;
      }
      for (int32_t pass = 0; pass < loop_passes; ++pass) {
        if (pass > 0) {
          if (in_batch) {
            if (!gpu_rt_->end_and_submit(err)) return false;
            in_batch = false;
            batch_ops = 0u;
          }
          if (!gpu_rt_->download(hp.data(), sl.sc.h.vk_buf,
                                    static_cast<size_t>(h) * sizeof(float), 0u, err)) {
            return false;
          }
          if (!upper_loop_g_res_host_.empty()) {
            const int32_t glen = static_cast<int32_t>(upper_loop_g_res_host_.size());
            for (int32_t d = 0; d < h; ++d) {
              const float g = (glen == 1) ? upper_loop_g_res_host_[0]
                                          : upper_loop_g_res_host_[static_cast<size_t>(d)];
              hi[static_cast<size_t>(d)] =
                  hb[static_cast<size_t>(d)] +
                  std::tanh(g) * (hp[static_cast<size_t>(d)] - hb[static_cast<size_t>(d)]);
            }
          } else {
            double sb = 0.0, sp = 0.0;
            for (int32_t d = 0; d < h; ++d) {
              sb += static_cast<double>(hb[static_cast<size_t>(d)]) * hb[static_cast<size_t>(d)];
              sp += static_cast<double>(hp[static_cast<size_t>(d)]) * hp[static_cast<size_t>(d)];
            }
            const float rms_b = static_cast<float>(std::sqrt(sb / h));
            const float rms_p = std::max(static_cast<float>(std::sqrt(sp / h)), 1e-6f);
            const float ratio = rms_b / rms_p;
            const float alpha = arch_.upper_loop.damping_alpha;
            for (int32_t d = 0; d < h; ++d) {
              hi[static_cast<size_t>(d)] = (1.0f - alpha) * hb[static_cast<size_t>(d)] +
                                           alpha * (hp[static_cast<size_t>(d)] * ratio);
            }
          }
          if (!gpu_rt_->upload(sl.sc.h.vk_buf, hi.data(),
                                  static_cast<size_t>(h) * sizeof(float), 0u, err)) {
            return false;
          }
        }
        for (int32_t i = loop_s; i < loop_e; ++i) {
          if (!vk_run_layer(sl, i, 1, pos_up, *pos_buf_up, ple_up_buf, ple_up_stride_f32,
                            in_batch, batch_ops, err, false, 0u, false, pass)) {
            return false;
          }
        }
      }
      for (int32_t i = loop_e; i < n_l; ++i) {
        if (!vk_run_layer(sl, i, 1, pos_up, *pos_buf_up, ple_up_buf, ple_up_stride_f32,
                          in_batch, batch_ops, err)) {
          return false;
        }
      }
    }

    if (is_last_chunk) {
      out.last_hidden.resize(static_cast<size_t>(h));
      if (m_up == 1) {
        if (!vk_ensure_batch(in_batch, batch_ops, 1u, err)) return false;
        if (!gpu_rt_->dispatch_rmsnorm(sl.sc.h.vk_buf, &final_norm_.vk_buf,
                                          sl.sc.norm.vk_buf, 1u, static_cast<uint32_t>(h),
                                          RmsNormMode::ScaledBF16, arch_.rms_norm_eps, err)) {
          return false;
        }
        if (in_batch && !gpu_rt_->end_and_submit(err)) return false;
        return gpu_rt_->download(out.last_hidden.data(), sl.sc.norm.vk_buf,
                                    static_cast<size_t>(h) * sizeof(float), 0u, err);
      }
      if (in_batch && !gpu_rt_->end_and_submit(err)) return false;
      std::vector<float> tmp_last(static_cast<size_t>(h));
      if (!gpu_rt_->download(tmp_last.data(), sl.sc.h.vk_buf,
                                static_cast<size_t>(h) * sizeof(float),
                                static_cast<uint64_t>((m_up - 1) * h) * sizeof(float), err)) {
        return false;
      }
      detail::rmsnorm_f32_host(tmp_last.data(), final_norm_host_.data(), out.last_hidden.data(), 1,
                               h, arch_.rms_norm_eps);
      return true;
    }

    if (in_batch && !gpu_rt_->end_and_submit(err)) return false;
    return true;
  }

  // -------------------------------------------------------------------------
  // Batched Shared-Prefix Tail Evaluation Workspace & Path (Vulkan)
  // -------------------------------------------------------------------------
  struct TailAttnMeta {
    uint32_t tail_base;
    uint32_t local_pos;
    uint32_t prefix_len;
    uint32_t reserved;
  };

  struct VkTailBatchWorkspace {
    bool allocated = false;
    bool scratch_aliased = false;
    int32_t chunk_max = 512;
    int32_t upper_max = 64;
    int32_t kv_cap = 2048;

    kps::keel::gemma4_vulkan::VulkanBuffer h;
    kps::keel::gemma4_vulkan::VulkanBuffer h2;
    kps::keel::gemma4_vulkan::VulkanBuffer norm;
    kps::keel::gemma4_vulkan::VulkanBuffer q;
    kps::keel::gemma4_vulkan::VulkanBuffer q_norm;
    kps::keel::gemma4_vulkan::VulkanBuffer k;
    kps::keel::gemma4_vulkan::VulkanBuffer k_norm;
    kps::keel::gemma4_vulkan::VulkanBuffer v;
    kps::keel::gemma4_vulkan::VulkanBuffer v_norm;
    kps::keel::gemma4_vulkan::VulkanBuffer attn;
    kps::keel::gemma4_vulkan::VulkanBuffer gate;
    kps::keel::gemma4_vulkan::VulkanBuffer up;
    kps::keel::gemma4_vulkan::VulkanBuffer gate_act;
    kps::keel::gemma4_vulkan::VulkanBuffer proj;
    kps::keel::gemma4_vulkan::VulkanBuffer proj_norm;
    kps::keel::gemma4_vulkan::VulkanBuffer kv_unshare_mid;
    kps::keel::gemma4_vulkan::VulkanBuffer kv_unshare_tmp;
    kps::keel::gemma4_vulkan::VulkanBuffer ple_ctx;
    kps::keel::gemma4_vulkan::VulkanBuffer ple_tok;
    kps::keel::gemma4_vulkan::VulkanBuffer ple_tmp;
    kps::keel::gemma4_vulkan::VulkanBuffer ple_all;
    kps::keel::gemma4_vulkan::VulkanBuffer ple_gate;
    kps::keel::gemma4_vulkan::VulkanBuffer ple_gate_act;
    kps::keel::gemma4_vulkan::VulkanBuffer up_h;
    kps::keel::gemma4_vulkan::VulkanBuffer up_ple;
    kps::keel::gemma4_vulkan::VulkanBuffer zero_buf;
    kps::keel::gemma4_vulkan::VulkanBuffer pos_buf;
    kps::keel::gemma4_vulkan::VulkanBuffer meta_buf;
    kps::keel::gemma4_vulkan::VulkanBuffer fin_idx_buf;
    kps::keel::gemma4_vulkan::VulkanBuffer seq_idx_buf;
    std::vector<kps::keel::gemma4_vulkan::VulkanBuffer> tail_slide_k;
    std::vector<kps::keel::gemma4_vulkan::VulkanBuffer> tail_slide_v;
    std::vector<kps::keel::gemma4_vulkan::VulkanBuffer> tail_full_k;
    std::vector<kps::keel::gemma4_vulkan::VulkanBuffer> tail_full_v;
    std::vector<float> host_h;
    std::vector<float> host_ple_tok;
  };

  void free_vk_tail_ws_locked() noexcept {
    if (!gpu_rt_) {
      vk_tail_ws_ = VkTailBatchWorkspace{};
      return;
    }
    auto fb = [&](kps::keel::gemma4_vulkan::VulkanBuffer& b) noexcept {
      if (b.valid()) gpu_rt_.free_buffer(b);
    };
    if (!vk_tail_ws_.scratch_aliased) {
      fb(vk_tail_ws_.h);
      fb(vk_tail_ws_.h2);
      fb(vk_tail_ws_.norm);
      fb(vk_tail_ws_.q);
      fb(vk_tail_ws_.q_norm);
      fb(vk_tail_ws_.k);
      fb(vk_tail_ws_.k_norm);
      fb(vk_tail_ws_.v);
      fb(vk_tail_ws_.v_norm);
      fb(vk_tail_ws_.attn);
      fb(vk_tail_ws_.gate);
      fb(vk_tail_ws_.up);
      fb(vk_tail_ws_.gate_act);
      fb(vk_tail_ws_.proj);
      fb(vk_tail_ws_.proj_norm);
      fb(vk_tail_ws_.kv_unshare_mid);
      fb(vk_tail_ws_.kv_unshare_tmp);
      fb(vk_tail_ws_.ple_ctx);
      fb(vk_tail_ws_.ple_tok);
      fb(vk_tail_ws_.ple_tmp);
      fb(vk_tail_ws_.ple_all);
      fb(vk_tail_ws_.ple_gate);
      fb(vk_tail_ws_.ple_gate_act);
      fb(vk_tail_ws_.zero_buf);
    }
    fb(vk_tail_ws_.up_h);
    fb(vk_tail_ws_.up_ple);
    fb(vk_tail_ws_.pos_buf);
    fb(vk_tail_ws_.meta_buf);
    fb(vk_tail_ws_.fin_idx_buf);
    fb(vk_tail_ws_.seq_idx_buf);
    for (auto& b : vk_tail_ws_.tail_slide_k) fb(b);
    for (auto& b : vk_tail_ws_.tail_slide_v) fb(b);
    for (auto& b : vk_tail_ws_.tail_full_k) fb(b);
    for (auto& b : vk_tail_ws_.tail_full_v) fb(b);
    vk_tail_ws_ = VkTailBatchWorkspace{};
  }

#if defined(ANNUL_HAS_GEMMA4_VULKAN) && ANNUL_HAS_GEMMA4_VULKAN
  bool ensure_vk_tail_ws_locked(std::string& err) {
    if (vk_tail_ws_.allocated) return true;
    auto& ws = vk_tail_ws_;
    const bool can_alias = (!slots_.empty() && opts_.prefill_chunk_size >= 64);
    ws.chunk_max = can_alias ? opts_.prefill_chunk_size : 256;
    ws.scratch_aliased = can_alias;
    ws.upper_max = 64;
    ws.kv_cap = std::min<int32_t>(2048, opts_.max_full_ctx);

    const int32_t cm = ws.chunk_max;
    const int32_t um = ws.upper_max;
    const int32_t h = arch_.hidden_size;
    const int32_t n_l = arch_.num_hidden_layers;
    const int32_t ple_d = arch_.ple_dim;
    const int32_t max_hd = std::max(arch_.head_dim, arch_.global_head_dim);
    const int32_t max_q = arch_.num_attention_heads * max_hd;
    const int32_t max_kv = arch_.num_key_value_heads * max_hd;
    const int32_t max_ffn_up =
        arch_.use_double_wide_mlp ? (arch_.intermediate_size * 2) : arch_.intermediate_size;
    const size_t gate_elems = std::max<size_t>(
        static_cast<size_t>(cm) * static_cast<size_t>(arch_.intermediate_size),
        static_cast<size_t>(um) * static_cast<size_t>(max_ffn_up));

    auto alloc_dev = [&](size_t bytes, kps::keel::gemma4_vulkan::VulkanBuffer& out) -> bool {
      return gpu_rt_->alloc_buffer(std::max<size_t>(bytes, 256u), false, out, err);
    };
    auto alloc_hv = [&](size_t bytes, kps::keel::gemma4_vulkan::VulkanBuffer& out) -> bool {
      if (!gpu_rt_->alloc_buffer(std::max<size_t>(bytes, 256u), true, out, err)) return false;
      if (out.mapped) std::memset(out.mapped, 0, out.size);
      return true;
    };

    bool ok = true;
    if (can_alias) {
      const auto& sc = slots_[0].sc;
      ws.h = sc.h.vk_buf;
      ws.h2 = sc.h2.vk_buf;
      ws.norm = sc.norm.vk_buf;
      ws.q = sc.q.vk_buf;
      ws.q_norm = sc.q_norm.vk_buf;
      ws.k = sc.k.vk_buf;
      ws.k_norm = sc.k_norm.vk_buf;
      ws.v = sc.v.vk_buf;
      ws.v_norm = sc.v_norm.vk_buf;
      ws.attn = sc.attn.vk_buf;
      ws.gate = sc.gate.vk_buf;
      ws.up = sc.up.vk_buf;
      ws.gate_act = sc.gate_act.vk_buf;
      ws.proj = sc.proj.vk_buf;
      ws.proj_norm = sc.proj_norm.vk_buf;
      if (kv_unshare_active_) {
        ws.kv_unshare_mid = sc.kv_unshare_mid.vk_buf;
        ws.kv_unshare_tmp = sc.kv_unshare_tmp.vk_buf;
      }
      ws.zero_buf = scratch_zero_.vk_buf;
      if (ple_d > 0) {
        ws.ple_ctx = sc.ple_ctx.vk_buf;
        ws.ple_tok = sc.ple_tok.vk_buf;
        ws.ple_tmp = sc.ple_tmp.vk_buf;
        ws.ple_all = sc.ple_all.vk_buf;
        ws.ple_gate = sc.ple_gate.vk_buf;
        ws.ple_gate_act = sc.ple_gate_act.vk_buf;
        const size_t ple_elems =
            static_cast<size_t>(cm) * static_cast<size_t>(n_l) * static_cast<size_t>(ple_d);
        ws.host_ple_tok.resize(ple_elems);
        const size_t up_ple_stride =
            ((static_cast<size_t>(um) * static_cast<size_t>(ple_d) + 63u) / 64u) * 64u;
        ok = alloc_dev(static_cast<size_t>(n_l) * up_ple_stride * sizeof(float), ws.up_ple);
      }
      if (ok) {
        ok = alloc_dev(static_cast<size_t>(um) * h * sizeof(float), ws.up_h) &&
             alloc_hv(static_cast<size_t>(cm) * sizeof(int32_t), ws.pos_buf) &&
             alloc_hv(static_cast<size_t>(cm) * sizeof(TailAttnMeta), ws.meta_buf) &&
             alloc_hv(static_cast<size_t>(um) * sizeof(uint32_t), ws.fin_idx_buf) &&
             alloc_hv(static_cast<size_t>(um) * sizeof(uint32_t), ws.seq_idx_buf);
      }
    } else {
      ok = alloc_dev(static_cast<size_t>(cm) * h * sizeof(float), ws.h) &&
           alloc_dev(static_cast<size_t>(cm) * h * sizeof(float), ws.h2) &&
           alloc_dev(static_cast<size_t>(cm) * h * sizeof(float), ws.norm) &&
           alloc_dev(static_cast<size_t>(cm) * max_q * sizeof(float), ws.q) &&
           alloc_dev(static_cast<size_t>(cm) * max_q * sizeof(float), ws.q_norm) &&
           alloc_dev(static_cast<size_t>(cm) * max_kv * sizeof(float), ws.k) &&
           alloc_dev(static_cast<size_t>(cm) * max_kv * sizeof(float), ws.k_norm) &&
           alloc_dev(static_cast<size_t>(cm) * max_kv * sizeof(float), ws.v) &&
           alloc_dev(static_cast<size_t>(cm) * max_kv * sizeof(float), ws.v_norm) &&
           alloc_dev(static_cast<size_t>(cm) * max_q * sizeof(float), ws.attn) &&
           alloc_dev(gate_elems * sizeof(float), ws.gate) &&
           alloc_dev(gate_elems * sizeof(float), ws.up) &&
           alloc_dev(gate_elems * sizeof(float), ws.gate_act) &&
           alloc_dev(static_cast<size_t>(cm) * h * sizeof(float), ws.proj) &&
           alloc_dev(static_cast<size_t>(cm) * h * sizeof(float), ws.proj_norm) &&
           alloc_dev(static_cast<size_t>(um) * h * sizeof(float), ws.up_h) &&
           alloc_hv(static_cast<size_t>(cm) * sizeof(int32_t), ws.pos_buf) &&
           alloc_hv(static_cast<size_t>(cm) * sizeof(TailAttnMeta), ws.meta_buf) &&
           alloc_hv(static_cast<size_t>(um) * sizeof(uint32_t), ws.fin_idx_buf) &&
           alloc_hv(static_cast<size_t>(um) * sizeof(uint32_t), ws.seq_idx_buf);

      if (ok && kv_unshare_active_) {
        ok = alloc_dev(static_cast<size_t>(cm) * static_cast<size_t>(kv_unshare_rank_) * sizeof(float),
                       ws.kv_unshare_mid) &&
             alloc_dev(static_cast<size_t>(cm) * static_cast<size_t>(max_kv) * sizeof(float),
                       ws.kv_unshare_tmp);
      }

      size_t zero_elems = static_cast<size_t>(cm) * static_cast<size_t>(h);
      if (ok && ple_d > 0) {
        const size_t ple_elems =
            static_cast<size_t>(cm) * static_cast<size_t>(n_l) * static_cast<size_t>(ple_d);
        const size_t ple_stride =
            ((static_cast<size_t>(cm) * static_cast<size_t>(ple_d) + 63u) / 64u) * 64u;
        const size_t up_ple_stride =
            ((static_cast<size_t>(um) * static_cast<size_t>(ple_d) + 63u) / 64u) * 64u;
        zero_elems = std::max(zero_elems, ple_elems);
        ok = alloc_dev(ple_elems * sizeof(float), ws.ple_ctx) &&
             alloc_dev(ple_elems * sizeof(float), ws.ple_tok) &&
             alloc_dev(ple_elems * sizeof(float), ws.ple_tmp) &&
             alloc_dev(static_cast<size_t>(n_l) * ple_stride * sizeof(float), ws.ple_all) &&
             alloc_dev(static_cast<size_t>(cm) * ple_d * sizeof(float), ws.ple_gate) &&
             alloc_dev(static_cast<size_t>(cm) * ple_d * sizeof(float), ws.ple_gate_act) &&
             alloc_dev(static_cast<size_t>(n_l) * up_ple_stride * sizeof(float), ws.up_ple);
        if (ok) ws.host_ple_tok.resize(ple_elems);
      }

      if (ok) {
        ok = alloc_dev(zero_elems * sizeof(float), ws.zero_buf);
        if (ok) {
          std::vector<uint8_t> zeros(zero_elems * sizeof(float), 0u);
          ok = gpu_rt_->upload(ws.zero_buf, zeros.data(), zeros.size(), 0u, err);
        }
      }
    }

    if (ok) {
      std::vector<uint32_t> seq_idx(static_cast<size_t>(um));
      for (int32_t i = 0; i < um; ++i) seq_idx[static_cast<size_t>(i)] = static_cast<uint32_t>(i);
      ok = gpu_rt_->upload(ws.seq_idx_buf, seq_idx.data(), seq_idx.size() * sizeof(uint32_t),
                           0u, err);
    }

    if (ok) {
      const size_t slide_bytes =
          static_cast<size_t>(ws.kv_cap) * static_cast<size_t>(arch_.num_key_value_heads) *
          static_cast<size_t>(arch_.head_dim) * sizeof(uint16_t);
      const size_t full_bytes =
          static_cast<size_t>(ws.kv_cap) * static_cast<size_t>(arch_.full_kv_heads()) *
          static_cast<size_t>(arch_.global_head_dim) * sizeof(uint16_t);
      ws.tail_slide_k.resize(sliding_producers_.size());
      ws.tail_slide_v.resize(sliding_producers_.size());
      ws.tail_full_k.resize(full_producers_.size());
      ws.tail_full_v.resize(full_producers_.size());
      for (size_t i = 0; ok && i < sliding_producers_.size(); ++i) {
        ok = alloc_dev(slide_bytes, ws.tail_slide_k[i]) &&
             alloc_dev(slide_bytes, ws.tail_slide_v[i]);
      }
      for (size_t i = 0; ok && i < full_producers_.size(); ++i) {
        ok = alloc_dev(full_bytes, ws.tail_full_k[i]) &&
             alloc_dev(full_bytes, ws.tail_full_v[i]);
      }
    }

    if (!ok) {
      free_vk_tail_ws_locked();
      return false;
    }
    ws.host_h.resize(static_cast<size_t>(cm) * static_cast<size_t>(h));
    ws.allocated = true;
    return true;
  }

  bool vk_run_layer_shared_prefix(
      const SlotState& sl,
      VkTailBatchWorkspace& ws,
      int32_t layer_idx,
      int32_t M,
      int32_t prefix_len,
      uint32_t tail_kv_write_start,
      const kps::keel::gemma4_vulkan::VulkanBuffer& pos_buf,
      const kps::keel::gemma4_vulkan::VulkanBuffer& meta_buf,
      const kps::keel::gemma4_vulkan::VulkanBuffer& ple_layer_buf,
      size_t ple_layer_stride_f32,
      bool& in_batch,
      uint32_t& batch_ops,
      std::string& err) const {
    using kps::keel::gemma4_vulkan::ElementwiseMode;
    using kps::keel::gemma4_vulkan::RmsNormMode;
    using kps::keel::gemma4_vulkan::RopeMode;

    if (!vk_ensure_batch(in_batch, batch_ops, 30u, err)) return false;

    const auto& lw = layers_[static_cast<size_t>(layer_idx)];
    const int32_t h = arch_.hidden_size;
    const int32_t n_q = arch_.num_attention_heads;
    const int32_t n_kv = arch_.kv_heads_for_layer(layer_idx);
    const int32_t hd = lw.head_dim;
    const int32_t ffn = arch_.mlp_dim_for_layer(layer_idx);
    const float eps = arch_.rms_norm_eps;
    const uint32_t um = static_cast<uint32_t>(M);
    const uint32_t mh = static_cast<uint32_t>(M * h);
    const uint32_t ring = lw.is_full ? 0u : static_cast<uint32_t>(slot_ring_tokens_);
    const uint32_t swa = lw.is_full ? 0u : static_cast<uint32_t>(arch_.sliding_window);
    const RopeMode rope_mode = lw.is_full ? RopeMode::Proportional : RopeMode::DefaultFull;
    const float theta = lw.is_full ? arch_.full_rope.theta : arch_.sliding_rope.theta;
    const float p_rot =
        lw.is_full ? arch_.full_rope.partial_rotary_factor : arch_.sliding_rope.partial_rotary_factor;
    const uint32_t rot_dim =
        static_cast<uint32_t>(std::max(2, static_cast<int32_t>(std::lround(hd * p_rot))));

    if (!gpu_rt_->dispatch_rmsnorm(ws.h, &lw.input_ln.vk_buf, ws.norm, um,
                                   static_cast<uint32_t>(h), RmsNormMode::ScaledBF16, eps, err) ||
        !vk_linear(ws.norm, lw.q_proj, ws.q, M, err) ||
        !gpu_rt_->dispatch_rmsnorm(ws.q, &lw.q_norm.vk_buf, ws.q_norm,
                                   um * static_cast<uint32_t>(n_q), static_cast<uint32_t>(hd),
                                   RmsNormMode::ScaledBF16, eps, err) ||
        !gpu_rt_->dispatch_rope(ws.q_norm, pos_buf, um, static_cast<uint32_t>(n_q),
                                static_cast<uint32_t>(hd), rot_dim, rope_mode, theta, err)) {
      return false;
    }

    const int32_t prod_layer =
        (lw.is_kv_shared && !lw.has_kv_unshare) ? lw.producer_layer : layer_idx;
    const int32_t kv_idx = layer_to_kv_idx_[static_cast<size_t>(prod_layer)];
    const auto& tail_k = lw.is_full ? ws.tail_full_k[static_cast<size_t>(kv_idx)]
                                    : ws.tail_slide_k[static_cast<size_t>(kv_idx)];
    const auto& tail_v = lw.is_full ? ws.tail_full_v[static_cast<size_t>(kv_idx)]
                                    : ws.tail_slide_v[static_cast<size_t>(kv_idx)];
    const auto& pfx_k = (prefix_len > 0 &&
                         (!lw.is_full || static_cast<size_t>(kv_idx) < sl.vk_full_k.size()))
                            ? (lw.is_full ? sl.vk_full_k[static_cast<size_t>(kv_idx)].vk_buf
                                          : sl.vk_slide_k[static_cast<size_t>(kv_idx)].vk_buf)
                            : tail_k;
    const auto& pfx_v = (prefix_len > 0 &&
                         (!lw.is_full || static_cast<size_t>(kv_idx) < sl.vk_full_v.size()))
                            ? (lw.is_full ? sl.vk_full_v[static_cast<size_t>(kv_idx)].vk_buf
                                          : sl.vk_slide_v[static_cast<size_t>(kv_idx)].vk_buf)
                            : tail_v;

    if (!lw.is_kv_shared) {
      if (!vk_linear(ws.norm, lw.k_proj, ws.k, M, err) ||
          !gpu_rt_->dispatch_rmsnorm(ws.k, &lw.k_norm.vk_buf, ws.k_norm,
                                     um * static_cast<uint32_t>(n_kv), static_cast<uint32_t>(hd),
                                     RmsNormMode::ScaledBF16, eps, err) ||
          !gpu_rt_->dispatch_rope(ws.k_norm, pos_buf, um, static_cast<uint32_t>(n_kv),
                                  static_cast<uint32_t>(hd), rot_dim, rope_mode, theta, err) ||
          !vk_linear(ws.norm, lw.k_eq_v ? lw.k_proj : lw.v_proj, ws.v, M, err) ||
          !gpu_rt_->dispatch_rmsnorm(ws.v, nullptr, ws.v_norm,
                                     um * static_cast<uint32_t>(n_kv), static_cast<uint32_t>(hd),
                                     RmsNormMode::Unscaled, eps, err) ||
          !gpu_rt_->dispatch_kv_write_fp16(ws.k_norm, ws.v_norm, tail_k, tail_v, um,
                                           static_cast<uint32_t>(n_kv), static_cast<uint32_t>(hd),
                                           tail_kv_write_start, 0u, err)) {
        return false;
      }
      if (kv_unshare_active_ && layer_idx == last_full_src_) {
        if (!vk_write_kv_unshare_upper(
                ws.norm, ws.k, ws.v, ws.kv_unshare_mid, ws.kv_unshare_tmp,
                ws.k_norm, ws.v_norm, pos_buf,
                [&](int32_t kvi) -> const auto& { return ws.tail_full_k[static_cast<size_t>(kvi)]; },
                [&](int32_t kvi) -> const auto& { return ws.tail_full_v[static_cast<size_t>(kvi)]; },
                M, tail_kv_write_start, in_batch, batch_ops, err)) {
          return false;
        }
      }
    }

    if (!gpu_rt_->dispatch_attn_shared_prefix(
            ws.q_norm, pfx_k, pfx_v, tail_k, tail_v, meta_buf, ws.attn,
            static_cast<uint32_t>(n_q), static_cast<uint32_t>(n_kv), static_cast<uint32_t>(hd),
            um, swa, ring, 1.0f, err) ||
        !vk_linear(ws.attn, lw.o_proj, ws.proj, M, err) ||
        !gpu_rt_->dispatch_rmsnorm(ws.proj, &lw.post_attn_ln.vk_buf, ws.proj_norm, um,
                                   static_cast<uint32_t>(h), RmsNormMode::ScaledBF16, eps, err) ||
        !gpu_rt_->dispatch_elementwise(ws.h, &ws.proj_norm, ws.h2, mh,
                                       ElementwiseMode::ScaledResidualAdd, 1.0f, 0.0f, err)) {
      return false;
    }

    if (!gpu_rt_->dispatch_rmsnorm(ws.h2, &lw.pre_ffn_ln.vk_buf, ws.norm, um,
                                   static_cast<uint32_t>(h), RmsNormMode::ScaledBF16, eps, err)) {
      return false;
    }
    gpu_rt_->set_auto_barrier(false);
    const bool mlp_gu_ok =
        vk_linear(ws.norm, lw.gate_proj, ws.gate, M, err) &&
        vk_linear(ws.norm, lw.up_proj, ws.up, M, err, /*same_input=*/true);
    gpu_rt_->set_auto_barrier(true);
    gpu_rt_->emit_barrier();
    if (!mlp_gu_ok ||
        !gpu_rt_->dispatch_elementwise(ws.gate, &ws.up, ws.gate_act,
                                       static_cast<uint32_t>(M * ffn), ElementwiseMode::GeGLU,
                                       0.0f, 0.0f, err) ||
        !vk_linear(ws.gate_act, lw.down_proj, ws.proj, M, err) ||
        !gpu_rt_->dispatch_rmsnorm(ws.proj, &lw.post_ffn_ln.vk_buf, ws.proj_norm, um,
                                   static_cast<uint32_t>(h), RmsNormMode::ScaledBF16, eps, err) ||
        !gpu_rt_->dispatch_elementwise(ws.h2, &ws.proj_norm, ws.h, mh,
                                       ElementwiseMode::ScaledResidualAdd, 1.0f, 0.0f, err)) {
      return false;
    }

    if (arch_.ple_dim > 0) {
      const int32_t ple_d = arch_.ple_dim;
      auto ple_slice = ple_layer_buf;
      ple_slice.offset +=
          static_cast<uint64_t>(layer_idx) * static_cast<uint64_t>(ple_layer_stride_f32) *
          sizeof(float);
      if (!vk_linear(ws.h, lw.ple_gate, ws.ple_gate, M, err) ||
          !gpu_rt_->dispatch_elementwise(ws.ple_gate, &ple_slice, ws.ple_gate_act,
                                         static_cast<uint32_t>(M * ple_d),
                                         ElementwiseMode::GeGLU, 0.0f, 0.0f, err) ||
          !vk_linear(ws.ple_gate_act, lw.ple_proj, ws.proj, M, err) ||
          !gpu_rt_->dispatch_rmsnorm(ws.proj, &lw.post_ple_ln.vk_buf, ws.proj_norm, um,
                                     static_cast<uint32_t>(h), RmsNormMode::ScaledBF16, eps, err) ||
          !gpu_rt_->dispatch_elementwise(ws.h, &ws.proj_norm, ws.h2, mh,
                                         ElementwiseMode::ScaledResidualAdd, 1.0f, 0.0f, err) ||
          !gpu_rt_->dispatch_elementwise(ws.zero_buf, &ws.h2, ws.h, mh,
                                         ElementwiseMode::ScaledResidualAdd, lw.layer_scalar, 0.0f,
                                         err)) {
        return false;
      }
    } else if (lw.layer_scalar != 1.0f) {
      if (!gpu_rt_->dispatch_elementwise(ws.zero_buf, &ws.h, ws.h2, mh,
                                         ElementwiseMode::ScaledResidualAdd, lw.layer_scalar, 0.0f,
                                         err) ||
          !gpu_rt_->dispatch_elementwise(ws.zero_buf, &ws.h2, ws.h, mh,
                                         ElementwiseMode::ScaledResidualAdd, 1.0f, 0.0f, err)) {
        return false;
      }
    }
    return true;
  }

  bool eval_shared_prefix_tails_batch_vulkan(
      int32_t slot,
      const Gemma4TailItem* tails,
      size_t n_tails,
      int32_t loop_passes,
      bool compute_logits,
      bool compute_choice,
      std::vector<Gemma4ForwardResult>& out_results,
      std::string& err,
      const bool* cancel_flag,
      const std::function<bool()>& cancel_cb) {
    using kps::keel::gemma4_vulkan::ElementwiseMode;
    using kps::keel::gemma4_vulkan::GemmDtype;
    using kps::keel::gemma4_vulkan::RmsNormMode;

    auto& sl = slots_[static_cast<size_t>(slot)];
    const int32_t h = arch_.hidden_size;
    const int32_t n_l = arch_.num_hidden_layers;
    const int32_t ple_d = arch_.ple_dim;
    const int32_t first_shared = arch_.first_kv_shared_layer();

    // Ensure lazy tail workspace under vulkan_exec_mu_; fall back cleanly if VRAM is tight.
    bool ws_ready = false;
    int32_t kv_cap = 2048;
    int32_t chunk_max = 256;
    int32_t upper_max = 64;
    {
      DeviceTurn turn(*this);
      std::string ws_err;
      if (ensure_vk_tail_ws_locked(ws_err)) {
        ws_ready = true;
        kv_cap = vk_tail_ws_.kv_cap;
        chunk_max = vk_tail_ws_.chunk_max;
        upper_max = vk_tail_ws_.upper_max;
      }
    }
    if (!ws_ready) {
      const auto cp = save_seal_checkpoint(slot, 0u);
      for (size_t q = 0; q < n_tails; ++q) {
        if ((cancel_flag && *cancel_flag) || (cancel_cb && cancel_cb())) {
          std::string rerr;
          (void)rollback_slot(cp, rerr);
          err = "Gemma4Engine: cancelled during tail batch";
          return false;
        }
        if (q > 0u) {
          std::string rerr;
          if (!rollback_slot(cp, rerr)) {
            err = "Gemma4Engine: rollback failed: " + rerr;
            return false;
          }
        }
        if (!prefill_and_eval(slot, tails[q].token_ids, tails[q].n_tokens,
                              tails[q].media_spans, tails[q].n_media_spans,
                              loop_passes, compute_logits, compute_choice,
                              out_results[q], err, cancel_flag, cancel_cb)) {
          std::string rerr;
          (void)rollback_slot(cp, rerr);
          return false;
        }
      }
      std::string rerr;
      (void)rollback_slot(cp, rerr);
      return true;
    }

    size_t q_cursor = 0u;
    while (q_cursor < n_tails) {
      if ((cancel_flag && *cancel_flag) || (cancel_cb && cancel_cb())) {
        err = "Gemma4Engine: cancelled during Vulkan tail batch";
        return false;
      }

      // Single tail larger than kv_cap: evaluate cleanly with checkpoint+rollback.
      if (tails[q_cursor].n_tokens > static_cast<size_t>(kv_cap)) {
        const auto cp = save_seal_checkpoint(slot, 0u);
        if (!prefill_and_eval(slot, tails[q_cursor].token_ids, tails[q_cursor].n_tokens,
                              tails[q_cursor].media_spans, tails[q_cursor].n_media_spans,
                              loop_passes, compute_logits, compute_choice,
                              out_results[q_cursor], err, cancel_flag, cancel_cb)) {
          std::string rerr;
          (void)rollback_slot(cp, rerr);
          return false;
        }
        std::string rerr;
        if (!rollback_slot(cp, rerr)) {
          err = "Gemma4Engine: rollback failed after oversized tail: " + rerr;
          return false;
        }
        ++q_cursor;
        continue;
      }

      // Pack a group of complete tails fitting within (upper_max, kv_cap).
      size_t q_end = q_cursor;
      size_t group_tokens = 0u;
      std::vector<uint32_t> tail_bases;
      std::vector<uint32_t> tail_lens;
      while (q_end < n_tails &&
             (q_end - q_cursor) < static_cast<size_t>(upper_max) &&
             group_tokens + tails[q_end].n_tokens <= static_cast<size_t>(kv_cap)) {
        tail_bases.push_back(static_cast<uint32_t>(group_tokens));
        tail_lens.push_back(static_cast<uint32_t>(tails[q_end].n_tokens));
        group_tokens += tails[q_end].n_tokens;
        ++q_end;
      }
      const size_t q_cnt = q_end - q_cursor;

      // Flatten tokens, media pointers, local positions, and tail ownership for the group.
      std::vector<uint32_t> packed_ids(group_tokens);
      std::vector<const float*> packed_mm(group_tokens, nullptr);
      std::vector<uint32_t> packed_owner(group_tokens);
      std::vector<uint32_t> packed_local_pos(group_tokens);
      for (size_t gq = 0; gq < q_cnt; ++gq) {
        const auto& t = tails[q_cursor + gq];
        const uint32_t base = tail_bases[gq];
        std::memcpy(packed_ids.data() + base, t.token_ids, t.n_tokens * sizeof(uint32_t));
        for (size_t k = 0; k < t.n_tokens; ++k) {
          packed_owner[base + k] = static_cast<uint32_t>(gq);
          packed_local_pos[base + k] = static_cast<uint32_t>(k);
        }
        for (size_t s = 0; s < t.n_media_spans; ++s) {
          const auto& sp = t.media_spans[s];
          for (size_t k = 0; k < sp.length; ++k) {
            packed_mm[base + sp.start_pos + k] =
                sp.embeddings + k * static_cast<size_t>(h);
          }
        }
      }

      std::vector<float> up_hidden_host(q_cnt * static_cast<size_t>(h));
      {
        std::lock_guard<std::mutex> slot_lk(sl.mu);
        DeviceTurn turn(*this);
        const int32_t prefix_len = sl.seq_len;
        auto& ws = vk_tail_ws_;
        const size_t up_ple_stride_f32 =
            (ple_d > 0) ? (((q_cnt * static_cast<size_t>(ple_d) + 63u) / 64u) * 64u) : 0u;

        // 1. Run lower KV-producing layers across chunk_max-token micro-batches.
        size_t c_start = 0u;
        size_t next_fin_q = 0u;
        while (c_start < group_tokens) {
          if ((cancel_flag && *cancel_flag) || (cancel_cb && cancel_cb())) {
            err = "Gemma4Engine: cancelled during Vulkan tail lower pass";
            return false;
          }
          const size_t cur_m = std::min<size_t>(static_cast<size_t>(chunk_max),
                                                group_tokens - c_start);
          const int32_t M = static_cast<int32_t>(cur_m);

          // Gather token embeddings & PLE tokens into ws.host_h / ws.host_ple_tok.
          const float emb_scale = arch_.embed_scale();
          for (int32_t m = 0; m < M; ++m) {
            const size_t gi = c_start + static_cast<size_t>(m);
            if (packed_mm[gi] != nullptr) {
              std::memcpy(ws.host_h.data() + static_cast<size_t>(m) * h, packed_mm[gi],
                          static_cast<size_t>(h) * sizeof(float));
            } else {
              const uint32_t tid = packed_ids[gi];
              if (!embed_tokens_tv_->gather_rows_f32(
                      &tid, 1u, static_cast<size_t>(h), emb_scale,
                      ws.host_h.data() + static_cast<size_t>(m) * h, err)) {
                return false;
              }
            }
          }
          if (ple_d > 0) {
            const float ple_scale = arch_.ple_embed_scale();
            std::vector<uint32_t> ple_ids(cur_m);
            for (size_t m = 0; m < cur_m; ++m) {
              const size_t gi = c_start + m;
              uint32_t tid = packed_ids[gi];
              if (packed_mm[gi] != nullptr || tid >= arch_.vocab_size_per_layer_input) {
                tid = arch_.tokens.pad_token_id;
              }
              ple_ids[m] = tid;
            }
            if (!embed_ple_tv_->gather_rows_f32(
                    ple_ids.data(), cur_m, static_cast<size_t>(n_l) * static_cast<size_t>(ple_d),
                    ple_scale, ws.host_ple_tok.data(), err)) {
              return false;
            }
          }

          // Identify contiguous finished tails whose final token lies in [c_start, c_start + cur_m).
          const size_t fin_q_start = next_fin_q;
          std::vector<uint32_t> fin_local_rows;
          while (next_fin_q < q_cnt) {
            const size_t last_gi =
                static_cast<size_t>(tail_bases[next_fin_q]) + tail_lens[next_fin_q] - 1u;
            if (last_gi >= c_start + cur_m) break;
            fin_local_rows.push_back(static_cast<uint32_t>(last_gi - c_start));
            ++next_fin_q;
          }

          std::vector<int32_t> pos_arr(cur_m);
          std::vector<TailAttnMeta> meta_arr(cur_m);
          for (size_t m = 0; m < cur_m; ++m) {
            const size_t gi = c_start + m;
            const uint32_t owner = packed_owner[gi];
            const uint32_t lpos = packed_local_pos[gi];
            pos_arr[m] = prefix_len + static_cast<int32_t>(lpos);
            meta_arr[m] = {tail_bases[owner], lpos, static_cast<uint32_t>(prefix_len), 0u};
          }

          if (!gpu_rt_->upload(ws.h, ws.host_h.data(),
                               static_cast<size_t>(M * h) * sizeof(float), 0u, err) ||
              !gpu_rt_->upload(ws.pos_buf, pos_arr.data(), cur_m * sizeof(int32_t), 0u, err) ||
              !gpu_rt_->upload(ws.meta_buf, meta_arr.data(), cur_m * sizeof(TailAttnMeta), 0u,
                               err)) {
            return false;
          }
          if (!fin_local_rows.empty()) {
            if (!gpu_rt_->upload(ws.fin_idx_buf, fin_local_rows.data(),
                                 fin_local_rows.size() * sizeof(uint32_t), 0u, err)) {
              return false;
            }
          }

          bool in_batch = false;
          uint32_t batch_ops = 0u;
          size_t ple_layer_stride_f32 = 0u;
          if (ple_d > 0) {
            const size_t ple_count =
                cur_m * static_cast<size_t>(n_l) * static_cast<size_t>(ple_d);
            ple_layer_stride_f32 =
                ((cur_m * static_cast<size_t>(ple_d) + 63u) / 64u) * 64u;
            const float inv_sqrt_h = 1.0f / std::sqrt(static_cast<float>(h));
            const float inv_sqrt_2 = 1.0f / std::sqrt(2.0f);
            if (!gpu_rt_->upload(ws.ple_tok, ws.host_ple_tok.data(), ple_count * sizeof(float),
                                 0u, err)) {
              return false;
            }
            if (!vk_ensure_batch(in_batch, batch_ops, 8u, err)) return false;
            if (!gpu_rt_->dispatch_gemm(ple_model_proj_.vk_buf, ws.h, nullptr, ws.ple_ctx,
                                        static_cast<uint32_t>(n_l * ple_d),
                                        static_cast<uint32_t>(h), static_cast<uint32_t>(M),
                                        ple_model_proj_dtype(),
                                        static_cast<uint32_t>(n_l * ple_d), err) ||
                !gpu_rt_->dispatch_elementwise(ws.zero_buf, &ws.ple_ctx, ws.ple_tmp,
                                               static_cast<uint32_t>(ple_count),
                                               ElementwiseMode::ScaledResidualAdd, inv_sqrt_h, 0.0f,
                                               err) ||
                !gpu_rt_->dispatch_rmsnorm(ws.ple_tmp, &ple_proj_norm_.vk_buf, ws.ple_ctx,
                                           static_cast<uint32_t>(M * n_l),
                                           static_cast<uint32_t>(ple_d), RmsNormMode::ScaledBF16,
                                           arch_.rms_norm_eps, err) ||
                !gpu_rt_->dispatch_elementwise(ws.ple_ctx, &ws.ple_tok, ws.ple_tmp,
                                               static_cast<uint32_t>(ple_count),
                                               ElementwiseMode::ScaledResidualAdd, 1.0f, 0.0f,
                                               err) ||
                !gpu_rt_->dispatch_elementwise(ws.zero_buf, &ws.ple_tmp, ws.ple_ctx,
                                               static_cast<uint32_t>(ple_count),
                                               ElementwiseMode::ScaledResidualAdd, inv_sqrt_2, 0.0f,
                                               err) ||
                !gpu_rt_->dispatch_layout_ops(ws.ple_ctx, nullptr, ws.ple_all, 0u,
                                              static_cast<uint32_t>(M), static_cast<uint32_t>(n_l),
                                              static_cast<uint32_t>(ple_d),
                                              static_cast<uint32_t>(ple_layer_stride_f32), 0u,
                                              static_cast<uint32_t>(ple_count), err)) {
              return false;
            }
            if (!fin_local_rows.empty()) {
              const uint32_t qf = static_cast<uint32_t>(fin_local_rows.size());
              if (!gpu_rt_->dispatch_layout_ops(
                      ws.ple_ctx, &ws.fin_idx_buf, ws.up_ple, 2u, qf, static_cast<uint32_t>(n_l),
                      static_cast<uint32_t>(ple_d), static_cast<uint32_t>(up_ple_stride_f32),
                      static_cast<uint32_t>(fin_q_start),
                      qf * static_cast<uint32_t>(n_l * ple_d), err)) {
                return false;
              }
            }
          }

          for (int32_t i = 0; i < first_shared; ++i) {
            const auto& eg = layers_[static_cast<size_t>(i)].engram;
            if (eg.active) {
              if (in_batch) {
                if (!gpu_rt_->end_and_submit(err)) return false;
                in_batch = false;
                batch_ops = 0u;
              }
              const size_t h_bytes = cur_m * static_cast<size_t>(h) * sizeof(float);
              if (!gpu_rt_->download(ws.host_h.data(), ws.h, h_bytes, 0u, err)) return false;
              if (eg.version == 3) {
                for (size_t m = 0; m < cur_m; ++m) {
                  const size_t gi = c_start + m;
                  const size_t gq = packed_owner[gi];
                  const int32_t loc = static_cast<int32_t>(packed_local_pos[gi]);
                  const int32_t p = prefix_len + loc;
                  const uint32_t tbase = tail_bases[gq];
                  const uint32_t tlen = tail_lens[gq];
                  auto tok_at = [&](int32_t ap) -> uint32_t {
                    if (ap < 0) return 0u;
                    if (ap < prefix_len) {
                      return (static_cast<size_t>(ap) < sl.token_history.size())
                                 ? sl.token_history[static_cast<size_t>(ap)]
                                 : 0u;
                    }
                    const uint32_t li = static_cast<uint32_t>(ap - prefix_len);
                    return (li < tlen) ? packed_ids[tbase + li] : 0u;
                  };
                  if (!apply_engram_v3_range_host(
                          ws.host_h.data() + m * static_cast<size_t>(h), p, 1, tok_at, eg, h,
                          arch_.rms_norm_eps, 0, err)) {
                    return false;
                  }
                }
              } else {
                std::vector<EngramTriple> triples(cur_m);
                for (size_t m = 0; m < cur_m; ++m) {
                  const size_t gi = c_start + m;
                  const size_t gq = packed_owner[gi];
                  const int32_t loc = static_cast<int32_t>(packed_local_pos[gi]);
                  const int32_t p = prefix_len + loc;
                  const uint32_t tbase = tail_bases[gq];
                  const uint32_t tlen = tail_lens[gq];
                  auto tok_at = [&](int32_t ap) -> uint32_t {
                    if (ap < 0) return 0u;
                    if (ap < prefix_len) {
                      return (static_cast<size_t>(ap) < sl.token_history.size())
                                 ? sl.token_history[static_cast<size_t>(ap)]
                                 : 0u;
                    }
                    const uint32_t li = static_cast<uint32_t>(ap - prefix_len);
                    return (li < tlen) ? packed_ids[tbase + li] : 0u;
                  };
                  triples[m] = make_engram_triple_at(p, tok_at);
                }
                if (!apply_engram_triples_host(ws.host_h.data(), triples.data(), M, eg, h,
                                               arch_.rms_norm_eps, err)) {
                  return false;
                }
              }
              if (!gpu_rt_->upload(ws.h, ws.host_h.data(), h_bytes, 0u, err)) {
                return false;
              }
            }
            if (!vk_run_layer_shared_prefix(
                    sl, ws, i, M, prefix_len, static_cast<uint32_t>(c_start),
                    ws.pos_buf, ws.meta_buf, ws.ple_all, ple_layer_stride_f32,
                    in_batch, batch_ops, err)) {
              return false;
            }
          }

          if (!fin_local_rows.empty()) {
            const uint32_t qf = static_cast<uint32_t>(fin_local_rows.size());
            if (!vk_ensure_batch(in_batch, batch_ops, 1u, err) ||
                !gpu_rt_->dispatch_layout_ops(
                    ws.h, &ws.fin_idx_buf, ws.up_h, 1u, qf, static_cast<uint32_t>(h),
                    static_cast<uint32_t>(fin_q_start), 0u, 0u,
                    qf * static_cast<uint32_t>(h), err)) {
              return false;
            }
          }
          if (in_batch && !gpu_rt_->end_and_submit(err)) return false;
          c_start += cur_m;
        }

        // 2. Run upper KV-shared layers ONCE batched across all q_cnt final tokens!
        std::vector<int32_t> pos_up(q_cnt);
        std::vector<TailAttnMeta> meta_up(q_cnt);
        for (size_t gq = 0; gq < q_cnt; ++gq) {
          const uint32_t last_local = tail_lens[gq] - 1u;
          pos_up[gq] = prefix_len + static_cast<int32_t>(last_local);
          meta_up[gq] = {tail_bases[gq], last_local, static_cast<uint32_t>(prefix_len), 0u};
        }
        if (!gpu_rt_->upload(ws.pos_buf, pos_up.data(), q_cnt * sizeof(int32_t), 0u, err) ||
            !gpu_rt_->upload(ws.meta_buf, meta_up.data(), q_cnt * sizeof(TailAttnMeta), 0u, err)) {
          return false;
        }

        bool in_batch = false;
        uint32_t batch_ops = 0u;
        const int32_t mq = static_cast<int32_t>(q_cnt);
        if (!vk_ensure_batch(in_batch, batch_ops, 2u, err) ||
            !gpu_rt_->dispatch_layout_ops(
                ws.up_h, &ws.seq_idx_buf, ws.h, 1u, static_cast<uint32_t>(q_cnt),
                static_cast<uint32_t>(h), 0u, 0u, 0u,
                static_cast<uint32_t>(q_cnt * static_cast<size_t>(h)), err)) {
          return false;
        }

        auto apply_vk_upper_engram = [&](int32_t layer_i, int32_t loop_step) -> bool {
          const auto& eg = layers_[static_cast<size_t>(layer_i)].engram;
          if (!eg.active) return true;
          if (in_batch) {
            if (!gpu_rt_->end_and_submit(err)) return false;
            in_batch = false;
            batch_ops = 0u;
          }
          const size_t h_bytes = q_cnt * static_cast<size_t>(h) * sizeof(float);
          if (ws.host_h.size() < q_cnt * static_cast<size_t>(h)) {
            ws.host_h.resize(q_cnt * static_cast<size_t>(h));
          }
          if (!gpu_rt_->download(ws.host_h.data(), ws.h, h_bytes, 0u, err)) return false;
          if (eg.version == 3) {
            for (size_t gq = 0; gq < q_cnt; ++gq) {
              const uint32_t tbase = tail_bases[gq];
              const uint32_t tlen = tail_lens[gq];
              const int32_t p = prefix_len + static_cast<int32_t>(tlen - 1u);
              auto tok_at = [&](int32_t ap) -> uint32_t {
                if (ap < 0) return 0u;
                if (ap < prefix_len) {
                  return (static_cast<size_t>(ap) < sl.token_history.size())
                             ? sl.token_history[static_cast<size_t>(ap)]
                             : 0u;
                }
                const uint32_t li = static_cast<uint32_t>(ap - prefix_len);
                return (li < tlen) ? packed_ids[tbase + li] : 0u;
              };
              if (!apply_engram_v3_range_host(
                      ws.host_h.data() + gq * static_cast<size_t>(h), p, 1, tok_at, eg, h,
                      arch_.rms_norm_eps, loop_step, err)) {
                return false;
              }
            }
            return gpu_rt_->upload(ws.h, ws.host_h.data(), h_bytes, 0u, err);
          }
          std::vector<EngramTriple> triples(q_cnt);
          for (size_t gq = 0; gq < q_cnt; ++gq) {
            const uint32_t tbase = tail_bases[gq];
            const uint32_t tlen = tail_lens[gq];
            const int32_t loc = static_cast<int32_t>(tlen - 1u);
            const int32_t p = prefix_len + loc;
            auto tok_at = [&](int32_t ap) -> uint32_t {
              if (ap < 0) return 0u;
              if (ap < prefix_len) {
                return (static_cast<size_t>(ap) < sl.token_history.size())
                           ? sl.token_history[static_cast<size_t>(ap)]
                           : 0u;
              }
              const uint32_t li = static_cast<uint32_t>(ap - prefix_len);
              return (li < tlen) ? packed_ids[tbase + li] : 0u;
            };
            triples[gq] = make_engram_triple_at(p, tok_at);
          }
          return apply_engram_triples_host(ws.host_h.data(), triples.data(), mq, eg, h,
                                           arch_.rms_norm_eps, err) &&
                 gpu_rt_->upload(ws.h, ws.host_h.data(), h_bytes, 0u, err);
        };

        if (loop_passes <= 1) {
          for (int32_t i = first_shared; i < n_l; ++i) {
            if (!apply_vk_upper_engram(i, 0)) return false;
            if (!vk_run_layer_shared_prefix(
                    sl, ws, i, mq, prefix_len, 0u, ws.pos_buf, ws.meta_buf,
                    ws.up_ple, up_ple_stride_f32, in_batch, batch_ops, err)) {
              return false;
            }
          }
        } else {
          const int32_t loop_s = arch_.upper_loop.start_layer;
          const int32_t loop_e = arch_.upper_loop.end_layer;
          for (int32_t i = first_shared; i < loop_s; ++i) {
            if (!apply_vk_upper_engram(i, 0)) return false;
            if (!vk_run_layer_shared_prefix(
                    sl, ws, i, mq, prefix_len, 0u, ws.pos_buf, ws.meta_buf,
                    ws.up_ple, up_ple_stride_f32, in_batch, batch_ops, err)) {
              return false;
            }
          }
          if (in_batch) {
            if (!gpu_rt_->end_and_submit(err)) return false;
            in_batch = false;
            batch_ops = 0u;
          }
          std::vector<float> hb(q_cnt * static_cast<size_t>(h));
          std::vector<float> hp(q_cnt * static_cast<size_t>(h));
          std::vector<float> hi(q_cnt * static_cast<size_t>(h));
          if (!gpu_rt_->download(hb.data(), ws.h, hb.size() * sizeof(float), 0u, err)) {
            return false;
          }
          for (int32_t pass = 0; pass < loop_passes; ++pass) {
            if (pass > 0) {
              if (in_batch) {
                if (!gpu_rt_->end_and_submit(err)) return false;
                in_batch = false;
                batch_ops = 0u;
              }
              if (!gpu_rt_->download(hp.data(), ws.h, hp.size() * sizeof(float), 0u, err)) {
                return false;
              }
              for (size_t gq = 0; gq < q_cnt; ++gq) {
                const float* rb = hb.data() + gq * static_cast<size_t>(h);
                const float* rp = hp.data() + gq * static_cast<size_t>(h);
                float* ri = hi.data() + gq * static_cast<size_t>(h);
                if (!upper_loop_g_res_host_.empty()) {
                  const int32_t glen = static_cast<int32_t>(upper_loop_g_res_host_.size());
                  for (int32_t d = 0; d < h; ++d) {
                    const float g = (glen == 1) ? upper_loop_g_res_host_[0]
                                                : upper_loop_g_res_host_[static_cast<size_t>(d)];
                    ri[d] = rb[d] + std::tanh(g) * (rp[d] - rb[d]);
                  }
                } else {
                  double sb = 0.0, sp = 0.0;
                  for (int32_t d = 0; d < h; ++d) {
                    sb += static_cast<double>(rb[d]) * rb[d];
                    sp += static_cast<double>(rp[d]) * rp[d];
                  }
                  const float rms_b = static_cast<float>(std::sqrt(sb / h));
                  const float rms_p = std::max(static_cast<float>(std::sqrt(sp / h)), 1e-6f);
                  const float ratio = rms_b / rms_p;
                  const float alpha = arch_.upper_loop.damping_alpha;
                  for (int32_t d = 0; d < h; ++d) {
                    ri[d] = (1.0f - alpha) * rb[d] + alpha * (rp[d] * ratio);
                  }
                }
              }
              if (!gpu_rt_->upload(ws.h, hi.data(), hi.size() * sizeof(float), 0u, err)) {
                return false;
              }
            }
            for (int32_t i = loop_s; i < loop_e; ++i) {
              if (!apply_vk_upper_engram(i, pass)) return false;
              if (!vk_run_layer_shared_prefix(
                      sl, ws, i, mq, prefix_len, 0u, ws.pos_buf, ws.meta_buf,
                      ws.up_ple, up_ple_stride_f32, in_batch, batch_ops, err)) {
                return false;
              }
            }
          }
          for (int32_t i = loop_e; i < n_l; ++i) {
            if (!apply_vk_upper_engram(i, 0)) return false;
            if (!vk_run_layer_shared_prefix(
                    sl, ws, i, mq, prefix_len, 0u, ws.pos_buf, ws.meta_buf,
                    ws.up_ple, up_ple_stride_f32, in_batch, batch_ops, err)) {
              return false;
            }
          }
        }

        // 3. Final RMSNorm across all q_cnt rows & single D2H download.
        if (!vk_ensure_batch(in_batch, batch_ops, 1u, err) ||
            !gpu_rt_->dispatch_rmsnorm(ws.h, &final_norm_.vk_buf, ws.norm,
                                       static_cast<uint32_t>(q_cnt), static_cast<uint32_t>(h),
                                       RmsNormMode::ScaledBF16, arch_.rms_norm_eps, err)) {
          return false;
        }
        if (in_batch && !gpu_rt_->end_and_submit(err)) return false;
        if (!gpu_rt_->download(up_hidden_host.data(), ws.norm,
                               up_hidden_host.size() * sizeof(float), 0u, err)) {
          return false;
        }
      }

      // 4. Score choice_lm / lm_head for all q_cnt items on CPU (locks released).
      for (size_t gq = 0; gq < q_cnt; ++gq) {
        auto& out = out_results[q_cursor + gq];
        out.last_hidden.assign(
            up_hidden_host.data() + gq * static_cast<size_t>(h),
            up_hidden_host.data() + (gq + 1u) * static_cast<size_t>(h));
        out.loop_passes_used = loop_passes;
        if (compute_choice) {
          if (!score_choice_letters(out.last_hidden.data(), out.choice_logits, out.choice_tau,
                                    err)) {
            return false;
          }
        }
        if (compute_logits) {
          if (!compute_tiled_lm_head(out.last_hidden.data(), out.logits, out.argmax_token, err)) {
            return false;
          }
        }
      }

      q_cursor = q_end;
    }
    return true;
  }
#endif
#endif

  // Tiled lm_head (8,192 rows/tile) directly reading host-mmap'd embed_tokens.
  bool compute_tiled_lm_head(
      const float* hidden_f32,
      std::vector<float>& out_logits,
      int32_t& out_argmax,
      std::string& err) {
    const int32_t h = arch_.hidden_size;
    const uint32_t vocab = arch_.vocab_size;
    const float cap = arch_.final_logit_softcapping;
    const int32_t tile_rows = opts_.lm_head_tile_rows;
    out_logits.resize(vocab);

#if defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL
    if (active_backend_ == Gemma4BackendKind::Metal &&
        embed_tokens_tv_->dtype == Gemma4TensorDtype::BF16) {
      std::lock_guard<std::mutex> lm_lk(metal_lm_mu_);
      std::memcpy(metal_lm_hidden_.f32_mut(), hidden_f32, static_cast<size_t>(h) * sizeof(float));
      for (uint32_t v0 = 0u; v0 < vocab; v0 += static_cast<uint32_t>(tile_rows)) {
        const uint32_t cur_rows = std::min<uint32_t>(static_cast<uint32_t>(tile_rows), vocab - v0);
        const size_t src_off = static_cast<size_t>(v0) * static_cast<size_t>(h) * sizeof(uint16_t);
        const size_t cur_bytes = static_cast<size_t>(cur_rows) * static_cast<size_t>(h) * sizeof(uint16_t);
        std::memcpy(scratch_lm_tile_.u8_mut(), embed_tokens_tv_->data + src_off, cur_bytes);

        catalyst_metal::MetalBurstBuilder bb(*metal_dev_);
        if (!bb.begin(err)) return false;
        if (!bb.push_args(*mk_.matmul_bf16, cur_rows, 1u, 1u, 128u, 1u, 1u, true, err,
                          metal_lm_hidden_.dev_ptr(), scratch_lm_tile_.dev_ptr(),
                          scratch_lm_logits_tile_.dev_ptr(), 1, static_cast<int32_t>(cur_rows), h)) {
          return false;
        }
        if (cap > 0.0f) {
          const uint32_t sc_gx = (cur_rows + 255u) / 256u;
          if (!bb.push_args(*mk_.softcap, sc_gx, 1u, 1u, 256u, 1u, 1u, true, err,
                            scratch_lm_logits_tile_.dev_ptr(), static_cast<uint64_t>(cur_rows), cap)) {
            return false;
          }
        }
        if (!bb.submit_and_wait(err)) return false;
        std::memcpy(out_logits.data() + v0, scratch_lm_logits_tile_.f32(), cur_rows * sizeof(float));
      }
      out_argmax = 0;
      float best_v = out_logits[0];
      for (uint32_t v = 1u; v < vocab; ++v) {
        if (out_logits[v] > best_v) {
          best_v = out_logits[v];
          out_argmax = static_cast<int32_t>(v);
        }
      }
      return true;
    }
#endif

#if defined(ANNUL_HAS_CATALYST_CUDA) && ANNUL_HAS_CATALYST_CUDA
    if (active_backend_ == Gemma4BackendKind::Cuda && gpu_rt_.is_cuda() &&
        embed_tokens_tv_->dtype == Gemma4TensorDtype::BF16) {
      std::lock_guard<std::mutex> lm_lk(cuda_lm_mu_);
      if (!cuda_lm_init_attempted_) {
        cuda_lm_init_attempted_ = true;
        const uint64_t embed_bytes =
            static_cast<uint64_t>(vocab) * static_cast<uint64_t>(h) * sizeof(uint16_t);
        const uint64_t hidden_bytes = static_cast<uint64_t>(h) * sizeof(float);
        bool force_tiled = false;
        uint64_t headroom_bytes = 1536ull * 1024ull * 1024ull;  // 1.5 GiB headroom (6x A100-40G safe)
        if (const char* env_res = std::getenv("ANNUL_CUDA_LM_HEAD_RESIDENT")) {
          if (std::string_view(env_res) == "0") {
            force_tiled = true;
          } else if (std::string_view(env_res) == "1") {
            headroom_bytes = 256ull * 1024ull * 1024ull;
          }
        }
        const size_t free_vram = gpu_rt_.query_free_vram_bytes();
        const uint64_t resident_need =
            embed_bytes + hidden_bytes + static_cast<uint64_t>(vocab) * sizeof(float);
        std::string lerr;
        if (!force_tiled && free_vram >= resident_need + headroom_bytes) {
          DeviceTurn turn(*this);
          if (gpu_rt_->alloc_buffer(embed_bytes, false, cuda_lm_embed_, lerr) &&
              gpu_rt_->alloc_buffer(hidden_bytes, false, cuda_lm_hidden_, lerr) &&
              gpu_rt_->alloc_buffer(static_cast<uint64_t>(vocab) * sizeof(float), false,
                                    cuda_lm_logits_, lerr) &&
              gpu_rt_->upload(cuda_lm_embed_, embed_tokens_tv_->data, embed_bytes, 0u, lerr)) {
            cuda_lm_resident_ = true;
          } else {
            free_cuda_lm_buffers_locked();
            cuda_lm_init_attempted_ = true;
          }
        }
        if (!cuda_lm_resident_) {
          const uint64_t tile_bytes_cu =
              static_cast<uint64_t>(tile_rows) * static_cast<uint64_t>(h) * sizeof(uint16_t);
          const uint64_t tile_logits_bytes = static_cast<uint64_t>(tile_rows) * sizeof(float);
          DeviceTurn turn(*this);
          if (!gpu_rt_->alloc_buffer(tile_bytes_cu, false, cuda_lm_tile_, lerr) ||
              !gpu_rt_->alloc_buffer(hidden_bytes, false, cuda_lm_hidden_, lerr) ||
              !gpu_rt_->alloc_buffer(tile_logits_bytes, false, cuda_lm_logits_, lerr)) {
            free_cuda_lm_buffers_locked();
            cuda_lm_init_attempted_ = true;
          }
        }
      }

      using kps::keel::gemma4_vulkan::GemmDtype;
      if (cuda_lm_resident_) {
        bool gpu_softcapped = false;
        {
          DeviceTurn turn(*this);
          if (!gpu_rt_->upload(cuda_lm_hidden_, hidden_f32,
                               static_cast<uint64_t>(h) * sizeof(float), 0u, err) ||
              !gpu_rt_->dispatch_gemm(cuda_lm_embed_, cuda_lm_hidden_, nullptr, cuda_lm_logits_,
                                      vocab, static_cast<uint32_t>(h), 1u, GemmDtype::BF16,
                                      vocab, err)) {
            return false;
          }
          if (cap > 0.0f && gpu_rt_.has_softcap()) {
            if (!gpu_rt_->dispatch_softcap(cuda_lm_logits_, vocab, cap, err)) return false;
            gpu_softcapped = true;
          }
          if (!gpu_rt_->download(out_logits.data(), cuda_lm_logits_,
                                 static_cast<uint64_t>(vocab) * sizeof(float), 0u, err)) {
            return false;
          }
        }
        if (cap > 0.0f && !gpu_softcapped) {
          for (uint32_t v = 0u; v < vocab; ++v) {
            out_logits[v] = cap * std::tanh(out_logits[v] / cap);
          }
        }
        out_argmax = 0;
        float best_v = out_logits[0];
        for (uint32_t v = 1u; v < vocab; ++v) {
          if (out_logits[v] > best_v) {
            best_v = out_logits[v];
            out_argmax = static_cast<int32_t>(v);
          }
        }
        return true;
      }

      if (cuda_lm_tile_.valid() && cuda_lm_hidden_.valid() && cuda_lm_logits_.valid()) {
        bool gpu_softcapped = false;
        {
          DeviceTurn turn(*this);
          if (!gpu_rt_->upload(cuda_lm_hidden_, hidden_f32,
                               static_cast<uint64_t>(h) * sizeof(float), 0u, err)) {
            return false;
          }
          const bool use_gpu_sc = (cap > 0.0f && gpu_rt_.has_softcap());
          gpu_softcapped = use_gpu_sc;
          for (uint32_t v0 = 0u; v0 < vocab; v0 += static_cast<uint32_t>(tile_rows)) {
            const uint32_t cur_rows =
                std::min<uint32_t>(static_cast<uint32_t>(tile_rows), vocab - v0);
            const size_t src_off =
                static_cast<size_t>(v0) * static_cast<size_t>(h) * sizeof(uint16_t);
            const uint64_t cur_bytes =
                static_cast<uint64_t>(cur_rows) * static_cast<uint64_t>(h) * sizeof(uint16_t);
            if (!gpu_rt_->upload(cuda_lm_tile_, embed_tokens_tv_->data + src_off, cur_bytes, 0u,
                                 err) ||
                !gpu_rt_->dispatch_gemm(cuda_lm_tile_, cuda_lm_hidden_, nullptr, cuda_lm_logits_,
                                        cur_rows, static_cast<uint32_t>(h), 1u, GemmDtype::BF16,
                                        cur_rows, err)) {
              return false;
            }
            if (use_gpu_sc && !gpu_rt_->dispatch_softcap(cuda_lm_logits_, cur_rows, cap, err)) {
              return false;
            }
            if (!gpu_rt_->download(out_logits.data() + v0, cuda_lm_logits_,
                                   static_cast<uint64_t>(cur_rows) * sizeof(float), 0u, err)) {
              return false;
            }
          }
        }
        if (cap > 0.0f && !gpu_softcapped) {
          for (uint32_t v = 0u; v < vocab; ++v) {
            out_logits[v] = cap * std::tanh(out_logits[v] / cap);
          }
        }
        out_argmax = 0;
        float best_v = out_logits[0];
        for (uint32_t v = 1u; v < vocab; ++v) {
          if (out_logits[v] > best_v) {
            best_v = out_logits[v];
            out_argmax = static_cast<int32_t>(v);
          }
        }
        return true;
      }
    }
#endif

    // CPU tiled lm_head directly reading host-mmap'd embed_tokens.
    std::vector<float> row_buf(static_cast<size_t>(h));
    for (uint32_t v0 = 0u; v0 < vocab; v0 += static_cast<uint32_t>(tile_rows)) {
      const uint32_t cur_rows = std::min<uint32_t>(static_cast<uint32_t>(tile_rows), vocab - v0);
      if (embed_tokens_tv_->dtype == Gemma4TensorDtype::BF16) {
        const auto* base_bf = reinterpret_cast<const uint16_t*>(embed_tokens_tv_->data) +
                              static_cast<size_t>(v0) * static_cast<size_t>(h);
        detail::parallel_for_rows(static_cast<int32_t>(cur_rows), opts_.cpu_threads,
                                  [&](int32_t r0, int32_t r1) {
          for (int32_t r = r0; r < r1; ++r) {
            const uint16_t* wr = base_bf + static_cast<size_t>(r) * static_cast<size_t>(h);
            float acc = 0.0f;
            for (int32_t d = 0; d < h; ++d) {
              acc += hidden_f32[d] * quant::bf16_to_f32(wr[d]);
            }
            if (cap > 0.0f) acc = cap * std::tanh(acc / cap);
            out_logits[v0 + static_cast<uint32_t>(r)] = acc;
          }
        });
      } else {
        for (uint32_t r = 0u; r < cur_rows; ++r) {
          const uint32_t vid = v0 + r;
          if (!embed_tokens_tv_->gather_rows_f32(
                  &vid, 1u, static_cast<size_t>(h), 1.0f, row_buf.data(), err)) {
            return false;
          }
          float acc = 0.0f;
          for (int32_t d = 0; d < h; ++d) acc += hidden_f32[d] * row_buf[static_cast<size_t>(d)];
          if (cap > 0.0f) acc = cap * std::tanh(acc / cap);
          out_logits[vid] = acc;
        }
      }
    }

    out_argmax = 0;
    float best_v = out_logits[0];
    for (uint32_t v = 1u; v < vocab; ++v) {
      if (out_logits[v] > best_v) {
        best_v = out_logits[v];
        out_argmax = static_cast<int32_t>(v);
      }
    }
    return true;
  }

  bool initialized_ = false;
  const Gemma4ModelArchive* archive_ = nullptr;
  Gemma4ArchConfig arch_{};
  Gemma4EngineOptions opts_{};
  Gemma4BackendKind active_backend_ = Gemma4BackendKind::Cpu;
  Gemma4VramUsage vram_{};
  std::atomic<uint64_t> full_resident_{0};
  std::atomic<uint64_t> slide_resident_{0};  // sliding pages that slots took on demand

  const Gemma4TensorView* embed_tokens_tv_ = nullptr;
  const Gemma4TensorView* embed_ple_tv_ = nullptr;

  Buffer final_norm_;
  Buffer ple_model_proj_;
  bool ple_model_proj_is_f16_ = false;
  bool ple_model_proj_is_tiled_ = false;
  Buffer ple_proj_norm_;
  int32_t slot_ring_tokens_ = kGemma4SlidingRingTokens;
  Buffer upper_loop_g_res_;
  int32_t upper_loop_g_res_len_ = 0;

  bool has_choice_lm_ = false;
  size_t choice_e_letters_rows_ = 0u;
  std::vector<float> choice_e_letters_;
  float choice_tau_ = 1.0f;
  ChoiceSpanWeights choice_span_{};
  XvalNumWeights xval_num_{};
  bool compare_facts_on_ = false;
  bool compare_facts_tail_on_ = false;
  bool kv_unshare_active_ = false;
  int32_t kv_unshare_rank_ = 0;
  int32_t last_full_src_ = -1;
  std::vector<KvUnshareLayerWeights> kv_unshare_layers_;
  int32_t engram_version_ = 0;
  int32_t engram_slice_dim_ = 0;
  std::vector<int32_t> engram_canon_id_;
  EngramHotTable engram_hot_table_;
  EngramPieceTable engram_piece_table_;
  int32_t num_engram_sites_ = 0;
  size_t max_engram_slice_dim_ = 0u;

  std::vector<LayerWeights> layers_;
  Buffer rope_slide_buf_;
  Buffer rope_full_buf_;

  std::vector<int32_t> sliding_producers_;
  std::vector<int32_t> full_producers_;
  std::vector<int32_t> layer_to_kv_idx_;
  tq_kv::KvPageSoaLayout slide_page_layout_{};
  tq_kv::KvPageSoaLayout full_page_layout_{};
  std::deque<SlotState> slots_;

  Buffer scratch_lm_tile_;
  Buffer scratch_lm_logits_tile_;
  Buffer metal_lm_hidden_;
  mutable std::mutex metal_lm_mu_;

#if defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL
  std::unique_ptr<catalyst_metal::MetalDevice> metal_dev_;
  std::unique_ptr<catalyst_metal::MetalModule> metal_mod_;
  std::vector<catalyst_metal::MetalUmaAlloc> metal_allocs_;
#endif
#if ANNUL_HAS_GEMMA4_GPU_RT
  struct GpuRuntimeProxy {
#if defined(ANNUL_HAS_GEMMA4_VULKAN) && ANNUL_HAS_GEMMA4_VULKAN
    kps::keel::gemma4_vulkan::Gemma4VulkanRuntime* vk = nullptr;
    void set_vulkan(kps::keel::gemma4_vulkan::Gemma4VulkanRuntime* p) noexcept { vk = p; }
#endif
#if defined(ANNUL_HAS_CATALYST_CUDA) && ANNUL_HAS_CATALYST_CUDA
    kps::keel::gemma4_cuda::Gemma4CudaRuntime* cu = nullptr;
    void set_cuda(kps::keel::gemma4_cuda::Gemma4CudaRuntime* p) noexcept { cu = p; }
#endif
    void reset() noexcept {
#if defined(ANNUL_HAS_GEMMA4_VULKAN) && ANNUL_HAS_GEMMA4_VULKAN
      vk = nullptr;
#endif
#if defined(ANNUL_HAS_CATALYST_CUDA) && ANNUL_HAS_CATALYST_CUDA
      cu = nullptr;
#endif
    }
    explicit operator bool() const noexcept {
      bool ok = false;
#if defined(ANNUL_HAS_GEMMA4_VULKAN) && ANNUL_HAS_GEMMA4_VULKAN
      if (vk) ok = true;
#endif
#if defined(ANNUL_HAS_CATALYST_CUDA) && ANNUL_HAS_CATALYST_CUDA
      if (cu) ok = true;
#endif
      return ok;
    }
    [[nodiscard]] bool is_vulkan() const noexcept {
#if defined(ANNUL_HAS_GEMMA4_VULKAN) && ANNUL_HAS_GEMMA4_VULKAN
      return vk != nullptr;
#else
      return false;
#endif
    }
    [[nodiscard]] bool is_cuda() const noexcept {
#if defined(ANNUL_HAS_CATALYST_CUDA) && ANNUL_HAS_CATALYST_CUDA
      return cu != nullptr;
#else
      return false;
#endif
    }
    [[nodiscard]] bool has_softcap() const noexcept {
#if defined(ANNUL_HAS_CATALYST_CUDA) && ANNUL_HAS_CATALYST_CUDA
      if (cu) return cu->has_softcap();
#endif
      return false;
    }
    [[nodiscard]] size_t query_free_vram_bytes() const noexcept {
#if defined(ANNUL_HAS_CATALYST_CUDA) && ANNUL_HAS_CATALYST_CUDA
      if (cu) return cu->query_free_vram_bytes();
#endif
      return 0u;
    }
    [[nodiscard]] bool has_layout_ops() const noexcept {
#if defined(ANNUL_HAS_CATALYST_CUDA) && ANNUL_HAS_CATALYST_CUDA
      if (cu) return cu->has_layout_ops();
#endif
#if defined(ANNUL_HAS_GEMMA4_VULKAN) && ANNUL_HAS_GEMMA4_VULKAN
      if (vk) return true;
#endif
      return false;
    }
    [[nodiscard]] bool has_engram_gate() const noexcept {
#if defined(ANNUL_HAS_CATALYST_CUDA) && ANNUL_HAS_CATALYST_CUDA
      if (cu) return cu->has_engram_gate();
#endif
#if defined(ANNUL_HAS_GEMMA4_VULKAN) && ANNUL_HAS_GEMMA4_VULKAN
      if (vk) return true;
#endif
      return false;
    }
    [[nodiscard]] bool has_engram_v3_gate() const noexcept {
#if defined(ANNUL_HAS_CATALYST_CUDA) && ANNUL_HAS_CATALYST_CUDA
      if (cu) return cu->has_engram_v3_gate();
#endif
#if defined(ANNUL_HAS_GEMMA4_VULKAN) && ANNUL_HAS_GEMMA4_VULKAN
      if (vk) return true;
#endif
      return false;
    }
    [[nodiscard]] bool supports_fp16_wmma() const noexcept {
#if defined(ANNUL_HAS_GEMMA4_VULKAN) && ANNUL_HAS_GEMMA4_VULKAN
      return vk != nullptr && vk->supports_fp16_wmma();
#else
      return false;
#endif
    }
    [[nodiscard]] bool supports_f16_tiles() const noexcept {
#if defined(ANNUL_HAS_GEMMA4_VULKAN) && ANNUL_HAS_GEMMA4_VULKAN
      return vk != nullptr && vk->supports_f16_tiles();
#else
      return false;
#endif
    }
    GpuRuntimeProxy* operator->() noexcept { return this; }
    const GpuRuntimeProxy* operator->() const noexcept { return this; }
    const kps::keel::gemma4_vulkan::VulkanDeviceInfo& device_info() const noexcept {
#if defined(ANNUL_HAS_CATALYST_CUDA) && ANNUL_HAS_CATALYST_CUDA
      if (cu) return cu->device_info();
#endif
#if defined(ANNUL_HAS_GEMMA4_VULKAN) && ANNUL_HAS_GEMMA4_VULKAN
      return vk->device_info();
#endif
      static const kps::keel::gemma4_vulkan::VulkanDeviceInfo kEmpty{};
      return kEmpty;
    }
    bool alloc_buffer(uint64_t b, bool hv, kps::keel::gemma4_vulkan::VulkanBuffer& o, std::string& e) const {
#if defined(ANNUL_HAS_CATALYST_CUDA) && ANNUL_HAS_CATALYST_CUDA
      if (cu) return cu->alloc_buffer(b, hv, o, e);
#endif
#if defined(ANNUL_HAS_GEMMA4_VULKAN) && ANNUL_HAS_GEMMA4_VULKAN
      if (vk) return vk->alloc_buffer(b, hv, o, e);
#endif
      e = "Gemma4Engine: no active GPU runtime"; return false;
    }
    void free_buffer(kps::keel::gemma4_vulkan::VulkanBuffer& b) const noexcept {
#if defined(ANNUL_HAS_CATALYST_CUDA) && ANNUL_HAS_CATALYST_CUDA
      if (cu) { cu->free_buffer(b); return; }
#endif
#if defined(ANNUL_HAS_GEMMA4_VULKAN) && ANNUL_HAS_GEMMA4_VULKAN
      if (vk) { vk->free_buffer(b); return; }
#endif
    }
    bool upload(const kps::keel::gemma4_vulkan::VulkanBuffer& d, const void* s, uint64_t b, uint64_t off, std::string& e) const {
#if defined(ANNUL_HAS_CATALYST_CUDA) && ANNUL_HAS_CATALYST_CUDA
      if (cu) return cu->upload(d, s, b, off, e);
#endif
#if defined(ANNUL_HAS_GEMMA4_VULKAN) && ANNUL_HAS_GEMMA4_VULKAN
      if (vk) return vk->upload(d, s, b, off, e);
#endif
      e = "Gemma4Engine: no active GPU runtime"; return false;
    }
    bool download(void* d, const kps::keel::gemma4_vulkan::VulkanBuffer& s, uint64_t b, uint64_t off, std::string& e) const {
#if defined(ANNUL_HAS_CATALYST_CUDA) && ANNUL_HAS_CATALYST_CUDA
      if (cu) return cu->download(d, s, b, off, e);
#endif
#if defined(ANNUL_HAS_GEMMA4_VULKAN) && ANNUL_HAS_GEMMA4_VULKAN
      if (vk) return vk->download(d, s, b, off, e);
#endif
      e = "Gemma4Engine: no active GPU runtime"; return false;
    }
    bool begin_batch(std::string& e) const {
#if defined(ANNUL_HAS_CATALYST_CUDA) && ANNUL_HAS_CATALYST_CUDA
      if (cu) return cu->begin_batch(e);
#endif
#if defined(ANNUL_HAS_GEMMA4_VULKAN) && ANNUL_HAS_GEMMA4_VULKAN
      if (vk) return vk->begin_batch(e);
#endif
      return false;
    }
    bool end_and_submit(std::string& e) const {
#if defined(ANNUL_HAS_CATALYST_CUDA) && ANNUL_HAS_CATALYST_CUDA
      if (cu) return cu->end_and_submit(e);
#endif
#if defined(ANNUL_HAS_GEMMA4_VULKAN) && ANNUL_HAS_GEMMA4_VULKAN
      if (vk) return vk->end_and_submit(e);
#endif
      return false;
    }
    [[nodiscard]] bool supports_attn_tiles(uint32_t q_heads, uint32_t kv_heads, uint32_t head_dim) const noexcept {
#if defined(ANNUL_HAS_GEMMA4_VULKAN) && ANNUL_HAS_GEMMA4_VULKAN
      if (vk) return vk->supports_attn_tiles(q_heads, kv_heads, head_dim);
#endif
      (void)q_heads;
      (void)kv_heads;
      (void)head_dim;
      return false;
    }
    bool vk_tile_kv(const kps::keel::gemma4_vulkan::VulkanBuffer& rows, const kps::keel::gemma4_vulkan::VulkanBuffer& tiles,
                    uint32_t head_dim, uint32_t from, uint32_t words, std::string& e) const {
#if defined(ANNUL_HAS_GEMMA4_VULKAN) && ANNUL_HAS_GEMMA4_VULKAN
      if (vk) return vk->dispatch_tile_kv(rows, tiles, head_dim, from, words, e);
#endif
      (void)rows; (void)tiles; (void)head_dim; (void)from; (void)words;
      e = "Gemma4Engine: no attention in tiles on this backend";
      return false;
    }
    bool vk_attn_tiles(const kps::keel::gemma4_vulkan::VulkanBuffer& q, const kps::keel::gemma4_vulkan::VulkanBuffer& k,
                       const kps::keel::gemma4_vulkan::VulkanBuffer& v, const kps::keel::gemma4_vulkan::VulkanBuffer& spans,
                       const kps::keel::gemma4_vulkan::VulkanBuffer& out, uint32_t q_heads, uint32_t head_dim,
                       uint32_t kv_words, uint32_t rows, uint32_t width, std::string& e) const {
#if defined(ANNUL_HAS_GEMMA4_VULKAN) && ANNUL_HAS_GEMMA4_VULKAN
      if (vk) return vk->dispatch_attn_tiles(q, k, v, spans, out, q_heads, head_dim, kv_words, rows, width, 1.0f, e);
#endif
      (void)q; (void)k; (void)v; (void)spans; (void)out; (void)q_heads; (void)head_dim; (void)kv_words; (void)rows; (void)width;
      e = "Gemma4Engine: no attention in tiles on this backend";
      return false;
    }
    void abandon_batch() const noexcept {
#if defined(ANNUL_HAS_GEMMA4_VULKAN) && ANNUL_HAS_GEMMA4_VULKAN
      if (vk) vk->abandon_batch();
#endif
    }
    // Host room for all that a batch will upload and read back, taken before it begins.
    bool reserve_batch_host(uint64_t up, uint64_t down, std::string& e) const {
#if defined(ANNUL_HAS_GEMMA4_VULKAN) && ANNUL_HAS_GEMMA4_VULKAN
      if (vk) return vk->reserve_batch_host(up, down, e);
#endif
      (void)up;
      (void)down;
      (void)e;
      return true;
    }
    void set_auto_barrier(bool enable) const noexcept {
#if defined(ANNUL_HAS_GEMMA4_VULKAN) && ANNUL_HAS_GEMMA4_VULKAN
      if (vk) vk->set_auto_barrier(enable);
#else
      (void)enable;
#endif
    }
    void emit_barrier() const noexcept {
#if defined(ANNUL_HAS_GEMMA4_VULKAN) && ANNUL_HAS_GEMMA4_VULKAN
      if (vk) vk->emit_barrier();
#endif
    }
    template <typename... Args>
    bool dispatch_gemv_q8(Args&&... a) const {
#if defined(ANNUL_HAS_CATALYST_CUDA) && ANNUL_HAS_CATALYST_CUDA
      if (cu) return cu->dispatch_gemv_q8(std::forward<Args>(a)...);
#endif
#if defined(ANNUL_HAS_GEMMA4_VULKAN) && ANNUL_HAS_GEMMA4_VULKAN
      if (vk) return vk->dispatch_gemv_q8(std::forward<Args>(a)...);
#endif
      return false;
    }
    template <typename... Args>
    bool dispatch_gemm(Args&&... a) const {
#if defined(ANNUL_HAS_CATALYST_CUDA) && ANNUL_HAS_CATALYST_CUDA
      if (cu) return cu->dispatch_gemm(std::forward<Args>(a)...);
#endif
#if defined(ANNUL_HAS_GEMMA4_VULKAN) && ANNUL_HAS_GEMMA4_VULKAN
      if (vk) return vk->dispatch_gemm(std::forward<Args>(a)...);
#endif
      return false;
    }
    template <typename... Args>
    bool dispatch_rmsnorm(Args&&... a) const {
#if defined(ANNUL_HAS_CATALYST_CUDA) && ANNUL_HAS_CATALYST_CUDA
      if (cu) return cu->dispatch_rmsnorm(std::forward<Args>(a)...);
#endif
#if defined(ANNUL_HAS_GEMMA4_VULKAN) && ANNUL_HAS_GEMMA4_VULKAN
      if (vk) return vk->dispatch_rmsnorm(std::forward<Args>(a)...);
#endif
      return false;
    }
    template <typename... Args>
    bool dispatch_rope(Args&&... a) const {
#if defined(ANNUL_HAS_CATALYST_CUDA) && ANNUL_HAS_CATALYST_CUDA
      if (cu) return cu->dispatch_rope(std::forward<Args>(a)...);
#endif
#if defined(ANNUL_HAS_GEMMA4_VULKAN) && ANNUL_HAS_GEMMA4_VULKAN
      if (vk) return vk->dispatch_rope(std::forward<Args>(a)...);
#endif
      return false;
    }
    template <typename... Args>
    bool dispatch_attn(Args&&... a) const {
#if defined(ANNUL_HAS_CATALYST_CUDA) && ANNUL_HAS_CATALYST_CUDA
      if (cu) return cu->dispatch_attn(std::forward<Args>(a)...);
#endif
#if defined(ANNUL_HAS_GEMMA4_VULKAN) && ANNUL_HAS_GEMMA4_VULKAN
      if (vk) return vk->dispatch_attn(std::forward<Args>(a)...);
#endif
      return false;
    }
    template <typename... Args>
    bool dispatch_attn_rows(Args&&... a) const {
#if defined(ANNUL_HAS_CATALYST_CUDA) && ANNUL_HAS_CATALYST_CUDA
      if (cu) return cu->dispatch_attn_rows(std::forward<Args>(a)...);
#endif
#if defined(ANNUL_HAS_GEMMA4_VULKAN) && ANNUL_HAS_GEMMA4_VULKAN
      if (vk) return vk->dispatch_attn_rows(std::forward<Args>(a)...);
#endif
      return false;
    }
    template <typename... Args>
    bool batch_upload(Args&&... a) const {
#if defined(ANNUL_HAS_CATALYST_CUDA) && ANNUL_HAS_CATALYST_CUDA
      if (cu) return cu->batch_upload(std::forward<Args>(a)...);
#endif
#if defined(ANNUL_HAS_GEMMA4_VULKAN) && ANNUL_HAS_GEMMA4_VULKAN
      if (vk) return vk->batch_upload(std::forward<Args>(a)...);
#endif
      return false;
    }
    template <typename... Args>
    bool batch_copy(Args&&... a) const {
#if defined(ANNUL_HAS_CATALYST_CUDA) && ANNUL_HAS_CATALYST_CUDA
      if (cu) return cu->batch_copy(std::forward<Args>(a)...);
#endif
#if defined(ANNUL_HAS_GEMMA4_VULKAN) && ANNUL_HAS_GEMMA4_VULKAN
      if (vk) return vk->batch_copy(std::forward<Args>(a)...);
#endif
      return false;
    }
    template <typename... Args>
    bool batch_read(Args&&... a) const {
#if defined(ANNUL_HAS_CATALYST_CUDA) && ANNUL_HAS_CATALYST_CUDA
      if (cu) return cu->batch_read(std::forward<Args>(a)...);
#endif
#if defined(ANNUL_HAS_GEMMA4_VULKAN) && ANNUL_HAS_GEMMA4_VULKAN
      if (vk) return vk->batch_read(std::forward<Args>(a)...);
#endif
      return false;
    }
    // Packed attention: always on Vulkan, on CUDA when its module carries the kernel.
    [[nodiscard]] bool has_attn_rows() const noexcept {
#if defined(ANNUL_HAS_CATALYST_CUDA) && ANNUL_HAS_CATALYST_CUDA
      if (cu) return cu->has_attn_rows();
#endif
#if defined(ANNUL_HAS_GEMMA4_VULKAN) && ANNUL_HAS_GEMMA4_VULKAN
      if (vk) return true;
#endif
      return false;
    }
    template <typename... Args>
    bool dispatch_elementwise(Args&&... a) const {
#if defined(ANNUL_HAS_CATALYST_CUDA) && ANNUL_HAS_CATALYST_CUDA
      if (cu) return cu->dispatch_elementwise(std::forward<Args>(a)...);
#endif
#if defined(ANNUL_HAS_GEMMA4_VULKAN) && ANNUL_HAS_GEMMA4_VULKAN
      if (vk) return vk->dispatch_elementwise(std::forward<Args>(a)...);
#endif
      return false;
    }
    template <typename... Args>
    bool dispatch_kv_write_fp16(Args&&... a) const {
#if defined(ANNUL_HAS_CATALYST_CUDA) && ANNUL_HAS_CATALYST_CUDA
      if (cu) return cu->dispatch_kv_write_fp16(std::forward<Args>(a)...);
#endif
#if defined(ANNUL_HAS_GEMMA4_VULKAN) && ANNUL_HAS_GEMMA4_VULKAN
      if (vk) return vk->dispatch_kv_write_fp16(std::forward<Args>(a)...);
#endif
      return false;
    }
    template <typename... Args>
    bool dispatch_attn_shared_prefix(Args&&... a) const {
#if defined(ANNUL_HAS_GEMMA4_VULKAN) && ANNUL_HAS_GEMMA4_VULKAN
      if (vk) return vk->dispatch_attn_shared_prefix(std::forward<Args>(a)...);
#else
      ((void)a, ...);
#endif
      return false;
    }
    template <typename... Args>
    bool dispatch_layout_ops(Args&&... a) const {
#if defined(ANNUL_HAS_CATALYST_CUDA) && ANNUL_HAS_CATALYST_CUDA
      if (cu) return cu->dispatch_layout_ops(std::forward<Args>(a)...);
#endif
#if defined(ANNUL_HAS_GEMMA4_VULKAN) && ANNUL_HAS_GEMMA4_VULKAN
      if (vk) return vk->dispatch_layout_ops(std::forward<Args>(a)...);
#endif
      return false;
    }
    template <typename... Args>
    bool dispatch_engram_gate(Args&&... a) const {
#if defined(ANNUL_HAS_CATALYST_CUDA) && ANNUL_HAS_CATALYST_CUDA
      if (cu) return cu->dispatch_engram_gate(std::forward<Args>(a)...);
#endif
#if defined(ANNUL_HAS_GEMMA4_VULKAN) && ANNUL_HAS_GEMMA4_VULKAN
      if (vk) return vk->dispatch_engram_gate(std::forward<Args>(a)...);
#endif
      return false;
    }
    template <typename... Args>
    bool dispatch_engram_v3_gate(Args&&... a) const {
#if defined(ANNUL_HAS_CATALYST_CUDA) && ANNUL_HAS_CATALYST_CUDA
      if (cu) return cu->dispatch_engram_v3_gate(std::forward<Args>(a)...);
#endif
#if defined(ANNUL_HAS_GEMMA4_VULKAN) && ANNUL_HAS_GEMMA4_VULKAN
      if (vk) return vk->dispatch_engram_v3_gate(std::forward<Args>(a)...);
#endif
      return false;
    }
    template <typename... Args>
    bool dispatch_softcap(Args&&... a) const {
#if defined(ANNUL_HAS_CATALYST_CUDA) && ANNUL_HAS_CATALYST_CUDA
      if (cu) return cu->dispatch_softcap(std::forward<Args>(a)...);
#else
      ((void)a, ...);
#endif
      return false;
    }
  };
  mutable GpuRuntimeProxy gpu_rt_;
#if defined(ANNUL_HAS_CATALYST_CUDA) && ANNUL_HAS_CATALYST_CUDA
  void free_cuda_lm_buffers_locked() noexcept {
    if (gpu_rt_) {
      if (cuda_lm_embed_.valid()) gpu_rt_.free_buffer(cuda_lm_embed_);
      if (cuda_lm_tile_.valid()) gpu_rt_.free_buffer(cuda_lm_tile_);
      if (cuda_lm_hidden_.valid()) gpu_rt_.free_buffer(cuda_lm_hidden_);
      if (cuda_lm_logits_.valid()) gpu_rt_.free_buffer(cuda_lm_logits_);
    }
    cuda_lm_embed_ = {};
    cuda_lm_tile_ = {};
    cuda_lm_hidden_ = {};
    cuda_lm_logits_ = {};
    cuda_lm_resident_ = false;
    cuda_lm_init_attempted_ = false;
  }
  mutable std::mutex cuda_lm_mu_;
  bool cuda_lm_init_attempted_ = false;
  bool cuda_lm_resident_ = false;
  kps::keel::gemma4_vulkan::VulkanBuffer cuda_lm_embed_{};
  kps::keel::gemma4_vulkan::VulkanBuffer cuda_lm_tile_{};
  kps::keel::gemma4_vulkan::VulkanBuffer cuda_lm_hidden_{};
  kps::keel::gemma4_vulkan::VulkanBuffer cuda_lm_logits_{};
#endif
#if defined(ANNUL_HAS_GEMMA4_VULKAN) && ANNUL_HAS_GEMMA4_VULKAN
  std::unique_ptr<kps::keel::gemma4_vulkan::Gemma4VulkanRuntime> owned_vulkan_rt_;
#endif
  std::vector<kps::keel::gemma4_vulkan::VulkanBuffer> vk_allocs_;
  mutable std::mutex vulkan_exec_mu_;
  // The device for one caller. What a failed step left recorded is dropped on the way out, so the
  // next caller never meets an open batch.
  class DeviceTurn {
   public:
    explicit DeviceTurn(const Gemma4Engine& engine) : hold_(engine.vulkan_exec_mu_), rt_(engine.gpu_rt_) {}
    ~DeviceTurn() { rt_.abandon_batch(); }
    DeviceTurn(const DeviceTurn&) = delete;
    DeviceTurn& operator=(const DeviceTurn&) = delete;

   private:
    std::lock_guard<std::mutex> hold_;
    const GpuRuntimeProxy& rt_;
  };
  Buffer scratch_zero_;
  int32_t pack_words_ = 0;  // word budget of one packed pass; 0 = this model or device runs none
  PassGatherer<PackTicket> gatherer_;
  PassBuffers pass_;
  std::mutex pack_host_mu_;
  std::vector<std::unique_ptr<PackHost>> pack_hosts_;
  size_t pack_hosts_bytes_ = 0u;
  WordBudget pack_room_;
  VkTailBatchWorkspace vk_tail_ws_;
  std::vector<uint16_t> final_norm_host_;
  std::vector<float> upper_loop_g_res_host_;
#endif
  std::atomic<uint64_t> pack_passes_{0u};
  std::atomic<uint64_t> pack_rows_{0u};
  std::atomic<uint64_t> pack_words_run_{0u};
  std::atomic<uint64_t> pack_most_rows_{0u};
  // The compute runtime path (Vulkan or Catalyst-CUDA). Asked in every build, CPU and Metal alike.
  [[nodiscard]] bool is_gpu_rt() const noexcept {
    return active_backend_ == Gemma4BackendKind::Vulkan ||
           active_backend_ == Gemma4BackendKind::Cuda;
  }
};

}  // namespace kps::keel::gemma4
