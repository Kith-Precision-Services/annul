// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// KPS Keel — Unified 4-Silicon Zero-CPU Biweave GPU Modality, Execution-Graph & Stage-0 Engine.
//
// Executes 100% of Biweave v0.2.0 media preprocessing, Q8_0 / BF16 specialist trunks,
// AST 527-class AudioSet tagging, and per-LLM vision/audio projectors (WeightlessRmsNorm &
// LearnedGammaRmsNorm) on GPU across all four Catalyst backends with zero silent CPU fallback
// when require_gpu=true:
//   - Apple Silicon Metal 3.1/4.1  (PrebakedMetalSequence + Single-CB Zero-Bounce Fusion)
//   - NVIDIA Ampere/Ada CUDA       (CUgraph / PrebakedCudaSequence + Load-Time BF16 Pre-Unpack)
//   - AMD RDNA3.5/RDNA4 /dev/kfd   (Single-Doorbell PrebakedAqlSequence + Load-Time BF16 Pre-Unpack)
//   - Intel Xe2 Battlemage Level-0 (Reusable PrebakedZeSequence + Load-Time BF16 Pre-Unpack)

#pragma once

#include "kps/keel/ast_audio_tagger.hpp"
#include "kps/keel/biweave_q8_gguf.hpp"
#include "kps/keel/biweave_qwen3_audio_config.hpp"
#include "kps/keel/biweave_qwen3_audio_engine.hpp"
#include "kps/keel/biweave_qwen4_vision_config.hpp"
#include "kps/keel/biweave_qwen4_vision_engine.hpp"
#include "kps/keel/gemma4_preproc.hpp"

#if defined(ANNUL_HAS_CATALYST_METAL)
#include "kps/keel/biweave_metal_q8_engine.hpp"
#endif
#if defined(ANNUL_HAS_CATALYST_CUDA)
#include "kps/keel/catalyst_cuda_runtime.hpp"
#endif
#if defined(ANNUL_HAS_CATALYST_AQL)
#include "kps/keel/catalyst_aql_runtime.hpp"
#endif
#if defined(ANNUL_HAS_CATALYST_ZE)
#include "kps/keel/catalyst_ze_runtime.hpp"
#endif

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <string_view>
#include <type_traits>
#include <unordered_map>
#include <vector>

namespace kps::keel::biweave_gpu {

enum class BiweaveGpuBackend : uint8_t {
  Auto = 0,
  Metal = 1,
  Cuda = 2,
  Aql = 3,
  Ze = 4,
  Cpu = 5,
};

[[nodiscard]] inline const char* biweave_gpu_backend_name(BiweaveGpuBackend b) noexcept {
  switch (b) {
    case BiweaveGpuBackend::Auto: return "auto";
    case BiweaveGpuBackend::Metal: return "metal";
    case BiweaveGpuBackend::Cuda: return "cuda";
    case BiweaveGpuBackend::Aql: return "aql";
    case BiweaveGpuBackend::Ze: return "ze";
    case BiweaveGpuBackend::Cpu: return "cpu";
  }
  return "unknown";
}

[[nodiscard]] inline bool parse_biweave_gpu_backend(
    std::string_view s, BiweaveGpuBackend& out) noexcept {
  if (s == "auto" || s == "gpu") { out = BiweaveGpuBackend::Auto; return true; }
  if (s == "metal") { out = BiweaveGpuBackend::Metal; return true; }
  if (s == "cuda") { out = BiweaveGpuBackend::Cuda; return true; }
  if (s == "aql" || s == "hip" || s == "kfd") { out = BiweaveGpuBackend::Aql; return true; }
  if (s == "ze" || s == "level-zero" || s == "xpu") { out = BiweaveGpuBackend::Ze; return true; }
  if (s == "cpu") { out = BiweaveGpuBackend::Cpu; return true; }
  return false;
}

[[nodiscard]] constexpr BiweaveGpuBackend default_compiled_biweave_gpu_backend() noexcept {
#if defined(ANNUL_HAS_CATALYST_METAL)
  return BiweaveGpuBackend::Metal;
#elif defined(ANNUL_HAS_CATALYST_CUDA)
  return BiweaveGpuBackend::Cuda;
#elif defined(ANNUL_HAS_CATALYST_AQL)
  return BiweaveGpuBackend::Aql;
#elif defined(ANNUL_HAS_CATALYST_ZE)
  return BiweaveGpuBackend::Ze;
#else
  return BiweaveGpuBackend::Cpu;
#endif
}

[[nodiscard]] constexpr bool has_compiled_biweave_gpu_backend() noexcept {
  return default_compiled_biweave_gpu_backend() != BiweaveGpuBackend::Cpu;
}

struct BiweaveGpuOptions {
  BiweaveGpuBackend backend = BiweaveGpuBackend::Auto;
  int device_ordinal = 0;
  std::string module_path;            // .cubin / .hsaco / .zebin / Metal shader_dir override
  std::string ze_pci_bdf;             // optional Intel Xe2 PCI BDF
  void* external_aql_runtime = nullptr;  // optional non-owning catalyst::KfdRuntime* shared with LLM engine
  bool require_gpu = true;            // fail closed if GPU init fails (never silently drop to CPU)
  bool projector_bf16 = false;        // store projector fc1/fc2 weights as BF16 (biases & gamma stay F32)
  bool enable_graphs = true;          // capture & replay Prebaked{Metal,Cuda,Aql,Ze}Sequence graphs
  bool preunpack_q8_to_bf16 = true;   // 0.0-ULP load-time Q8_0->BF16 ViT pre-unpack on CUDA/AQL/ZE
};

namespace detail {

[[nodiscard]] inline size_t align256(size_t n) noexcept {
  return (n + 255u) & ~size_t{255u};
}

[[nodiscard]] inline uint32_t ceil_div_u32(int32_t n, int32_t d) noexcept {
  return (n <= 0) ? 0u : static_cast<uint32_t>((n + d - 1) / d);
}

[[nodiscard]] inline uint16_t f32_to_bf16_rn_host(float v) noexcept {
  uint32_t bits = 0u;
  std::memcpy(&bits, &v, sizeof(uint32_t));
  if ((bits & 0x7fffffffu) > 0x7f800000u) {
    return static_cast<uint16_t>((bits >> 16u) | 0x0040u);
  }
  const uint32_t round_bias = 0x7fffu + ((bits >> 16u) & 1u);
  return static_cast<uint16_t>((bits + round_bias) >> 16u);
}

// IEEE-754 binary16 -> binary32 exact conversion matching device __half2float / ze_f16_to_f32.
[[nodiscard]] inline float f16_to_f32_exact_host(uint16_t h) noexcept {
  const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16u;
  const uint32_t exp = (h >> 10u) & 0x1fu;
  const uint32_t mant = h & 0x03ffu;
  uint32_t bits = 0u;
  if (exp == 0u) {
    if (mant == 0u) {
      bits = sign;
    } else {
      uint32_t m = mant;
      uint32_t e = 127u - 15u + 1u;
      while ((m & 0x0400u) == 0u) {
        m <<= 1u;
        --e;
      }
      m &= 0x03ffu;
      bits = sign | (e << 23u) | (m << 13u);
    }
  } else if (exp == 31u) {
    bits = sign | 0x7f800000u | (mant << 13u);
  } else {
    bits = sign | ((exp + (127u - 15u)) << 23u) | (mant << 13u);
  }
  float out = 0.0f;
  std::memcpy(&out, &bits, sizeof(float));
  return out;
}

// Bit-exact (0.0 ULP) host replica of GPU `k_biweave_dequant_q8_0_to_bf16`:
//   - Canonical 34-byte GGUF Q8_0 blocks (uint16_t f16 scale + 32 x int8_t quants)
//   - Zero quants emit exact +0.0 (0x0000) BF16; non-zero quants round-to-nearest-even BF16.
// Eliminates all 162 per-image runtime Q8_0->BF16 dequant launches & 1.65 GB VRAM traffic/image!
inline void unpack_q8_0_matrix_to_bf16_exact(
    const biweave_q8::Q8MatrixView& view,
    std::vector<uint16_t>& dst) {
  const size_t rows = static_cast<size_t>(std::max<int32_t>(0, view.rows));
  const size_t cols = static_cast<size_t>(std::max<int32_t>(0, view.cols));
  const size_t total = rows * cols;
  dst.assign(total, 0u);
  if (total == 0u || view.data == nullptr || (cols & 31u) != 0u) return;
  const size_t n_blocks = total >> 5u;
  const uint8_t* raw = static_cast<const uint8_t*>(view.data);
  for (size_t b = 0u; b < n_blocks; ++b) {
    const uint8_t* bp = raw + b * 34u;
    const uint16_t d_bits =
        static_cast<uint16_t>(bp[0]) | static_cast<uint16_t>(static_cast<uint16_t>(bp[1]) << 8u);
    const float scale = f16_to_f32_exact_host(d_bits);
    uint16_t* out = dst.data() + (b << 5u);
    for (size_t j = 0u; j < 32u; ++j) {
      const int8_t q = static_cast<int8_t>(bp[2u + j]);
      out[j] = (q == 0) ? uint16_t{0u} : f32_to_bf16_rn_host(scale * static_cast<float>(q));
    }
  }
}

inline void f32_span_to_bf16_vec(std::span<const float> src, std::vector<uint16_t>& dst) {
  dst.resize(src.size());
  for (size_t i = 0u; i < src.size(); ++i) {
    dst[i] = f32_to_bf16_rn_host(src[i]);
  }
}

[[nodiscard]] inline std::string env_or_empty(const char* name) {
  if (const char* v = std::getenv(name); v && *v) return std::string(v);
  return {};
}

[[nodiscard]] inline bool biweave_graphs_enabled(bool opt_enable) noexcept {
  if (!opt_enable) return false;
  const char* v = std::getenv("ANNUL_BIWEAVE_NO_GRAPHS");
  return !(v != nullptr && *v != '\0' && *v != '0');
}

[[nodiscard]] inline bool biweave_preunpack_bf16_enabled(bool opt_enable) noexcept {
  if (const char* v = std::getenv("ANNUL_BIWEAVE_PREUNPACK_BF16"); v != nullptr && *v != '\0') {
    return *v != '0';
  }
  return opt_enable;
}

// Type-safe device pointer wrapper so CUDA, AQL, and Level-Zero argument packers
// distinguish 64-bit GPU virtual addresses (including null 0) from integer scalars.
struct GpuPtr {
  uint64_t va = 0ull;
};

#if defined(ANNUL_HAS_CATALYST_CUDA) || defined(ANNUL_HAS_CATALYST_AQL) || defined(ANNUL_HAS_CATALYST_ZE)

struct DiscreteGpuAlloc {
  uint64_t va = 0ull;
  void* host_mapped = nullptr;  // non-null on AQL coherent UMA
  size_t size = 0u;
#if defined(ANNUL_HAS_CATALYST_CUDA)
  catalyst_cuda::CudaDeviceBuffer cuda_buf{};
#endif
#if defined(ANNUL_HAS_CATALYST_AQL)
  catalyst::KfdBuffer aql_buf{};
#endif
#if defined(ANNUL_HAS_CATALYST_ZE)
  catalyst_ze::ZeDeviceBuffer ze_buf{};
#endif
  [[nodiscard]] bool valid() const noexcept { return va != 0ull && size > 0u; }
};

struct DiscretePrebakedGraph {
  BiweaveGpuBackend backend = BiweaveGpuBackend::Cpu;
#if defined(ANNUL_HAS_CATALYST_CUDA)
  catalyst_cuda::PrebakedCudaSequence cuda_seq{};
#endif
#if defined(ANNUL_HAS_CATALYST_AQL)
  catalyst::PrebakedAqlSequence aql_seq{};
#endif
#if defined(ANNUL_HAS_CATALYST_ZE)
  catalyst_ze::PrebakedZeSequence ze_seq{};
#endif
  [[nodiscard]] bool valid() const noexcept {
#if defined(ANNUL_HAS_CATALYST_CUDA)
    if (backend == BiweaveGpuBackend::Cuda) return cuda_seq.valid();
#endif
#if defined(ANNUL_HAS_CATALYST_AQL)
    if (backend == BiweaveGpuBackend::Aql) return !aql_seq.dispatches.empty();
#endif
#if defined(ANNUL_HAS_CATALYST_ZE)
    if (backend == BiweaveGpuBackend::Ze) return ze_seq.valid();
#endif
    return false;
  }
};

class DiscreteGpuDriver {
 public:
  class GraphBuilder {
   public:
    explicit GraphBuilder(DiscreteGpuDriver& drv, DiscretePrebakedGraph& g) noexcept
        : drv_(drv), g_(g) {
      g_.backend = drv_.backend();
    }

    [[nodiscard]] bool begin(std::string& err) {
#if defined(ANNUL_HAS_CATALYST_ZE)
      if (drv_.backend_ == BiweaveGpuBackend::Ze) {
        return drv_.ze_rt_.create_command_list(g_.ze_seq.cl, err);
      }
#endif
      (void)err;
      return true;
    }

    template <typename... Args>
    [[nodiscard]] bool launch(
        const char* kernel_name,
        uint32_t gx, uint32_t gy, uint32_t gz,
        uint32_t bx, uint32_t by, uint32_t bz,
        bool barrier,
        std::string& err,
        const Args&... args) {
      if (gx == 0u || gy == 0u || gz == 0u) return true;
#if defined(ANNUL_HAS_CATALYST_CUDA)
      if (drv_.backend_ == BiweaveGpuBackend::Cuda) {
        (void)barrier;
        const auto* k = drv_.find_cuda_kernel(kernel_name);
        if (!k) {
          err = std::string("BiweaveGpuDriver(cuda/graph): missing kernel '") + kernel_name + "'";
          return false;
        }
        catalyst_cuda::CudaDispatch d{};
        d.kernel = k;
        d.gx = gx; d.gy = gy; d.gz = gz;
        d.bx = static_cast<uint16_t>(bx);
        d.by = static_cast<uint16_t>(by);
        d.bz = static_cast<uint16_t>(bz);
        d.arg_data_offset = static_cast<uint32_t>(g_.cuda_seq.arg_blob.size());
        d.arg_offsets_begin = static_cast<uint32_t>(g_.cuda_seq.arg_offsets.size());
        d.arg_count = static_cast<uint32_t>(sizeof...(Args));
        auto push_cu = [&](const auto& v) {
          using T = std::decay_t<decltype(v)>;
          const size_t cur = (g_.cuda_seq.arg_blob.size() + 7u) & ~size_t{7u};
          g_.cuda_seq.arg_blob.resize(cur + sizeof(uint64_t), 0u);
          g_.cuda_seq.arg_offsets.push_back(static_cast<uint32_t>(cur));
          if constexpr (std::is_same_v<T, GpuPtr>) {
            std::memcpy(g_.cuda_seq.arg_blob.data() + cur, &v.va, sizeof(uint64_t));
          } else {
            static_assert(sizeof(T) <= sizeof(uint64_t) && std::is_trivially_copyable_v<T>);
            std::memcpy(g_.cuda_seq.arg_blob.data() + cur, &v, sizeof(T));
          }
        };
        (push_cu(args), ...);
        g_.cuda_seq.dispatches.push_back(d);
        return true;
      }
#endif
#if defined(ANNUL_HAS_CATALYST_AQL)
      if (drv_.backend_ == BiweaveGpuBackend::Aql) {
        const catalyst::AqlKernelInfo* k = drv_.aql_mod_.find_kernel(kernel_name);
        if (!k) {
          err = std::string("BiweaveGpuDriver(aql/graph): missing kernel '") + kernel_name + "'";
          return false;
        }
        const size_t base_off = (aql_blob_.size() + 63u) & ~size_t{63u};
        aql_blob_.resize(base_off, 0u);
        size_t off = 0u;
        auto push_aql = [&](const auto& v) {
          using T = std::decay_t<decltype(v)>;
          if constexpr (std::is_same_v<T, GpuPtr>) {
            off = (off + 7u) & ~size_t{7u};
            aql_blob_.resize(base_off + off + sizeof(uint64_t), 0u);
            std::memcpy(aql_blob_.data() + base_off + off, &v.va, sizeof(uint64_t));
            off += sizeof(uint64_t);
          } else {
            constexpr size_t al = alignof(T);
            off = (off + (al - 1u)) & ~(al - 1u);
            aql_blob_.resize(base_off + off + sizeof(T), 0u);
            std::memcpy(aql_blob_.data() + base_off + off, &v, sizeof(T));
            off += sizeof(T);
          }
        };
        (push_aql(args), ...);
        catalyst::PrebakedDispatch pd{};
        pd.kernarg_offset = base_off;
        pd.kernarg_size = off;
        if (!drv_.aql_rt_ptr_ || !drv_.aql_rt_ptr_->make_dispatch_packet(
                drv_.aql_mod_, *k, /*kernarg_va=*/0ull,
                gx, gy, gz,
                static_cast<uint16_t>(bx), static_cast<uint16_t>(by), static_cast<uint16_t>(bz),
                pd.packet, err)) {
          return false;
        }
        if (!barrier) {
          pd.packet.header = catalyst::without_barrier(pd.packet.header);
        }
        g_.aql_seq.dispatches.push_back(pd);
        return true;
      }
#endif
#if defined(ANNUL_HAS_CATALYST_ZE)
      if (drv_.backend_ == BiweaveGpuBackend::Ze) {
        (void)barrier;
        const catalyst_ze::ZeKernelInfo* k = drv_.ze_mod_.find_kernel(kernel_name);
        if (!k) {
          err = std::string("BiweaveGpuDriver(ze/graph): missing kernel '") + kernel_name + "'";
          return false;
        }
        auto pack_fn = [&](catalyst_ze::ZeArgPacker& p) -> bool {
          bool ok = true;
          auto push_ze = [&](const auto& v) {
            if (!ok) return;
            using T = std::decay_t<decltype(v)>;
            if constexpr (std::is_same_v<T, GpuPtr>) {
              ok = p.push_ptr(v.va, err);
            } else {
              ok = p.push(v, err);
            }
          };
          (push_ze(args), ...);
          return ok;
        };
        return drv_.ze_rt_.append_kernel(g_.ze_seq.cl, k, gx, gy, gz, bx, by, bz, pack_fn, err);
      }
#endif
      err = "BiweaveGpuDriver::GraphBuilder::launch: unsupported backend";
      return false;
    }

    [[nodiscard]] bool finalize(std::string& err) {
#if defined(ANNUL_HAS_CATALYST_CUDA)
      if (drv_.backend_ == BiweaveGpuBackend::Cuda) {
        return drv_.cuda_rt_.capture_sequence(g_.cuda_seq, err);
      }
#endif
#if defined(ANNUL_HAS_CATALYST_AQL)
      if (drv_.backend_ == BiweaveGpuBackend::Aql) {
        if (g_.aql_seq.dispatches.empty()) return true;
        const size_t slab_sz = std::max<size_t>(align256(aql_blob_.size()), 4096u);
        if (!drv_.aql_rt_ptr_ || !drv_.aql_rt_ptr_->alloc_host_staging(slab_sz, 4096u, g_.aql_seq.owned_kernarg_slab, err)) {
          return false;
        }
        g_.aql_seq.bind_owned_slab();
        std::memset(g_.aql_seq.slab_host_ptr, 0, g_.aql_seq.slab_bytes);
        if (!aql_blob_.empty()) {
          std::memcpy(g_.aql_seq.slab_host_ptr, aql_blob_.data(), aql_blob_.size());
        }
        for (auto& d : g_.aql_seq.dispatches) {
          d.packet.kernarg_address = g_.aql_seq.slab_dev_va + d.kernarg_offset;
        }
        // Preserve acq=kAqlFenceScopeAgent even on bar=0 concurrent K/V dispatches so GFX11/GFX12
        // L0/L1 caches always invalidate before reading producer-written norm_va!
        const size_t n = g_.aql_seq.dispatches.size();
        const uint64_t term_sig = drv_.aql_rt_ptr_->batch_signal_va();
        g_.aql_seq.completion_signal_va = term_sig;
        if (n == 1u) {
          g_.aql_seq.dispatches[0].packet.header = catalyst::make_aql_header(
              catalyst::kAqlPacketTypeKernelDispatch, true,
              catalyst::kAqlFenceScopeSystem, catalyst::kAqlFenceScopeSystem);
          g_.aql_seq.dispatches[0].packet.completion_signal = term_sig;
        } else {
          g_.aql_seq.dispatches[0].packet.header = catalyst::make_aql_header(
              catalyst::kAqlPacketTypeKernelDispatch, true,
              catalyst::kAqlFenceScopeSystem, catalyst::kAqlFenceScopeAgent);
          g_.aql_seq.dispatches[0].packet.completion_signal = 0ull;
          for (size_t i = 1u; i + 1u < n; ++i) {
            const bool bar = ((g_.aql_seq.dispatches[i].packet.header >> 8u) & 1u) != 0u;
            g_.aql_seq.dispatches[i].packet.header = catalyst::make_aql_header(
                catalyst::kAqlPacketTypeKernelDispatch, bar,
                catalyst::kAqlFenceScopeAgent, catalyst::kAqlFenceScopeAgent);
            g_.aql_seq.dispatches[i].packet.completion_signal = 0ull;
          }
          g_.aql_seq.dispatches[n - 1u].packet.header = catalyst::make_aql_header(
              catalyst::kAqlPacketTypeKernelDispatch, true,
              catalyst::kAqlFenceScopeAgent, catalyst::kAqlFenceScopeSystem);
          g_.aql_seq.dispatches[n - 1u].packet.completion_signal = term_sig;
        }
        return true;
      }
#endif
#if defined(ANNUL_HAS_CATALYST_ZE)
      if (drv_.backend_ == BiweaveGpuBackend::Ze) {
        return drv_.ze_rt_.close_command_list(g_.ze_seq.cl, err);
      }
#endif
      err = "BiweaveGpuDriver::GraphBuilder::finalize: unsupported backend";
      return false;
    }

   private:
    DiscreteGpuDriver& drv_;
    DiscretePrebakedGraph& g_;
#if defined(ANNUL_HAS_CATALYST_AQL)
    std::vector<uint8_t> aql_blob_{};
#endif
  };

  class EagerBuilder {
   public:
    explicit EagerBuilder(DiscreteGpuDriver& drv) noexcept : drv_(drv) {}

    template <typename... Args>
    [[nodiscard]] bool launch(
        const char* kernel_name,
        uint32_t gx, uint32_t gy, uint32_t gz,
        uint32_t bx, uint32_t by, uint32_t bz,
        bool /*barrier*/,
        std::string& err,
        const Args&... args) {
      return drv_.launch(kernel_name, gx, gy, gz, bx, by, bz, err, args...);
    }

   private:
    DiscreteGpuDriver& drv_;
  };

  DiscreteGpuDriver() = default;
  ~DiscreteGpuDriver() { shutdown(); }

  DiscreteGpuDriver(const DiscreteGpuDriver&) = delete;
  DiscreteGpuDriver& operator=(const DiscreteGpuDriver&) = delete;

  [[nodiscard]] BiweaveGpuBackend backend() const noexcept { return backend_; }
  [[nodiscard]] const std::string& device_name() const noexcept { return dev_name_; }
  [[nodiscard]] bool ready() const noexcept { return ready_; }

  void destroy_graph(DiscretePrebakedGraph& g) noexcept {
#if defined(ANNUL_HAS_CATALYST_CUDA)
    if (g.backend == BiweaveGpuBackend::Cuda && cuda_rt_.is_initialized()) {
      cuda_rt_.destroy_sequence(g.cuda_seq);
    }
#endif
#if defined(ANNUL_HAS_CATALYST_AQL)
    if (g.backend == BiweaveGpuBackend::Aql && aql_rt_ptr_ != nullptr && aql_rt_ptr_->is_initialized()) {
      aql_rt_ptr_->free_buffer(g.aql_seq.owned_kernarg_slab);
    }
#endif
#if defined(ANNUL_HAS_CATALYST_ZE)
    if (g.backend == BiweaveGpuBackend::Ze && ze_rt_.initialized()) {
      ze_rt_.destroy_sequence(g.ze_seq);
    }
#endif
    g = DiscretePrebakedGraph{};
  }

  [[nodiscard]] bool replay_graph(DiscretePrebakedGraph& g, std::string& err) {
#if defined(ANNUL_HAS_CATALYST_CUDA)
    if (backend_ == BiweaveGpuBackend::Cuda) {
      return cuda_rt_.replay_sequence(g.cuda_seq, /*wait_completion=*/true, err);
    }
#endif
#if defined(ANNUL_HAS_CATALYST_AQL)
    if (backend_ == BiweaveGpuBackend::Aql) {
      if (!aql_rt_ptr_) {
        err = "BiweaveGpuDriver::replay_graph(aql): KfdRuntime pointer is null";
        return false;
      }
      return aql_rt_ptr_->submit_prebaked(g.aql_seq, /*wait_completion=*/true, err);
    }
#endif
#if defined(ANNUL_HAS_CATALYST_ZE)
    if (backend_ == BiweaveGpuBackend::Ze) {
      return ze_rt_.replay_sequence(g.ze_seq, /*wait_completion=*/true, err);
    }
#endif
    err = "BiweaveGpuDriver::replay_graph: unsupported backend";
    return false;
  }

  void shutdown() noexcept {
#if defined(ANNUL_HAS_CATALYST_CUDA)
    cuda_kernel_map_.clear();
#endif
#if defined(ANNUL_HAS_CATALYST_AQL)
    if (backend_ == BiweaveGpuBackend::Aql && aql_rt_ptr_ != nullptr && aql_rt_ptr_->is_initialized()) {
      aql_rt_ptr_->free_buffer(aql_kernarg_);
      aql_rt_ptr_->unload_hsaco(aql_mod_);
      if (owns_aql_rt_) {
        owned_aql_rt_.shutdown();
      }
    }
    aql_rt_ptr_ = nullptr;
    owns_aql_rt_ = false;
#endif
#if defined(ANNUL_HAS_CATALYST_ZE)
    if (backend_ == BiweaveGpuBackend::Ze && ze_rt_.initialized()) {
      ze_rt_.destroy_command_list(ze_cl_);
      ze_rt_.destroy_module(ze_mod_);
    }
#endif
    ready_ = false;
    backend_ = BiweaveGpuBackend::Cpu;
  }

  [[nodiscard]] bool init(BiweaveGpuBackend target, const BiweaveGpuOptions& opts, std::string& err) {
    shutdown();
    if (target == BiweaveGpuBackend::Cuda) {
#if defined(ANNUL_HAS_CATALYST_CUDA)
      std::string mod_path = opts.module_path.empty() ? env_or_empty("ANNUL_BIWEAVE_CUBIN") : opts.module_path;
      if (mod_path.empty()) {
        err = "BiweaveGpuDriver(cuda): missing .cubin path (pass --vit-cubin or ANNUL_BIWEAVE_CUBIN)";
        return false;
      }
      if (!cuda_rt_.init(opts.device_ordinal, err)) return false;
      if (!cuda_rt_.load_cubin_file(mod_path, cuda_mod_, err)) return false;
      cuda_kernel_map_.reserve(cuda_mod_.kernels.size() * 2u);
      for (const auto& ki : cuda_mod_.kernels) {
        cuda_kernel_map_[ki.name] = &ki;
      }
      backend_ = BiweaveGpuBackend::Cuda;
      dev_name_ = cuda_rt_.device_name();
      ready_ = true;
      return true;
#else
      (void)opts;
      err = "BiweaveGpuDriver: binary was not compiled with ANNUL_HAS_CATALYST_CUDA";
      return false;
#endif
    }
    if (target == BiweaveGpuBackend::Aql) {
#if defined(ANNUL_HAS_CATALYST_AQL)
      std::string mod_path = opts.module_path.empty() ? env_or_empty("ANNUL_BIWEAVE_HSACO") : opts.module_path;
      if (mod_path.empty()) {
        err = "BiweaveGpuDriver(aql): missing .hsaco path (pass --vit-hsaco or ANNUL_BIWEAVE_HSACO)";
        return false;
      }
      if (opts.external_aql_runtime != nullptr) {
        aql_rt_ptr_ = static_cast<catalyst::KfdRuntime*>(opts.external_aql_runtime);
        owns_aql_rt_ = false;
        if (!aql_rt_ptr_->is_initialized()) {
          err = "BiweaveGpuDriver(aql): external KfdRuntime is not initialized";
          aql_rt_ptr_ = nullptr;
          return false;
        }
      } else {
        if (!owned_aql_rt_.init(err)) return false;
        aql_rt_ptr_ = &owned_aql_rt_;
        owns_aql_rt_ = true;
      }
      if (!aql_rt_ptr_->load_hsaco_file(mod_path, aql_mod_, err)) {
        if (owns_aql_rt_) owned_aql_rt_.shutdown();
        aql_rt_ptr_ = nullptr;
        owns_aql_rt_ = false;
        return false;
      }
      if (!aql_rt_ptr_->alloc_host_staging(4096u, 4096u, aql_kernarg_, err)) {
        aql_rt_ptr_->unload_hsaco(aql_mod_);
        if (owns_aql_rt_) owned_aql_rt_.shutdown();
        aql_rt_ptr_ = nullptr;
        owns_aql_rt_ = false;
        return false;
      }
      backend_ = BiweaveGpuBackend::Aql;
      dev_name_ = "Catalyst-AQL";
      ready_ = true;
      return true;
#else
      (void)opts;
      err = "BiweaveGpuDriver: binary was not compiled with ANNUL_HAS_CATALYST_AQL";
      return false;
#endif
    }
    if (target == BiweaveGpuBackend::Ze) {
#if defined(ANNUL_HAS_CATALYST_ZE)
      std::string mod_path = opts.module_path.empty() ? env_or_empty("ANNUL_BIWEAVE_ZEBIN") : opts.module_path;
      if (mod_path.empty()) {
        err = "BiweaveGpuDriver(ze): missing .zebin/.spv path (pass --vit-zebin or ANNUL_BIWEAVE_ZEBIN)";
        return false;
      }
      catalyst_ze::ZeRuntimeOptions zopts{};
      zopts.pci_bdf = opts.ze_pci_bdf.empty() ? env_or_empty("ANNUL_BIWEAVE_ZE_BDF") : opts.ze_pci_bdf;
      if (!ze_rt_.init(zopts, err)) return false;
      if (!ze_rt_.load_module_file(mod_path, ze_mod_, err)) return false;
      if (!ze_rt_.create_command_list(ze_cl_, err)) return false;
      backend_ = BiweaveGpuBackend::Ze;
      dev_name_ = "Catalyst-ZE";
      ready_ = true;
      return true;
#else
      (void)opts;
      err = "BiweaveGpuDriver: binary was not compiled with ANNUL_HAS_CATALYST_ZE";
      return false;
#endif
    }
    err = "BiweaveGpuDriver: unsupported discrete GPU backend";
    return false;
  }

  [[nodiscard]] bool alloc(size_t bytes, DiscreteGpuAlloc& out, std::string& err) {
    free_buf(out);
    const size_t sz = std::max<size_t>(align256(bytes), 256u);
#if defined(ANNUL_HAS_CATALYST_CUDA)
    if (backend_ == BiweaveGpuBackend::Cuda) {
      if (!cuda_rt_.alloc_device(sz, out.cuda_buf, err)) return false;
      out.va = static_cast<uint64_t>(out.cuda_buf.dptr);
      out.size = sz;
      return true;
    }
#endif
#if defined(ANNUL_HAS_CATALYST_AQL)
    if (backend_ == BiweaveGpuBackend::Aql) {
      if (!aql_rt_ptr_ || !aql_rt_ptr_->alloc_coherent_uma(sz, 4096u, out.aql_buf, err)) return false;
      out.va = out.aql_buf.va;
      out.host_mapped = out.aql_buf.cpu_ptr;
      out.size = sz;
      return true;
    }
#endif
#if defined(ANNUL_HAS_CATALYST_ZE)
    if (backend_ == BiweaveGpuBackend::Ze) {
      if (!ze_rt_.alloc_device_private(sz, out.ze_buf, err, 256u)) return false;
      out.va = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(out.ze_buf.ptr));
      out.size = sz;
      return true;
    }
#endif
    err = "BiweaveGpuDriver::alloc: driver not initialized";
    return false;
  }

  void free_buf(DiscreteGpuAlloc& b) noexcept {
    if (!b.valid()) return;
#if defined(ANNUL_HAS_CATALYST_CUDA)
    if (backend_ == BiweaveGpuBackend::Cuda) cuda_rt_.free_device(b.cuda_buf);
#endif
#if defined(ANNUL_HAS_CATALYST_AQL)
    if (backend_ == BiweaveGpuBackend::Aql && aql_rt_ptr_ != nullptr) aql_rt_ptr_->free_buffer(b.aql_buf);
#endif
#if defined(ANNUL_HAS_CATALYST_ZE)
    if (backend_ == BiweaveGpuBackend::Ze) ze_rt_.free_buffer(b.ze_buf);
#endif
    b = DiscreteGpuAlloc{};
  }

  [[nodiscard]] bool copy_h2d(uint64_t dst_va, const DiscreteGpuAlloc& base_buf, size_t off,
                              const void* src, size_t bytes, std::string& err) {
    if (bytes == 0u) return true;
#if defined(ANNUL_HAS_CATALYST_CUDA)
    if (backend_ == BiweaveGpuBackend::Cuda) {
      (void)base_buf;
      (void)off;
      return cuda_rt_.copy_h2d(reinterpret_cast<void*>(static_cast<uintptr_t>(dst_va)), src, bytes, err);
    }
#endif
#if defined(ANNUL_HAS_CATALYST_AQL)
    if (backend_ == BiweaveGpuBackend::Aql) {
      (void)dst_va;
      if (!base_buf.host_mapped || off + bytes > base_buf.size) {
        err = "BiweaveGpuDriver(aql)::copy_h2d out of bounds";
        return false;
      }
      std::memcpy(static_cast<uint8_t*>(base_buf.host_mapped) + off, src, bytes);
      return true;
    }
#endif
#if defined(ANNUL_HAS_CATALYST_ZE)
    if (backend_ == BiweaveGpuBackend::Ze) {
      (void)base_buf;
      (void)off;
      return ze_rt_.copy_h2d(reinterpret_cast<void*>(static_cast<uintptr_t>(dst_va)), src, bytes, err);
    }
#endif
    err = "BiweaveGpuDriver::copy_h2d: driver not initialized";
    return false;
  }

  [[nodiscard]] bool copy_d2h(void* dst, uint64_t src_va, const DiscreteGpuAlloc& base_buf,
                              size_t off, size_t bytes, std::string& err) {
    if (bytes == 0u) return true;
#if defined(ANNUL_HAS_CATALYST_CUDA)
    if (backend_ == BiweaveGpuBackend::Cuda) {
      (void)base_buf;
      (void)off;
      return cuda_rt_.copy_d2h(dst, reinterpret_cast<const void*>(static_cast<uintptr_t>(src_va)), bytes, err);
    }
#endif
#if defined(ANNUL_HAS_CATALYST_AQL)
    if (backend_ == BiweaveGpuBackend::Aql) {
      (void)src_va;
      if (!base_buf.host_mapped || off + bytes > base_buf.size) {
        err = "BiweaveGpuDriver(aql)::copy_d2h out of bounds";
        return false;
      }
      std::memcpy(dst, static_cast<const uint8_t*>(base_buf.host_mapped) + off, bytes);
      return true;
    }
#endif
#if defined(ANNUL_HAS_CATALYST_ZE)
    if (backend_ == BiweaveGpuBackend::Ze) {
      (void)base_buf;
      (void)off;
      return ze_rt_.copy_d2h(dst, reinterpret_cast<const void*>(static_cast<uintptr_t>(src_va)), bytes, err);
    }
#endif
    err = "BiweaveGpuDriver::copy_d2h: driver not initialized";
    return false;
  }

  template <typename... Args>
  [[nodiscard]] bool launch(const char* kernel_name,
                            uint32_t gx, uint32_t gy, uint32_t gz,
                            uint32_t bx, uint32_t by, uint32_t bz,
                            std::string& err,
                            const Args&... args) {
    if (gx == 0u || gy == 0u || gz == 0u) return true;
#if defined(ANNUL_HAS_CATALYST_CUDA)
    if (backend_ == BiweaveGpuBackend::Cuda) {
      const auto* k = find_cuda_kernel(kernel_name);
      if (!k) {
        err = std::string("BiweaveGpuDriver(cuda): missing kernel '") + kernel_name + "'";
        return false;
      }
      std::array<uint64_t, sizeof...(Args)> slots{};
      std::array<void*, sizeof...(Args)> ptrs{};
      size_t idx = 0u;
      auto bind_one = [&](const auto& v) {
        using T = std::decay_t<decltype(v)>;
        if constexpr (std::is_same_v<T, GpuPtr>) {
          slots[idx] = v.va;
          ptrs[idx] = &slots[idx];
        } else {
          static_assert(sizeof(T) <= sizeof(uint64_t) && std::is_trivially_copyable_v<T>);
          std::memcpy(&slots[idx], &v, sizeof(T));
          ptrs[idx] = &slots[idx];
        }
        ++idx;
      };
      (bind_one(args), ...);
      return cuda_rt_.launch_raw(*k, gx, gy, gz,
                                 static_cast<uint16_t>(bx),
                                 static_cast<uint16_t>(by),
                                 static_cast<uint16_t>(bz),
                                 ptrs.data(), err);
    }
#endif
#if defined(ANNUL_HAS_CATALYST_AQL)
    if (backend_ == BiweaveGpuBackend::Aql) {
      const catalyst::AqlKernelInfo* k = aql_mod_.find_kernel(kernel_name);
      if (!k) {
        err = std::string("BiweaveGpuDriver(aql): missing kernel '") + kernel_name + "'";
        return false;
      }
      uint8_t* dst = static_cast<uint8_t*>(aql_kernarg_.cpu_ptr);
      size_t off = 0u;
      auto push_aql = [&](const auto& v) {
        using T = std::decay_t<decltype(v)>;
        if constexpr (std::is_same_v<T, GpuPtr>) {
          off = (off + 7u) & ~size_t{7u};
          std::memcpy(dst + off, &v.va, sizeof(uint64_t));
          off += sizeof(uint64_t);
        } else {
          constexpr size_t al = alignof(T);
          off = (off + (al - 1u)) & ~(al - 1u);
          std::memcpy(dst + off, &v, sizeof(T));
          off += sizeof(T);
        }
      };
      (push_aql(args), ...);
      if (!aql_rt_ptr_) {
        err = "BiweaveGpuDriver(aql): KfdRuntime pointer is null";
        return false;
      }
      return aql_rt_ptr_->submit_single_dispatch(
          aql_mod_, *k, aql_kernarg_.va, gx, gy, gz,
          static_cast<uint16_t>(bx), static_cast<uint16_t>(by), static_cast<uint16_t>(bz),
          true, err);
    }
#endif
#if defined(ANNUL_HAS_CATALYST_ZE)
    if (backend_ == BiweaveGpuBackend::Ze) {
      const catalyst_ze::ZeKernelInfo* k = ze_mod_.find_kernel(kernel_name);
      if (!k) {
        err = std::string("BiweaveGpuDriver(ze): missing kernel '") + kernel_name + "'";
        return false;
      }
      if (!ze_rt_.reset_command_list(ze_cl_, err)) return false;
      auto pack_fn = [&](catalyst_ze::ZeArgPacker& p) -> bool {
        bool ok = true;
        auto push_ze = [&](const auto& v) {
          if (!ok) return;
          using T = std::decay_t<decltype(v)>;
          if constexpr (std::is_same_v<T, GpuPtr>) {
            ok = p.push_ptr(v.va, err);
          } else {
            ok = p.push(v, err);
          }
        };
        (push_ze(args), ...);
        return ok;
      };
      if (!ze_rt_.append_kernel(ze_cl_, k, gx, gy, gz, bx, by, bz, pack_fn, err)) return false;
      return ze_rt_.execute_sync(ze_cl_, err);
    }
#endif
    err = "BiweaveGpuDriver::launch: driver not initialized";
    return false;
  }

 private:
#if defined(ANNUL_HAS_CATALYST_CUDA)
  [[nodiscard]] const catalyst_cuda::CudaKernelInfo* find_cuda_kernel(
      std::string_view name) const noexcept {
    if (auto it = cuda_kernel_map_.find(name); it != cuda_kernel_map_.end()) {
      return it->second;
    }
    return nullptr;
  }
#endif

  BiweaveGpuBackend backend_ = BiweaveGpuBackend::Cpu;
  std::string dev_name_{};
  bool ready_ = false;
#if defined(ANNUL_HAS_CATALYST_CUDA)
  catalyst_cuda::CudaRuntime cuda_rt_{};
  catalyst_cuda::CudaModule cuda_mod_{};
  std::unordered_map<std::string_view, const catalyst_cuda::CudaKernelInfo*> cuda_kernel_map_{};
#endif
#if defined(ANNUL_HAS_CATALYST_AQL)
  static catalyst::KfdRuntimeConfig make_default_aql_cfg() noexcept {
    catalyst::KfdRuntimeConfig cfg{};
    cfg.prefer_noncoherent_apu = true;
    return cfg;
  }
  catalyst::KfdRuntime owned_aql_rt_{make_default_aql_cfg()};
  catalyst::KfdRuntime* aql_rt_ptr_ = nullptr;
  bool owns_aql_rt_ = false;
  catalyst::HsacoModule aql_mod_{};
  catalyst::KfdBuffer aql_kernarg_{};
#endif
#if defined(ANNUL_HAS_CATALYST_ZE)
  catalyst_ze::ZeRuntime ze_rt_{};
  catalyst_ze::ZeModule ze_mod_{};
  catalyst_ze::ZeCommandList ze_cl_{};
#endif
};

template <typename Key, size_t kMaxEntries = 16u>
class DiscreteGraphCache {
 public:
  struct Entry {
    Key key{};
    DiscretePrebakedGraph graph{};
    uint64_t last_touch = 0u;
  };

  void clear(DiscreteGpuDriver* drv) noexcept {
    if (drv != nullptr) {
      for (auto& e : entries_) drv->destroy_graph(e.graph);
    }
    entries_.clear();
    clock_ = 0u;
  }

  void reset_stats() noexcept {
    hits_ = 0u;
    captures_ = 0u;
  }

  [[nodiscard]] DiscretePrebakedGraph* find(const Key& k) noexcept {
    for (auto& e : entries_) {
      if (e.key == k) {
        e.last_touch = ++clock_;
        ++hits_;
        return &e.graph;
      }
    }
    return nullptr;
  }

  DiscretePrebakedGraph& insert(
      DiscreteGpuDriver& drv, const Key& k, DiscretePrebakedGraph&& g) {
    ++captures_;
    for (auto& e : entries_) {
      if (e.key == k) {
        drv.destroy_graph(e.graph);
        e.graph = std::move(g);
        e.last_touch = ++clock_;
        return e.graph;
      }
    }
    if (entries_.size() >= kMaxEntries) {
      size_t victim = 0u;
      for (size_t i = 1u; i < entries_.size(); ++i) {
        if (entries_[i].last_touch < entries_[victim].last_touch) victim = i;
      }
      drv.destroy_graph(entries_[victim].graph);
      entries_[victim] = Entry{k, std::move(g), ++clock_};
      return entries_[victim].graph;
    }
    entries_.push_back(Entry{k, std::move(g), ++clock_});
    return entries_.back().graph;
  }

  [[nodiscard]] uint64_t hits() const noexcept { return hits_; }
  [[nodiscard]] uint64_t captures() const noexcept { return captures_; }

 private:
  std::vector<Entry> entries_;
  uint64_t clock_ = 0u;
  uint64_t hits_ = 0u;
  uint64_t captures_ = 0u;
};

class DiscreteSlabPacker {
 public:
  void add_bytes(const void* src, size_t n_bytes, uint64_t* out_off) {
    const size_t off = align256(blob_.size());
    blob_.resize(off + n_bytes, 0u);
    if (n_bytes > 0u && src != nullptr) {
      std::memcpy(blob_.data() + off, src, n_bytes);
    }
    if (out_off) *out_off = static_cast<uint64_t>(off);
  }

  template <typename T>
  void add_span(std::span<const T> s, uint64_t* out_off) {
    add_bytes(s.data(), s.size() * sizeof(T), out_off);
  }

  [[nodiscard]] bool commit(DiscreteGpuDriver& drv, DiscreteGpuAlloc& slab, std::string& err) {
    blob_.resize(std::max<size_t>(align256(blob_.size()), 256u), 0u);
    if (!drv.alloc(blob_.size(), slab, err)) return false;
    return drv.copy_h2d(slab.va, slab, 0u, blob_.data(), blob_.size(), err);
  }

 private:
  std::vector<uint8_t> blob_;
};

#endif  // CUDA || AQL || ZE

}  // namespace detail

// ============================================================================
// 1. Unified 4-Silicon Zero-CPU Biweave Projector Engine (Vision & Audio)
// ============================================================================

class BiweaveGpuProjector {
 public:
  BiweaveGpuProjector() = default;
  ~BiweaveGpuProjector() { unload(); }

  BiweaveGpuProjector(const BiweaveGpuProjector&) = delete;
  BiweaveGpuProjector& operator=(const BiweaveGpuProjector&) = delete;

  [[nodiscard]] bool loaded() const noexcept { return loaded_; }
  [[nodiscard]] bool gpu_active() const noexcept {
    return loaded_ && active_backend_ != BiweaveGpuBackend::Cpu;
  }
  [[nodiscard]] BiweaveGpuBackend active_backend() const noexcept { return active_backend_; }
  [[nodiscard]] const char* active_backend_name() const noexcept {
    return biweave_gpu_backend_name(active_backend_);
  }

  [[nodiscard]] uint64_t graph_hits() const noexcept {
#if defined(ANNUL_HAS_CATALYST_METAL)
    if (active_backend_ == BiweaveGpuBackend::Metal) return metal_proj_.graph_hits();
#endif
#if defined(ANNUL_HAS_CATALYST_CUDA) || defined(ANNUL_HAS_CATALYST_AQL) || defined(ANNUL_HAS_CATALYST_ZE)
    return disc_graphs_.hits();
#else
    return 0u;
#endif
  }

  [[nodiscard]] uint64_t graph_captures() const noexcept {
#if defined(ANNUL_HAS_CATALYST_METAL)
    if (active_backend_ == BiweaveGpuBackend::Metal) return metal_proj_.graph_captures();
#endif
#if defined(ANNUL_HAS_CATALYST_CUDA) || defined(ANNUL_HAS_CATALYST_AQL) || defined(ANNUL_HAS_CATALYST_ZE)
    return disc_graphs_.captures();
#else
    return 0u;
#endif
  }

#if defined(ANNUL_HAS_CATALYST_METAL)
  [[nodiscard]] biweave_metal::BiweaveProjectorMetalEngine& metal_engine() noexcept {
    return metal_proj_;
  }
#endif

  void unload() noexcept {
#if defined(ANNUL_HAS_CATALYST_METAL)
    metal_proj_.unload();
#endif
#if defined(ANNUL_HAS_CATALYST_CUDA) || defined(ANNUL_HAS_CATALYST_AQL) || defined(ANNUL_HAS_CATALYST_ZE)
    disc_graphs_.clear(drv_.get());
    disc_graphs_.reset_stats();
    if (drv_) {
      drv_->free_buf(w_slab_);
      drv_->free_buf(sc_slab_);
      drv_->shutdown();
      drv_.reset();
    }
    sc_cap_tok_ = 0;
#endif
    loaded_ = false;
    active_backend_ = BiweaveGpuBackend::Cpu;
  }

  [[nodiscard]] bool load_weights(
      int32_t in_dim,
      int32_t out_dim,
      std::span<const float> fc1_w,
      std::span<const float> fc1_b,
      std::span<const float> fc2_w,
      std::span<const float> fc2_b,
      std::span<const float> norm_gamma,
      bool apply_rms_norm,
      float norm_eps,
      const BiweaveGpuOptions& opts,
      std::string& err) {
    (void)in_dim;
    (void)out_dim;
    (void)fc1_w;
    (void)fc1_b;
    (void)fc2_w;
    (void)fc2_b;
    (void)norm_gamma;
    (void)apply_rms_norm;
    (void)norm_eps;
    unload();
    BiweaveGpuBackend target = opts.backend;
    if (target == BiweaveGpuBackend::Auto) {
      target = default_compiled_biweave_gpu_backend();
    }

    if (target == BiweaveGpuBackend::Metal) {
#if defined(ANNUL_HAS_CATALYST_METAL)
      auto& ctx = biweave_metal::shared_biweave_metal_context();
      std::string m_err;
      if (ctx.init(m_err, opts.module_path) &&
          metal_proj_.load_weights(ctx, in_dim, out_dim, fc1_w, fc1_b, fc2_w, fc2_b,
                                   norm_gamma, apply_rms_norm, norm_eps,
                                   opts.projector_bf16, m_err, opts.enable_graphs)) {
        active_backend_ = BiweaveGpuBackend::Metal;
        loaded_ = true;
        return true;
      }
      if (opts.require_gpu) {
        err = "BiweaveGpuProjector(metal) failed closed: " + m_err;
        return false;
      }
#else
      if (opts.require_gpu) {
        err = "BiweaveGpuProjector: binary not compiled with ANNUL_HAS_CATALYST_METAL";
        return false;
      }
#endif
    } else if (target == BiweaveGpuBackend::Cuda || target == BiweaveGpuBackend::Aql ||
               target == BiweaveGpuBackend::Ze) {
#if defined(ANNUL_HAS_CATALYST_CUDA) || defined(ANNUL_HAS_CATALYST_AQL) || defined(ANNUL_HAS_CATALYST_ZE)
      auto drv = std::make_unique<detail::DiscreteGpuDriver>();
      std::string d_err;
      if (drv->init(target, opts, d_err)) {
        detail::DiscreteSlabPacker sp;
        sp.add_span<float>(fc1_w, &fc1_w_off_);
        sp.add_span<float>(fc1_b, &fc1_b_off_);
        sp.add_span<float>(fc2_w, &fc2_w_off_);
        sp.add_span<float>(fc2_b, &fc2_b_off_);
        has_gamma_ = !norm_gamma.empty();
        if (has_gamma_) sp.add_span<float>(norm_gamma, &gamma_off_);
        if (sp.commit(*drv, w_slab_, d_err)) {
          drv_ = std::move(drv);
          in_dim_ = in_dim;
          out_dim_ = out_dim;
          apply_rms_ = apply_rms_norm;
          norm_eps_ = norm_eps;
          enable_graphs_ = opts.enable_graphs;
          active_backend_ = target;
          loaded_ = true;
          return true;
        }
      }
      if (opts.require_gpu) {
        err = "BiweaveGpuProjector(" + std::string(biweave_gpu_backend_name(target)) +
              ") failed closed: " + d_err;
        return false;
      }
#else
      if (opts.require_gpu) {
        err = "BiweaveGpuProjector: binary not compiled with requested discrete GPU backend";
        return false;
      }
#endif
    }

    if (opts.require_gpu && target != BiweaveGpuBackend::Cpu) {
      err = "BiweaveGpuProjector: no GPU backend initialized";
      return false;
    }
    return false;
  }

  [[nodiscard]] bool forward(
      std::span<const float> x_in,
      int32_t num_tokens,
      std::vector<float>& out_embeds,
      std::string& err) {
    (void)x_in;
    (void)num_tokens;
    (void)out_embeds;
    if (!loaded_) {
      err = "BiweaveGpuProjector: not loaded";
      return false;
    }
#if defined(ANNUL_HAS_CATALYST_METAL)
    if (active_backend_ == BiweaveGpuBackend::Metal) {
      return metal_proj_.forward(x_in, num_tokens, out_embeds, err);
    }
#endif
#if defined(ANNUL_HAS_CATALYST_CUDA) || defined(ANNUL_HAS_CATALYST_AQL) || defined(ANNUL_HAS_CATALYST_ZE)
    if (active_backend_ == BiweaveGpuBackend::Cuda ||
        active_backend_ == BiweaveGpuBackend::Aql ||
        active_backend_ == BiweaveGpuBackend::Ze) {
      using detail::GpuPtr;
      std::lock_guard<std::mutex> lk(mu_);
      if (num_tokens <= 0) {
        out_embeds.clear();
        return true;
      }
      if (num_tokens > sc_cap_tok_ || !sc_slab_.valid()) {
        disc_graphs_.clear(drv_.get());
        const int32_t cap = std::max<int32_t>(num_tokens, 64);
        size_t cur = 0u;
        auto push = [&](size_t bytes) -> size_t {
          const size_t o = cur;
          cur = detail::align256(cur + bytes);
          return o;
        };
        sc_in_off_ = push(static_cast<size_t>(cap) * in_dim_ * sizeof(float));
        sc_mid_off_ = push(static_cast<size_t>(cap) * out_dim_ * sizeof(float));
        sc_out_off_ = push(static_cast<size_t>(cap) * out_dim_ * sizeof(float));
        if (!drv_->alloc(cur, sc_slab_, err)) return false;
        sc_cap_tok_ = cap;
      }
      const uint64_t wb = w_slab_.va;
      const uint64_t sb = sc_slab_.va;
      if (!drv_->copy_h2d(sb + sc_in_off_, sc_slab_, sc_in_off_,
                          x_in.data(), x_in.size() * sizeof(float), err)) {
        return false;
      }

      auto emit_proj = [&](auto& builder) -> bool {
        if (!builder.launch("k_biweave_f32_gemm_tiled",
                            detail::ceil_div_u32(out_dim_, 64), detail::ceil_div_u32(num_tokens, 64), 1u,
                            256u, 1u, 1u, true, err,
                            GpuPtr{sb + sc_in_off_}, GpuPtr{wb + fc1_w_off_}, GpuPtr{wb + fc1_b_off_},
                            GpuPtr{sb + sc_mid_off_}, num_tokens, out_dim_, in_dim_, int32_t{0}, int32_t{1}) ||
            !builder.launch("k_biweave_f32_gemm_tiled",
                            detail::ceil_div_u32(out_dim_, 64), detail::ceil_div_u32(num_tokens, 64), 1u,
                            256u, 1u, 1u, true, err,
                            GpuPtr{sb + sc_mid_off_}, GpuPtr{wb + fc2_w_off_}, GpuPtr{wb + fc2_b_off_},
                            GpuPtr{sb + sc_out_off_}, num_tokens, out_dim_, out_dim_, int32_t{0}, int32_t{0})) {
          return false;
        }
        if (apply_rms_) {
          if (has_gamma_) {
            if (!builder.launch("k_muse_vis_rmsnorm_gamma_f32",
                                static_cast<uint32_t>(num_tokens), 1u, 1u, 256u, 1u, 1u, true, err,
                                GpuPtr{sb + sc_out_off_}, GpuPtr{wb + gamma_off_},
                                num_tokens, out_dim_, norm_eps_)) {
              return false;
            }
          } else {
            if (!builder.launch("k_muse_vis_rmsnorm_f32",
                                static_cast<uint32_t>(num_tokens), 1u, 1u, 256u, 1u, 1u, true, err,
                                GpuPtr{sb + sc_out_off_}, num_tokens, out_dim_, norm_eps_)) {
              return false;
            }
          }
        }
        return true;
      };

      if (detail::biweave_graphs_enabled(enable_graphs_)) {
        auto* g = disc_graphs_.find(num_tokens);
        if (g == nullptr) {
          detail::DiscretePrebakedGraph fresh{};
          detail::DiscreteGpuDriver::GraphBuilder rec(*drv_, fresh);
          if (!rec.begin(err) || !emit_proj(rec) || !rec.finalize(err)) {
            drv_->destroy_graph(fresh);
            return false;
          }
          g = &disc_graphs_.insert(*drv_, num_tokens, std::move(fresh));
        }
        if (!drv_->replay_graph(*g, err)) return false;
      } else {
        detail::DiscreteGpuDriver::EagerBuilder eb(*drv_);
        if (!emit_proj(eb)) return false;
      }

      out_embeds.resize(static_cast<size_t>(num_tokens) * static_cast<size_t>(out_dim_));
      return drv_->copy_d2h(out_embeds.data(), sb + sc_out_off_, sc_slab_, sc_out_off_,
                            out_embeds.size() * sizeof(float), err);
    }
#endif
    err = "BiweaveGpuProjector: unsupported active backend";
    return false;
  }

 private:
  BiweaveGpuBackend active_backend_ = BiweaveGpuBackend::Cpu;
  bool loaded_ = false;
#if defined(ANNUL_HAS_CATALYST_METAL)
  biweave_metal::BiweaveProjectorMetalEngine metal_proj_{};
#endif
#if defined(ANNUL_HAS_CATALYST_CUDA) || defined(ANNUL_HAS_CATALYST_AQL) || defined(ANNUL_HAS_CATALYST_ZE)
  std::unique_ptr<detail::DiscreteGpuDriver> drv_;
  detail::DiscreteGpuAlloc w_slab_{};
  detail::DiscreteGpuAlloc sc_slab_{};
  detail::DiscreteGraphCache<int32_t, 16u> disc_graphs_{};
  std::mutex mu_{};
  int32_t in_dim_ = 0, out_dim_ = 0;
  float norm_eps_ = 1e-5f;
  bool apply_rms_ = true;
  bool has_gamma_ = false;
  bool enable_graphs_ = true;
  uint64_t fc1_w_off_ = 0, fc1_b_off_ = 0, fc2_w_off_ = 0, fc2_b_off_ = 0, gamma_off_ = 0;
  int32_t sc_cap_tok_ = 0;
  size_t sc_in_off_ = 0, sc_mid_off_ = 0, sc_out_off_ = 0;
#endif
};

// ============================================================================
// 2. Unified 4-Silicon Zero-CPU Biweave Vision Trunk Extractor (Qwen4-ViT Q8_0 / BF16)
// ============================================================================

class BiweaveGpuVisionExtractor {
 public:
  BiweaveGpuVisionExtractor() = default;
  ~BiweaveGpuVisionExtractor() { unload(); }

  BiweaveGpuVisionExtractor(const BiweaveGpuVisionExtractor&) = delete;
  BiweaveGpuVisionExtractor& operator=(const BiweaveGpuVisionExtractor&) = delete;

  [[nodiscard]] bool loaded() const noexcept { return loaded_; }
  [[nodiscard]] bool gpu_active() const noexcept {
    return loaded_ && active_backend_ != BiweaveGpuBackend::Cpu;
  }
  [[nodiscard]] BiweaveGpuBackend active_backend() const noexcept { return active_backend_; }
  [[nodiscard]] const char* active_backend_name() const noexcept {
    return biweave_gpu_backend_name(active_backend_);
  }
  [[nodiscard]] const std::string& device_name() const noexcept { return device_name_; }
  [[nodiscard]] const biweave_vision::BiweaveQwen4VisionConfig& config() const noexcept { return cfg_; }

  [[nodiscard]] uint64_t graph_hits() const noexcept {
#if defined(ANNUL_HAS_CATALYST_METAL)
    if (active_backend_ == BiweaveGpuBackend::Metal) return metal_eng_.graph_hits();
#endif
#if defined(ANNUL_HAS_CATALYST_CUDA) || defined(ANNUL_HAS_CATALYST_AQL) || defined(ANNUL_HAS_CATALYST_ZE)
    return disc_graphs_.hits();
#else
    return 0u;
#endif
  }

  [[nodiscard]] uint64_t graph_captures() const noexcept {
#if defined(ANNUL_HAS_CATALYST_METAL)
    if (active_backend_ == BiweaveGpuBackend::Metal) return metal_eng_.graph_captures();
#endif
#if defined(ANNUL_HAS_CATALYST_CUDA) || defined(ANNUL_HAS_CATALYST_AQL) || defined(ANNUL_HAS_CATALYST_ZE)
    return disc_graphs_.captures();
#else
    return 0u;
#endif
  }

  void unload() noexcept {
#if defined(ANNUL_HAS_CATALYST_METAL)
    metal_eng_.unload();
#endif
#if defined(ANNUL_HAS_CATALYST_CUDA) || defined(ANNUL_HAS_CATALYST_AQL) || defined(ANNUL_HAS_CATALYST_ZE)
    disc_graphs_.clear(drv_.get());
    disc_graphs_.reset_stats();
    if (drv_) {
      drv_->free_buf(w_slab_);
      drv_->free_buf(sc_slab_);
      drv_->shutdown();
      drv_.reset();
    }
    disc_layers_.clear();
    sc_cap_s_ = 0;
    sc_cap_cu_ = 0;
    sc_cap_raw_ = 0u;
    sc_cap_tmp_ = 0u;
#endif
    cpu_trunk_ = {};
    loaded_ = false;
    active_backend_ = BiweaveGpuBackend::Cpu;
    device_name_.clear();
  }

  [[nodiscard]] bool load(
      const std::filesystem::path& trunk_path,
      const biweave_vision::BiweaveQwen4VisionConfig& cfg,
      const BiweaveGpuOptions& opts,
      std::string& err) {
    unload();
    BiweaveGpuBackend target = opts.backend;
    if (target == BiweaveGpuBackend::Auto) {
      target = default_compiled_biweave_gpu_backend();
      if (target == BiweaveGpuBackend::Cpu && opts.require_gpu) {
        err = "BiweaveGpuVisionExtractor: --device auto requires a compiled GPU backend "
              "(Metal, CUDA, AQL, or Level-Zero); pass --device cpu to opt into CPU explicitly";
        return false;
      }
    }

    if (target == BiweaveGpuBackend::Metal) {
#if defined(ANNUL_HAS_CATALYST_METAL)
      auto& ctx = biweave_metal::shared_biweave_metal_context();
      std::string m_err;
      if (ctx.init(m_err, opts.module_path) &&
          metal_eng_.load(ctx, trunk_path, m_err, cfg, opts.enable_graphs)) {
        cfg_ = metal_eng_.config();
        active_backend_ = BiweaveGpuBackend::Metal;
        device_name_ = ctx.device_name();
        loaded_ = true;
        return true;
      }
      if (opts.require_gpu) {
        err = "BiweaveGpuVisionExtractor(metal) failed closed: " + m_err;
        return false;
      }
#else
      if (opts.require_gpu) {
        err = "BiweaveGpuVisionExtractor: binary not compiled with ANNUL_HAS_CATALYST_METAL";
        return false;
      }
#endif
    } else if (target == BiweaveGpuBackend::Cuda || target == BiweaveGpuBackend::Aql ||
               target == BiweaveGpuBackend::Ze) {
#if defined(ANNUL_HAS_CATALYST_CUDA) || defined(ANNUL_HAS_CATALYST_AQL) || defined(ANNUL_HAS_CATALYST_ZE)
      std::string d_err;
      if (load_discrete_gpu(target, trunk_path, cfg, opts, d_err)) {
        return true;
      }
      if (opts.require_gpu) {
        err = "BiweaveGpuVisionExtractor(" + std::string(biweave_gpu_backend_name(target)) +
              ") failed closed: " + d_err;
        return false;
      }
#else
      if (opts.require_gpu) {
        err = "BiweaveGpuVisionExtractor: binary not compiled with requested discrete GPU backend";
        return false;
      }
#endif
    }

    if (!biweave_vision::load_biweave_qwen4_trunk_host(trunk_path, cpu_trunk_, err, cfg)) {
      return false;
    }
    cfg_ = cpu_trunk_.cfg;
    active_backend_ = BiweaveGpuBackend::Cpu;
    device_name_ = "CPU";
    loaded_ = true;
    return true;
  }

  [[nodiscard]] bool encode_clip(
      const biweave_vision::PreprocessedBiweaveClip& clip,
      std::vector<float>& out_merged_4608,
      std::string& err,
      int32_t cpu_threads = 0) {
    if (!loaded_) {
      err = "BiweaveGpuVisionExtractor: not loaded";
      return false;
    }
#if defined(ANNUL_HAS_CATALYST_METAL)
    if (active_backend_ == BiweaveGpuBackend::Metal) {
      return metal_eng_.encode_trunk(clip, out_merged_4608, err);
    }
#endif
#if defined(ANNUL_HAS_CATALYST_CUDA) || defined(ANNUL_HAS_CATALYST_AQL) || defined(ANNUL_HAS_CATALYST_ZE)
    if (active_backend_ == BiweaveGpuBackend::Cuda ||
        active_backend_ == BiweaveGpuBackend::Aql ||
        active_backend_ == BiweaveGpuBackend::Ze) {
      if (clip.has_deferred_gpu_rgb()) {
        int32_t n_toks = 0;
        std::span<const gemma4::ImageBuffer> one(&clip.deferred_gpu_rgb, 1u);
        return encode_frames_rgb_discrete_gpu(one, /*single_image=*/true, out_merged_4608,
                                              n_toks, err, clip.deferred_max_pixels,
                                              clip.deferred_min_pixels);
      }
      return encode_clip_discrete_gpu(clip, out_merged_4608, err);
    }
#endif
    if (clip.has_deferred_gpu_rgb()) {
      const auto mat = biweave_vision::materialize_biweave_clip_for_cpu(clip, cfg_);
      biweave_vision::BiweaveQwen4CpuEngine::encode_trunk(cpu_trunk_, mat, out_merged_4608, cpu_threads);
      return true;
    }
    biweave_vision::BiweaveQwen4CpuEngine::encode_trunk(cpu_trunk_, clip, out_merged_4608, cpu_threads);
    return true;
  }

  // Fused Clip + Projector: single-CB Zero-Bounce on Apple Silicon Metal; graph-replayed on CUDA/AQL/ZE.
  [[nodiscard]] bool encode_clip_and_project(
      const biweave_vision::PreprocessedBiweaveClip& clip,
      BiweaveGpuProjector& proj,
      std::vector<float>& out_embeds_f32,
      std::string& err,
      int32_t cpu_threads = 0) {
    if (!loaded_) {
      err = "BiweaveGpuVisionExtractor: not loaded";
      return false;
    }
#if defined(ANNUL_HAS_CATALYST_METAL)
    if (active_backend_ == BiweaveGpuBackend::Metal &&
        proj.active_backend() == BiweaveGpuBackend::Metal) {
      return metal_eng_.encode_trunk_and_project(clip, proj.metal_engine(), out_embeds_f32, err);
    }
#endif
    std::vector<float> merged_4608;
    if (!encode_clip(clip, merged_4608, err, cpu_threads)) return false;
    return proj.forward(merged_4608, clip.num_merged_tokens, out_embeds_f32, err);
  }

  [[nodiscard]] bool encode_image_rgb(
      const gemma4::ImageBuffer& img,
      std::vector<float>& out_merged_4608,
      int32_t& out_num_soft_tokens,
      std::string& err,
      int64_t max_pixels_override = 0,
      int32_t cpu_threads = 0,
      int64_t min_pixels_override = 0) {
    if (!loaded_) {
      err = "BiweaveGpuVisionExtractor: not loaded";
      return false;
    }
#if defined(ANNUL_HAS_CATALYST_METAL)
    if (active_backend_ == BiweaveGpuBackend::Metal) {
      return metal_eng_.encode_image_rgb_gpu(img, out_merged_4608, out_num_soft_tokens,
                                             err, max_pixels_override, min_pixels_override);
    }
#endif
#if defined(ANNUL_HAS_CATALYST_CUDA) || defined(ANNUL_HAS_CATALYST_AQL) || defined(ANNUL_HAS_CATALYST_ZE)
    if (active_backend_ == BiweaveGpuBackend::Cuda ||
        active_backend_ == BiweaveGpuBackend::Aql ||
        active_backend_ == BiweaveGpuBackend::Ze) {
      std::span<const gemma4::ImageBuffer> one(&img, 1u);
      return encode_frames_rgb_discrete_gpu(one, /*single_image=*/true, out_merged_4608,
                                            out_num_soft_tokens, err, max_pixels_override,
                                            min_pixels_override);
    }
#endif
    const auto clip = biweave_vision::preprocess_biweave_image(
        img, cfg_, max_pixels_override, min_pixels_override);
    if (clip.num_merged_tokens <= 0) {
      err = "preprocess_biweave_image returned 0 merged tokens";
      return false;
    }
    out_num_soft_tokens = clip.num_merged_tokens;
    biweave_vision::BiweaveQwen4CpuEngine::encode_trunk(cpu_trunk_, clip, out_merged_4608, cpu_threads);
    return true;
  }

  [[nodiscard]] bool encode_image_rgb_and_project(
      const gemma4::ImageBuffer& img,
      BiweaveGpuProjector& proj,
      std::vector<float>& out_embeds_f32,
      int32_t& out_num_soft_tokens,
      std::string& err,
      int64_t max_pixels_override = 0,
      int32_t cpu_threads = 0,
      int64_t min_pixels_override = 0) {
    if (!loaded_) {
      err = "BiweaveGpuVisionExtractor: not loaded";
      return false;
    }
#if defined(ANNUL_HAS_CATALYST_METAL)
    if (active_backend_ == BiweaveGpuBackend::Metal &&
        proj.active_backend() == BiweaveGpuBackend::Metal) {
      return metal_eng_.encode_image_rgb_and_project(
          img, proj.metal_engine(), out_embeds_f32, out_num_soft_tokens,
          err, max_pixels_override, min_pixels_override);
    }
#endif
    std::vector<float> merged_4608;
    if (!encode_image_rgb(img, merged_4608, out_num_soft_tokens, err,
                          max_pixels_override, cpu_threads, min_pixels_override)) {
      return false;
    }
    return proj.forward(merged_4608, out_num_soft_tokens, out_embeds_f32, err);
  }

  [[nodiscard]] bool encode_video_frames_rgb(
      std::span<const gemma4::ImageBuffer> frames,
      std::vector<float>& out_merged_4608,
      int32_t& out_num_soft_tokens,
      std::string& err,
      int64_t max_pixels_per_frame_override = 0,
      int32_t cpu_threads = 0) {
    if (!loaded_) {
      err = "BiweaveGpuVisionExtractor: not loaded";
      return false;
    }
#if defined(ANNUL_HAS_CATALYST_METAL)
    if (active_backend_ == BiweaveGpuBackend::Metal) {
      return metal_eng_.encode_video_frames_rgb_gpu(frames, out_merged_4608, out_num_soft_tokens,
                                                    err, max_pixels_per_frame_override);
    }
#endif
#if defined(ANNUL_HAS_CATALYST_CUDA) || defined(ANNUL_HAS_CATALYST_AQL) || defined(ANNUL_HAS_CATALYST_ZE)
    if (active_backend_ == BiweaveGpuBackend::Cuda ||
        active_backend_ == BiweaveGpuBackend::Aql ||
        active_backend_ == BiweaveGpuBackend::Ze) {
      const bool single_img = (frames.size() == 1u);
      return encode_frames_rgb_discrete_gpu(frames, single_img, out_merged_4608,
                                            out_num_soft_tokens, err,
                                            max_pixels_per_frame_override, 0);
    }
#endif
    const auto clip = biweave_vision::preprocess_biweave_video_frames(
        frames, cfg_, max_pixels_per_frame_override);
    if (clip.num_merged_tokens <= 0) {
      err = "preprocess_biweave_video_frames returned 0 merged tokens";
      return false;
    }
    out_num_soft_tokens = clip.num_merged_tokens;
    biweave_vision::BiweaveQwen4CpuEngine::encode_trunk(cpu_trunk_, clip, out_merged_4608, cpu_threads);
    return true;
  }

  [[nodiscard]] bool encode_video_frames_rgb_and_project(
      std::span<const gemma4::ImageBuffer> frames,
      BiweaveGpuProjector& proj,
      std::vector<float>& out_embeds_f32,
      int32_t& out_num_soft_tokens,
      std::string& err,
      int64_t max_pixels_per_frame_override = 0,
      int32_t cpu_threads = 0) {
    if (!loaded_) {
      err = "BiweaveGpuVisionExtractor: not loaded";
      return false;
    }
#if defined(ANNUL_HAS_CATALYST_METAL)
    if (active_backend_ == BiweaveGpuBackend::Metal &&
        proj.active_backend() == BiweaveGpuBackend::Metal) {
      return metal_eng_.encode_video_frames_rgb_and_project(
          frames, proj.metal_engine(), out_embeds_f32, out_num_soft_tokens,
          err, max_pixels_per_frame_override);
    }
#endif
    std::vector<float> merged_4608;
    if (!encode_video_frames_rgb(frames, merged_4608, out_num_soft_tokens, err,
                                 max_pixels_per_frame_override, cpu_threads)) {
      return false;
    }
    return proj.forward(merged_4608, out_num_soft_tokens, out_embeds_f32, err);
  }

 private:
#if defined(ANNUL_HAS_CATALYST_CUDA) || defined(ANNUL_HAS_CATALYST_AQL) || defined(ANNUL_HAS_CATALYST_ZE)
  struct DiscVitLayerOffs {
    uint64_t ln1_w = 0, ln1_b = 0;
    uint64_t q_w = 0, q_b = 0;
    uint64_t k_w = 0, k_b = 0;
    uint64_t v_w = 0, v_b = 0;
    uint64_t o_w = 0, o_b = 0;
    uint64_t ln2_w = 0, ln2_b = 0;
    uint64_t fc1_w = 0, fc1_b = 0;
    uint64_t fc2_w = 0, fc2_b = 0;
  };

  struct DiscVitGraphKey {
    int32_t S = 0;
    int32_t n_segs = 0;
    int32_t max_seg = 0;
    [[nodiscard]] bool operator==(const DiscVitGraphKey& o) const noexcept {
      return S == o.S && n_segs == o.n_segs && max_seg == o.max_seg;
    }
  };

  [[nodiscard]] bool load_discrete_gpu(
      BiweaveGpuBackend target,
      const std::filesystem::path& trunk_path,
      const biweave_vision::BiweaveQwen4VisionConfig& cfg,
      const BiweaveGpuOptions& opts,
      std::string& err) {
    biweave_vision::BiweaveQwen4HostTrunk host;
    if (!biweave_vision::load_biweave_qwen4_trunk_host(trunk_path, host, err, cfg)) {
      return false;
    }
    auto drv = std::make_unique<detail::DiscreteGpuDriver>();
    if (!drv->init(target, opts, err)) return false;

    cfg_ = host.cfg;
    is_q8_ = host.is_q8_gguf;
    weights_are_bf16_ = !is_q8_ || detail::biweave_preunpack_bf16_enabled(opts.preunpack_q8_to_bf16);
    enable_graphs_ = opts.enable_graphs;
    f_pad_ = host.is_q8_gguf ? host.intermediate_size_padded : cfg_.intermediate_size;
    const int32_t D = cfg_.hidden_size;
    const int32_t P3 = cfg_.patch_dim_3d();

    detail::DiscreteSlabPacker sp;
    std::vector<uint16_t> tmp_bf16;
    auto add_f32_as_bf16 = [&](std::span<const float> s, uint64_t* off) {
      detail::f32_span_to_bf16_vec(s, tmp_bf16);
      sp.add_span<uint16_t>(tmp_bf16, off);
    };
    auto add_q8_weight = [&](const biweave_q8::Q8MatrixView& qv, uint64_t* off) {
      if (weights_are_bf16_) {
        detail::unpack_q8_0_matrix_to_bf16_exact(qv, tmp_bf16);
        sp.add_span<uint16_t>(tmp_bf16, off);
      } else {
        sp.add_bytes(qv.data, qv.byte_size, off);
      }
    };

    sp.add_bytes(host.patch_embed_3d_w, static_cast<size_t>(D) * P3 * 2u, &pe_w_off_);
    add_f32_as_bf16(host.patch_embed_b_f32, &pe_b_off_);
    sp.add_bytes(host.pos_embed_w, static_cast<size_t>(cfg_.num_position_embeddings) * D * 2u, &pos_w_off_);
    add_f32_as_bf16(host.merger_norm_w_f32, &mn_w_off_);
    add_f32_as_bf16(host.merger_norm_b_f32, &mn_b_off_);

    if (is_q8_) {
      disc_layers_.resize(host.q8_layers.size());
      for (size_t l = 0u; l < host.q8_layers.size(); ++l) {
        const auto& src = host.q8_layers[l];
        auto& dst = disc_layers_[l];
        add_f32_as_bf16(src.norm1_w, &dst.ln1_w);
        add_f32_as_bf16(src.norm1_b, &dst.ln1_b);
        add_q8_weight(src.q_w, &dst.q_w);
        add_f32_as_bf16(src.q_b, &dst.q_b);
        add_q8_weight(src.k_w, &dst.k_w);
        add_f32_as_bf16(src.k_b, &dst.k_b);
        add_q8_weight(src.v_w, &dst.v_w);
        add_f32_as_bf16(src.v_b, &dst.v_b);
        add_q8_weight(src.proj_w, &dst.o_w);
        add_f32_as_bf16(src.proj_b, &dst.o_b);
        add_f32_as_bf16(src.norm2_w, &dst.ln2_w);
        add_f32_as_bf16(src.norm2_b, &dst.ln2_b);
        add_q8_weight(src.fc1_w, &dst.fc1_w);
        std::vector<float> fc1_b_pad(static_cast<size_t>(f_pad_), 0.0f);
        std::memcpy(fc1_b_pad.data(), src.fc1_b.data(), src.fc1_b.size() * sizeof(float));
        add_f32_as_bf16(fc1_b_pad, &dst.fc1_b);
        add_q8_weight(src.fc2_w, &dst.fc2_w);
        add_f32_as_bf16(src.fc2_b, &dst.fc2_b);
      }
    } else {
      disc_layers_.resize(host.layers.size());
      for (size_t l = 0u; l < host.layers.size(); ++l) {
        const auto& src = host.layers[l];
        auto& dst = disc_layers_[l];
        sp.add_bytes(src.norm1_w, static_cast<size_t>(D) * 2u, &dst.ln1_w);
        sp.add_bytes(src.norm1_b, static_cast<size_t>(D) * 2u, &dst.ln1_b);
        sp.add_bytes(src.qkv_w + 0u * static_cast<size_t>(D) * D, static_cast<size_t>(D) * D * 2u, &dst.q_w);
        sp.add_bytes(src.qkv_b + 0u * static_cast<size_t>(D), static_cast<size_t>(D) * 2u, &dst.q_b);
        sp.add_bytes(src.qkv_w + 1u * static_cast<size_t>(D) * D, static_cast<size_t>(D) * D * 2u, &dst.k_w);
        sp.add_bytes(src.qkv_b + 1u * static_cast<size_t>(D), static_cast<size_t>(D) * 2u, &dst.k_b);
        sp.add_bytes(src.qkv_w + 2u * static_cast<size_t>(D) * D, static_cast<size_t>(D) * D * 2u, &dst.v_w);
        sp.add_bytes(src.qkv_b + 2u * static_cast<size_t>(D), static_cast<size_t>(D) * 2u, &dst.v_b);
        sp.add_bytes(src.proj_w, static_cast<size_t>(D) * D * 2u, &dst.o_w);
        sp.add_bytes(src.proj_b, static_cast<size_t>(D) * 2u, &dst.o_b);
        sp.add_bytes(src.norm2_w, static_cast<size_t>(D) * 2u, &dst.ln2_w);
        sp.add_bytes(src.norm2_b, static_cast<size_t>(D) * 2u, &dst.ln2_b);
        sp.add_bytes(src.fc1_w, static_cast<size_t>(f_pad_) * D * 2u, &dst.fc1_w);
        sp.add_bytes(src.fc1_b, static_cast<size_t>(f_pad_) * 2u, &dst.fc1_b);
        sp.add_bytes(src.fc2_w, static_cast<size_t>(D) * f_pad_ * 2u, &dst.fc2_w);
        sp.add_bytes(src.fc2_b, static_cast<size_t>(D) * 2u, &dst.fc2_b);
      }
    }

    if (!sp.commit(*drv, w_slab_, err)) return false;
    drv_ = std::move(drv);
    active_backend_ = target;
    device_name_ = drv_->device_name();
    loaded_ = true;
    return true;
  }

  [[nodiscard]] bool ensure_disc_scratch(
      int32_t S, int32_t cu_len, size_t raw_floats, size_t tmp_floats, std::string& err) {
    if (S <= sc_cap_s_ && cu_len <= sc_cap_cu_ &&
        raw_floats <= sc_cap_raw_ && tmp_floats <= sc_cap_tmp_ && sc_slab_.valid()) {
      return true;
    }
    disc_graphs_.clear(drv_.get());
    const int32_t cap_s = std::max<int32_t>({S, sc_cap_s_, 64});
    const int32_t cap_cu = std::max<int32_t>({cu_len, sc_cap_cu_, 16});
    const size_t cap_raw = std::max<size_t>({raw_floats, sc_cap_raw_, 16u});
    const size_t cap_tmp = std::max<size_t>({tmp_floats, sc_cap_tmp_, 16u});
    const size_t D = static_cast<size_t>(cfg_.hidden_size);
    const size_t F = static_cast<size_t>(f_pad_);

    size_t cur = 0u;
    auto push = [&](size_t bytes) -> size_t {
      const size_t o = cur;
      cur = detail::align256(cur + bytes);
      return o;
    };
    sc_raw_off_ = push(cap_raw * sizeof(float));
    sc_tmp_off_ = push(cap_tmp * sizeof(float));
    sc_pix_bf16_off_ = push(static_cast<size_t>(cap_s) * static_cast<size_t>(cfg_.patch_dim_3d()) * sizeof(uint16_t));
    sc_pos_idx_off_ = push(static_cast<size_t>(cap_s) * 4u * sizeof(int32_t));
    sc_pos_w_off_ = push(static_cast<size_t>(cap_s) * 4u * sizeof(float));
    sc_cos_off_ = push(static_cast<size_t>(cap_s) * static_cast<size_t>(cfg_.head_dim) * sizeof(float));
    sc_sin_off_ = push(static_cast<size_t>(cap_s) * static_cast<size_t>(cfg_.head_dim) * sizeof(float));
    sc_cu_off_ = push(static_cast<size_t>(cap_cu) * sizeof(int32_t));
    sc_h_off_ = push(static_cast<size_t>(cap_s) * D * sizeof(float));
    sc_norm_bf16_off_ = push(static_cast<size_t>(cap_s) * D * sizeof(uint16_t));
    sc_q_off_ = push(static_cast<size_t>(cap_s) * D * sizeof(float));
    sc_k_off_ = push(static_cast<size_t>(cap_s) * D * sizeof(float));
    sc_v_off_ = push(static_cast<size_t>(cap_s) * D * sizeof(float));
    sc_attn_bf16_off_ = push(static_cast<size_t>(cap_s) * D * sizeof(uint16_t));
    sc_mlp_bf16_off_ = push(static_cast<size_t>(cap_s) * F * sizeof(uint16_t));
    sc_merge_bf16_off_ = push(static_cast<size_t>(cap_s) * D * sizeof(uint16_t));
    sc_out_f32_off_ = push(static_cast<size_t>(cap_s) * D * sizeof(float));
    sc_deq_bf16_off_ = (!weights_are_bf16_) ? push(F * D * sizeof(uint16_t)) : 0u;

    if (!drv_->alloc(cur, sc_slab_, err)) return false;
    sc_cap_s_ = cap_s;
    sc_cap_cu_ = cap_cu;
    sc_cap_raw_ = cap_raw;
    sc_cap_tmp_ = cap_tmp;
    return true;
  }

  template <typename Emitter>
  [[nodiscard]] bool emit_disc_vit_dispatches(
      Emitter& builder, int32_t S, int32_t n_segs, int32_t max_seg, std::string& err) {
    using detail::GpuPtr;
    const uint64_t wb = w_slab_.va;
    const uint64_t sb = sc_slab_.va;
    const int32_t D = cfg_.hidden_size;
    const int32_t P3 = cfg_.patch_dim_3d();
    const int32_t F_act = cfg_.intermediate_size;
    const int32_t H = cfg_.num_heads;
    const int32_t HD = cfg_.head_dim;
    const uint32_t wmma_blk = (active_backend_ == BiweaveGpuBackend::Ze) ? 256u : 128u;

    auto wmma = [&](uint64_t x_va, uint64_t w_va, uint64_t b_va,
                    uint64_t out_f32_va, uint64_t out_bf16_va,
                    int32_t M, int32_t N, int32_t K, int32_t add_res, int32_t gelu,
                    bool barrier) -> bool {
      return builder.launch("k_muse_vis_bf16_wmma64",
                            detail::ceil_div_u32(N, 64), detail::ceil_div_u32(M, 64), 1u,
                            wmma_blk, 1u, 1u, barrier, err,
                            GpuPtr{x_va}, GpuPtr{w_va}, GpuPtr{b_va},
                            GpuPtr{out_f32_va}, GpuPtr{out_bf16_va},
                            M, N, K, add_res, gelu);
    };
    auto deq_or_va = [&](uint64_t w_off, int32_t rows, int32_t cols, uint64_t& out_va) -> bool {
      if (weights_are_bf16_) {
        out_va = wb + w_off;
        return true;
      }
      const int32_t n_blocks = rows * (cols >> 5);
      const uint32_t gx = static_cast<uint32_t>(std::min<int32_t>((n_blocks + 7) / 8, 65535));
      if (!builder.launch("k_biweave_dequant_q8_0_to_bf16",
                          std::max<uint32_t>(1u, gx), 1u, 1u, 256u, 1u, 1u, true, err,
                          GpuPtr{wb + w_off}, GpuPtr{sb + sc_deq_bf16_off_}, rows, cols)) {
        return false;
      }
      out_va = sb + sc_deq_bf16_off_;
      return true;
    };

    if (!wmma(sb + sc_pix_bf16_off_, wb + pe_w_off_, wb + pe_b_off_,
              sb + sc_h_off_, 0ull, S, D, P3, 0, 0, true) ||
        !builder.launch("k_biweave_vis_pos_add_f32",
                        static_cast<uint32_t>(S), 1u, 1u, 256u, 1u, 1u, true, err,
                        GpuPtr{sb + sc_h_off_}, GpuPtr{wb + pos_w_off_},
                        GpuPtr{sb + sc_pos_idx_off_}, GpuPtr{sb + sc_pos_w_off_}, S, D)) {
      return false;
    }

    const int32_t attn_tile = (active_backend_ == BiweaveGpuBackend::Cuda) ? 64 : 4;
    const uint32_t attn_gx = detail::ceil_div_u32(max_seg, attn_tile);
    const float attn_scale = 1.0f / std::sqrt(static_cast<float>(HD));
    const bool kv_nobar = weights_are_bf16_;

    for (const auto& ly : disc_layers_) {
      if (!builder.launch("k_muse_vis_layernorm_bf16",
                          static_cast<uint32_t>(S), 1u, 1u, 256u, 1u, 1u, true, err,
                          GpuPtr{sb + sc_h_off_}, GpuPtr{wb + ly.ln1_w}, GpuPtr{wb + ly.ln1_b},
                          GpuPtr{sb + sc_norm_bf16_off_}, S, D, cfg_.layer_norm_eps)) {
        return false;
      }
      uint64_t w_va = 0ull;
      if (!deq_or_va(ly.q_w, D, D, w_va) ||
          !wmma(sb + sc_norm_bf16_off_, w_va, wb + ly.q_b, sb + sc_q_off_, 0ull, S, D, D, 0, 0, true) ||
          !deq_or_va(ly.k_w, D, D, w_va) ||
          !wmma(sb + sc_norm_bf16_off_, w_va, wb + ly.k_b, sb + sc_k_off_, 0ull, S, D, D, 0, 0, !kv_nobar) ||
          !deq_or_va(ly.v_w, D, D, w_va) ||
          !wmma(sb + sc_norm_bf16_off_, w_va, wb + ly.v_b, sb + sc_v_off_, 0ull, S, D, D, 0, 0, !kv_nobar)) {
        return false;
      }
      if (!builder.launch("k_muse_vis_rope2d_f32",
                          static_cast<uint32_t>(S), static_cast<uint32_t>(H), 1u, 64u, 1u, 1u, true, err,
                          GpuPtr{sb + sc_q_off_}, GpuPtr{sb + sc_k_off_},
                          GpuPtr{sb + sc_cos_off_}, GpuPtr{sb + sc_sin_off_}, S, H, HD) ||
          !builder.launch("k_muse_vis_attn_f32",
                          attn_gx, static_cast<uint32_t>(H), static_cast<uint32_t>(n_segs),
                          128u, 1u, 1u, true, err,
                          GpuPtr{sb + sc_q_off_}, GpuPtr{sb + sc_k_off_}, GpuPtr{sb + sc_v_off_},
                          GpuPtr{sb + sc_cu_off_}, GpuPtr{sb + sc_attn_bf16_off_},
                          H, HD, n_segs, attn_scale)) {
        return false;
      }
      if (!deq_or_va(ly.o_w, D, D, w_va) ||
          !wmma(sb + sc_attn_bf16_off_, w_va, wb + ly.o_b, sb + sc_h_off_, 0ull, S, D, D, 1, 0, true) ||
          !builder.launch("k_muse_vis_layernorm_bf16",
                          static_cast<uint32_t>(S), 1u, 1u, 256u, 1u, 1u, true, err,
                          GpuPtr{sb + sc_h_off_}, GpuPtr{wb + ly.ln2_w}, GpuPtr{wb + ly.ln2_b},
                          GpuPtr{sb + sc_norm_bf16_off_}, S, D, cfg_.layer_norm_eps) ||
          !deq_or_va(ly.fc1_w, f_pad_, D, w_va) ||
          !wmma(sb + sc_norm_bf16_off_, w_va, wb + ly.fc1_b, 0ull, sb + sc_mlp_bf16_off_,
                S, f_pad_, D, 0, 2, true)) {
        return false;
      }
      if (is_q8_ && F_act < f_pad_) {
        if (!builder.launch("k_biweave_zero_tail_bf16_f32",
                            static_cast<uint32_t>(S), 1u, 1u, 64u, 1u, 1u, true, err,
                            GpuPtr{0ull}, GpuPtr{sb + sc_mlp_bf16_off_}, S, f_pad_, F_act)) {
          return false;
        }
      }
      if (!deq_or_va(ly.fc2_w, D, f_pad_, w_va) ||
          !wmma(sb + sc_mlp_bf16_off_, w_va, wb + ly.fc2_b, sb + sc_h_off_, 0ull, S, D, f_pad_, 1, 0, true)) {
        return false;
      }
    }

    const int32_t total_elems = S * D;
    return builder.launch("k_biweave_vis_merge_norm_bf16",
                          static_cast<uint32_t>(S), 1u, 1u, 256u, 1u, 1u, true, err,
                          GpuPtr{sb + sc_h_off_}, GpuPtr{wb + mn_w_off_}, GpuPtr{wb + mn_b_off_},
                          GpuPtr{sb + sc_merge_bf16_off_}, S, D, cfg_.layer_norm_eps) &&
           builder.launch("k_biweave_bf16_to_f32",
                          detail::ceil_div_u32(total_elems, 256), 1u, 1u, 256u, 1u, 1u, true, err,
                          GpuPtr{sb + sc_merge_bf16_off_}, GpuPtr{sb + sc_out_f32_off_}, total_elems);
  }

  [[nodiscard]] bool run_disc_vit_from_pix_bf16(
      int32_t S,
      const biweave_vision::BiweaveVisionSchedule& sched,
      std::vector<float>& out_merged_4608,
      std::string& err) {
    const uint64_t sb = sc_slab_.va;
    const int32_t D = cfg_.hidden_size;
    if (!drv_->copy_h2d(sb + sc_pos_idx_off_, sc_slab_, sc_pos_idx_off_,
                        sched.pos_idx.data(), sched.pos_idx.size() * sizeof(int32_t), err) ||
        !drv_->copy_h2d(sb + sc_pos_w_off_, sc_slab_, sc_pos_w_off_,
                        sched.pos_w.data(), sched.pos_w.size() * sizeof(float), err) ||
        !drv_->copy_h2d(sb + sc_cos_off_, sc_slab_, sc_cos_off_,
                        sched.rope_cos.data(), sched.rope_cos.size() * sizeof(float), err) ||
        !drv_->copy_h2d(sb + sc_sin_off_, sc_slab_, sc_sin_off_,
                        sched.rope_sin.data(), sched.rope_sin.size() * sizeof(float), err) ||
        !drv_->copy_h2d(sb + sc_cu_off_, sc_slab_, sc_cu_off_,
                        sched.cu_seqlens.data(), sched.cu_seqlens.size() * sizeof(int32_t), err)) {
      return false;
    }

    const int32_t n_segs = static_cast<int32_t>(sched.cu_seqlens.size()) - 1;
    int32_t max_seg = 0;
    for (int32_t si = 0; si < n_segs; ++si) {
      max_seg = std::max(max_seg, sched.cu_seqlens[static_cast<size_t>(si + 1)] -
                                      sched.cu_seqlens[static_cast<size_t>(si)]);
    }

    if (detail::biweave_graphs_enabled(enable_graphs_)) {
      const DiscVitGraphKey gk{S, n_segs, max_seg};
      auto* g = disc_graphs_.find(gk);
      if (g == nullptr) {
        detail::DiscretePrebakedGraph fresh{};
        detail::DiscreteGpuDriver::GraphBuilder rec(*drv_, fresh);
        if (!rec.begin(err) ||
            !emit_disc_vit_dispatches(rec, S, n_segs, max_seg, err) ||
            !rec.finalize(err)) {
          drv_->destroy_graph(fresh);
          return false;
        }
        g = &disc_graphs_.insert(*drv_, gk, std::move(fresh));
      }
      if (!drv_->replay_graph(*g, err)) return false;
    } else {
      detail::DiscreteGpuDriver::EagerBuilder eb(*drv_);
      if (!emit_disc_vit_dispatches(eb, S, n_segs, max_seg, err)) return false;
    }

    const int32_t total_elems = S * D;
    out_merged_4608.resize(static_cast<size_t>(total_elems));
    return drv_->copy_d2h(out_merged_4608.data(), sb + sc_out_f32_off_, sc_slab_, sc_out_f32_off_,
                          static_cast<size_t>(total_elems) * sizeof(float), err);
  }

  [[nodiscard]] bool encode_clip_discrete_gpu(
      const biweave_vision::PreprocessedBiweaveClip& clip,
      std::vector<float>& out_merged_4608,
      std::string& err) {
    std::lock_guard<std::mutex> lk(mu_);
    const int32_t S = clip.num_patches;
    if (S <= 0) {
      err = "BiweaveGpuVisionExtractor: clip has zero patches";
      return false;
    }
    const auto sched =
        biweave_vision::build_biweave_vision_schedule(clip.grid_t, clip.grid_h, clip.grid_w, cfg_);
    const int32_t P2 = cfg_.patch_dim_2d();
    const int32_t P3 = cfg_.patch_dim_3d();
    const size_t src_elems = static_cast<size_t>(S) * static_cast<size_t>(P3);
    if (!ensure_disc_scratch(S, static_cast<int32_t>(sched.cu_seqlens.size()), src_elems, 16u, err)) {
      return false;
    }
    std::vector<float> p3_f32;
    const float* src_p = nullptr;
    if (clip.is_single_image_fast_path && clip.patches_3d_f32.empty()) {
      p3_f32.resize(src_elems);
      const int32_t plane = cfg_.patch_size * cfg_.patch_size;
      for (int32_t s = 0; s < S; ++s) {
        const float* in_r = clip.patches_2d_f32.data() + static_cast<size_t>(s) * P2;
        float* out_r = p3_f32.data() + static_cast<size_t>(s) * P3;
        for (int32_t c = 0; c < 3; ++c) {
          std::memcpy(out_r + c * 2 * plane, in_r + c * plane, static_cast<size_t>(plane) * sizeof(float));
          std::memcpy(out_r + (c * 2 + 1) * plane, in_r + c * plane, static_cast<size_t>(plane) * sizeof(float));
        }
      }
      src_p = p3_f32.data();
    } else {
      src_p = clip.patches_3d_f32.data();
    }
    const uint64_t sb = sc_slab_.va;
    if (!drv_->copy_h2d(sb + sc_raw_off_, sc_slab_, sc_raw_off_,
                        src_p, src_elems * sizeof(float), err) ||
        !drv_->launch("k_biweave_f32_to_bf16",
                      detail::ceil_div_u32(static_cast<int32_t>(src_elems), 256), 1u, 1u,
                      256u, 1u, 1u, err,
                      detail::GpuPtr{sb + sc_raw_off_}, detail::GpuPtr{sb + sc_pix_bf16_off_},
                      static_cast<int32_t>(src_elems))) {
      return false;
    }
    return run_disc_vit_from_pix_bf16(S, sched, out_merged_4608, err);
  }

  [[nodiscard]] bool encode_frames_rgb_discrete_gpu(
      std::span<const gemma4::ImageBuffer> frames,
      bool single_image,
      std::vector<float>& out_merged_4608,
      int32_t& out_num_soft_tokens,
      std::string& err,
      int64_t max_pixels_override,
      int64_t min_pixels_override) {
    using detail::GpuPtr;
    std::lock_guard<std::mutex> lk(mu_);
    if (frames.empty() || frames[0].width == 0u || frames[0].height == 0u) {
      err = "BiweaveGpuVisionExtractor: invalid empty RGB input";
      return false;
    }
    const uint32_t src_w = frames[0].width;
    const uint32_t src_h = frames[0].height;
    for (const auto& f : frames) {
      if (f.width != src_w || f.height != src_h ||
          f.rgb_f32.size() != static_cast<size_t>(src_w) * src_h * 3u) {
        err = "BiweaveGpuVisionExtractor: mismatched RGB frame dimensions";
        return false;
      }
    }

    const int64_t default_min_px = single_image ? cfg_.image_min_pixels : cfg_.video_min_pixels;
    const int64_t min_px = (min_pixels_override > 0) ? min_pixels_override : default_min_px;
    const int64_t default_max_px =
        single_image
            ? cfg_.image_max_pixels
            : std::max<int64_t>(min_px, cfg_.video_max_pixels /
                                            std::max<int32_t>(1, static_cast<int32_t>(frames.size())));
    const int64_t max_px = (max_pixels_override > 0) ? max_pixels_override : default_max_px;
    const auto [target_h, target_w] =
        biweave_vision::smart_resize_qwen4(static_cast<int32_t>(src_h), static_cast<int32_t>(src_w),
                                           cfg_.spatial_unit_px(), min_px, max_px);

    const int32_t grid_t = single_image ? 1 : static_cast<int32_t>((frames.size() + 1u) / 2u);
    const int32_t grid_h = target_h / cfg_.patch_size;
    const int32_t grid_w = target_w / cfg_.patch_size;
    const int32_t S = grid_t * grid_h * grid_w;
    out_num_soft_tokens = S / cfg_.merge_area();

    const auto sched = biweave_vision::build_biweave_vision_schedule(grid_t, grid_h, grid_w, cfg_);
    const size_t n_upload = single_image ? 1u : frames.size();
    const size_t raw_floats = n_upload * static_cast<size_t>(src_w) * src_h * 3u;
    const size_t tmp_floats = (single_image ? 1u : 2u) * static_cast<size_t>(src_h) * target_w * 3u;
    if (!ensure_disc_scratch(S, static_cast<int32_t>(sched.cu_seqlens.size()), raw_floats, tmp_floats, err)) {
      return false;
    }

    const uint64_t sb = sc_slab_.va;
    const size_t one_src_bytes = static_cast<size_t>(src_w) * src_h * 3u * sizeof(float);
    for (size_t fi = 0u; fi < n_upload; ++fi) {
      if (!drv_->copy_h2d(sb + sc_raw_off_ + fi * one_src_bytes, sc_slab_,
                          sc_raw_off_ + fi * one_src_bytes,
                          frames[fi].rgb_f32.data(), one_src_bytes, err)) {
        return false;
      }
    }

    const uint32_t gx_h = detail::ceil_div_u32(target_w, 16);
    const uint32_t gy_h = detail::ceil_div_u32(static_cast<int32_t>(src_h), 16);
    const uint32_t gx_v = detail::ceil_div_u32(target_w, 16);
    const uint32_t gy_v = detail::ceil_div_u32(target_h, 16);
    const size_t one_tmp_bytes = static_cast<size_t>(src_h) * target_w * 3u * sizeof(float);
    const float inv_s0 = 1.0f / cfg_.image_std[0];
    const float inv_s1 = 1.0f / cfg_.image_std[1];
    const float inv_s2 = 1.0f / cfg_.image_std[2];

    for (int32_t t = 0; t < grid_t; ++t) {
      const size_t f0_idx = single_image ? 0u : static_cast<size_t>(t * 2);
      const size_t f1_idx = single_image ? 0u : std::min<size_t>(f0_idx + 1u, frames.size() - 1u);
      const uint64_t src0_va = sb + sc_raw_off_ + f0_idx * one_src_bytes;
      const uint64_t tmp0_va = sb + sc_tmp_off_;
      if (!drv_->launch("k_biweave_resize_bicubic_h_f32",
                        gx_h, gy_h, 1u, 16u, 16u, 1u, err,
                        GpuPtr{src0_va}, GpuPtr{tmp0_va},
                        static_cast<int32_t>(src_w), static_cast<int32_t>(src_h), target_w, int32_t{1})) {
        return false;
      }
      uint64_t tmp1_va = 0ull;
      if (!single_image) {
        if (f1_idx != f0_idx) {
          const uint64_t src1_va = sb + sc_raw_off_ + f1_idx * one_src_bytes;
          tmp1_va = sb + sc_tmp_off_ + one_tmp_bytes;
          if (!drv_->launch("k_biweave_resize_bicubic_h_f32",
                            gx_h, gy_h, 1u, 16u, 16u, 1u, err,
                            GpuPtr{src1_va}, GpuPtr{tmp1_va},
                            static_cast<int32_t>(src_w), static_cast<int32_t>(src_h), target_w, int32_t{1})) {
            return false;
          }
        } else {
          tmp1_va = tmp0_va;
        }
      }
      if (!drv_->launch("k_biweave_resize_v_patchify",
                        gx_v, gy_v, 1u, 16u, 16u, 1u, err,
                        GpuPtr{tmp0_va}, GpuPtr{tmp1_va},
                        GpuPtr{0ull}, GpuPtr{0ull}, GpuPtr{sb + sc_pix_bf16_off_},
                        static_cast<int32_t>(src_h), target_w, target_h, t,
                        cfg_.patch_size, cfg_.spatial_merge_size, int32_t{1},
                        cfg_.image_mean[0], cfg_.image_mean[1], cfg_.image_mean[2],
                        inv_s0, inv_s1, inv_s2)) {
        return false;
      }
    }

    return run_disc_vit_from_pix_bf16(S, sched, out_merged_4608, err);
  }
#endif

  biweave_vision::BiweaveQwen4VisionConfig cfg_{};
  BiweaveGpuBackend active_backend_ = BiweaveGpuBackend::Cpu;
  std::string device_name_{};
  bool loaded_ = false;
  biweave_vision::BiweaveQwen4HostTrunk cpu_trunk_{};

#if defined(ANNUL_HAS_CATALYST_METAL)
  biweave_metal::BiweaveQwen4MetalQ8Engine metal_eng_{};
#endif
#if defined(ANNUL_HAS_CATALYST_CUDA) || defined(ANNUL_HAS_CATALYST_AQL) || defined(ANNUL_HAS_CATALYST_ZE)
  std::unique_ptr<detail::DiscreteGpuDriver> drv_;
  detail::DiscreteGpuAlloc w_slab_{};
  detail::DiscreteGpuAlloc sc_slab_{};
  detail::DiscreteGraphCache<DiscVitGraphKey, 16u> disc_graphs_{};
  std::mutex mu_{};
  bool is_q8_ = true;
  bool weights_are_bf16_ = true;
  bool enable_graphs_ = true;
  int32_t f_pad_ = 0;
  uint64_t pe_w_off_ = 0, pe_b_off_ = 0, pos_w_off_ = 0, mn_w_off_ = 0, mn_b_off_ = 0;
  std::vector<DiscVitLayerOffs> disc_layers_;
  int32_t sc_cap_s_ = 0, sc_cap_cu_ = 0;
  size_t sc_cap_raw_ = 0u, sc_cap_tmp_ = 0u;
  size_t sc_raw_off_ = 0, sc_tmp_off_ = 0, sc_pix_bf16_off_ = 0;
  size_t sc_pos_idx_off_ = 0, sc_pos_w_off_ = 0, sc_cos_off_ = 0, sc_sin_off_ = 0, sc_cu_off_ = 0;
  size_t sc_h_off_ = 0, sc_norm_bf16_off_ = 0, sc_q_off_ = 0, sc_k_off_ = 0, sc_v_off_ = 0;
  size_t sc_attn_bf16_off_ = 0, sc_mlp_bf16_off_ = 0, sc_merge_bf16_off_ = 0, sc_out_f32_off_ = 0;
  size_t sc_deq_bf16_off_ = 0;
#endif
};

// ============================================================================
// 3. Unified 4-Silicon Zero-CPU Biweave Audio Trunk Extractor (Qwen3-ASR AuT Q8_0)
// ============================================================================

class BiweaveGpuAudioExtractor {
 public:
  BiweaveGpuAudioExtractor() = default;
  ~BiweaveGpuAudioExtractor() { unload(); }

  BiweaveGpuAudioExtractor(const BiweaveGpuAudioExtractor&) = delete;
  BiweaveGpuAudioExtractor& operator=(const BiweaveGpuAudioExtractor&) = delete;

  [[nodiscard]] bool loaded() const noexcept { return loaded_; }
  [[nodiscard]] bool gpu_active() const noexcept {
    return loaded_ && active_backend_ != BiweaveGpuBackend::Cpu;
  }
  [[nodiscard]] BiweaveGpuBackend active_backend() const noexcept { return active_backend_; }
  [[nodiscard]] const char* active_backend_name() const noexcept {
    return biweave_gpu_backend_name(active_backend_);
  }
  [[nodiscard]] const std::string& device_name() const noexcept { return device_name_; }
  [[nodiscard]] const biweave_audio::BiweaveQwen3AudioConfig& config() const noexcept { return cfg_; }

  [[nodiscard]] uint64_t graph_hits() const noexcept {
#if defined(ANNUL_HAS_CATALYST_METAL)
    if (active_backend_ == BiweaveGpuBackend::Metal) return metal_eng_.graph_hits();
#endif
#if defined(ANNUL_HAS_CATALYST_CUDA) || defined(ANNUL_HAS_CATALYST_AQL) || defined(ANNUL_HAS_CATALYST_ZE)
    return disc_graphs_.hits();
#else
    return 0u;
#endif
  }

  [[nodiscard]] uint64_t graph_captures() const noexcept {
#if defined(ANNUL_HAS_CATALYST_METAL)
    if (active_backend_ == BiweaveGpuBackend::Metal) return metal_eng_.graph_captures();
#endif
#if defined(ANNUL_HAS_CATALYST_CUDA) || defined(ANNUL_HAS_CATALYST_AQL) || defined(ANNUL_HAS_CATALYST_ZE)
    return disc_graphs_.captures();
#else
    return 0u;
#endif
  }

  void unload() noexcept {
#if defined(ANNUL_HAS_CATALYST_METAL)
    metal_eng_.unload();
#endif
#if defined(ANNUL_HAS_CATALYST_CUDA) || defined(ANNUL_HAS_CATALYST_AQL) || defined(ANNUL_HAS_CATALYST_ZE)
    disc_graphs_.clear(drv_.get());
    disc_graphs_.reset_stats();
    if (drv_) {
      drv_->free_buf(w_slab_);
      drv_->free_buf(sc_slab_);
      drv_->shutdown();
      drv_.reset();
    }
    disc_layers_.clear();
    cap_pcm_ = 0u;
    cap_mel_ = 0;
    cap_b_ = 0;
    cap_t0_ = 0;
    cap_n_ = 0;
    cap_cu_ = 0;
#endif
    cpu_trunk_ = {};
    loaded_ = false;
    active_backend_ = BiweaveGpuBackend::Cpu;
    device_name_.clear();
  }

  [[nodiscard]] bool load(
      const std::filesystem::path& trunk_path,
      const biweave_audio::BiweaveQwen3AudioConfig& cfg,
      const BiweaveGpuOptions& opts,
      std::string& err) {
    unload();
    BiweaveGpuBackend target = opts.backend;
    if (target == BiweaveGpuBackend::Auto) {
      target = default_compiled_biweave_gpu_backend();
      if (target == BiweaveGpuBackend::Cpu && opts.require_gpu) {
        err = "BiweaveGpuAudioExtractor: --device auto requires a compiled GPU backend "
              "(Metal, CUDA, AQL, or Level-Zero); pass --device cpu to opt into CPU explicitly";
        return false;
      }
    }

    if (target == BiweaveGpuBackend::Metal) {
#if defined(ANNUL_HAS_CATALYST_METAL)
      auto& ctx = biweave_metal::shared_biweave_metal_context();
      std::string m_err;
      if (ctx.init(m_err, opts.module_path) &&
          metal_eng_.load(ctx, trunk_path, m_err, cfg, opts.enable_graphs)) {
        cfg_ = metal_eng_.config();
        active_backend_ = BiweaveGpuBackend::Metal;
        device_name_ = ctx.device_name();
        loaded_ = true;
        return true;
      }
      if (opts.require_gpu) {
        err = "BiweaveGpuAudioExtractor(metal) failed closed: " + m_err;
        return false;
      }
#else
      if (opts.require_gpu) {
        err = "BiweaveGpuAudioExtractor: binary not compiled with ANNUL_HAS_CATALYST_METAL";
        return false;
      }
#endif
    } else if (target == BiweaveGpuBackend::Cuda || target == BiweaveGpuBackend::Aql ||
               target == BiweaveGpuBackend::Ze) {
#if defined(ANNUL_HAS_CATALYST_CUDA) || defined(ANNUL_HAS_CATALYST_AQL) || defined(ANNUL_HAS_CATALYST_ZE)
      std::string d_err;
      if (load_discrete_gpu(target, trunk_path, cfg, opts, d_err)) {
        return true;
      }
      if (opts.require_gpu) {
        err = "BiweaveGpuAudioExtractor(" + std::string(biweave_gpu_backend_name(target)) +
              ") failed closed: " + d_err;
        return false;
      }
#else
      if (opts.require_gpu) {
        err = "BiweaveGpuAudioExtractor: binary not compiled with requested discrete GPU backend";
        return false;
      }
#endif
    }

    if (!biweave_audio::load_biweave_qwen3_audio_cpu_model(trunk_path, cpu_trunk_, err, cfg)) {
      return false;
    }
    cfg_ = cpu_trunk_.cfg;
    active_backend_ = BiweaveGpuBackend::Cpu;
    device_name_ = "CPU";
    loaded_ = true;
    return true;
  }

  [[nodiscard]] bool encode_pcm_16khz(
      std::span<const float> pcm_16khz,
      std::vector<float>& out_tokens_1024,
      int32_t& out_num_tokens,
      std::string& err,
      int32_t cpu_threads = 0) {
    if (!loaded_) {
      err = "BiweaveGpuAudioExtractor: not loaded";
      return false;
    }
    if (pcm_16khz.empty()) {
      out_tokens_1024.clear();
      out_num_tokens = 0;
      return true;
    }
#if defined(ANNUL_HAS_CATALYST_METAL)
    if (active_backend_ == BiweaveGpuBackend::Metal) {
      return metal_eng_.forward_pcm_16khz_gpu(pcm_16khz, out_tokens_1024, out_num_tokens, err);
    }
#endif
#if defined(ANNUL_HAS_CATALYST_CUDA) || defined(ANNUL_HAS_CATALYST_AQL) || defined(ANNUL_HAS_CATALYST_ZE)
    if (active_backend_ == BiweaveGpuBackend::Cuda ||
        active_backend_ == BiweaveGpuBackend::Aql ||
        active_backend_ == BiweaveGpuBackend::Ze) {
      return encode_pcm_discrete_gpu(pcm_16khz, out_tokens_1024, out_num_tokens, err);
    }
#endif
    (void)cpu_threads;
    const auto mel = biweave_audio::compute_whisper_log_mel_128(pcm_16khz, cfg_);
    return biweave_audio::biweave_qwen3_audio_forward_cpu(
        cpu_trunk_, mel.data, mel.num_frames, out_tokens_1024, out_num_tokens, err);
  }

  [[nodiscard]] bool encode_pcm_16khz_and_project(
      std::span<const float> pcm_16khz,
      BiweaveGpuProjector& proj,
      std::vector<float>& out_embeds_f32,
      int32_t& out_num_tokens,
      std::string& err,
      int32_t cpu_threads = 0) {
    if (!loaded_) {
      err = "BiweaveGpuAudioExtractor: not loaded";
      return false;
    }
    if (pcm_16khz.empty()) {
      out_embeds_f32.clear();
      out_num_tokens = 0;
      return true;
    }
#if defined(ANNUL_HAS_CATALYST_METAL)
    if (active_backend_ == BiweaveGpuBackend::Metal &&
        proj.active_backend() == BiweaveGpuBackend::Metal) {
      return metal_eng_.forward_pcm_16khz_and_project(
          pcm_16khz, proj.metal_engine(), out_embeds_f32, out_num_tokens, err);
    }
#endif
    std::vector<float> trunk_1024;
    if (!encode_pcm_16khz(pcm_16khz, trunk_1024, out_num_tokens, err, cpu_threads)) {
      return false;
    }
    return proj.forward(trunk_1024, out_num_tokens, out_embeds_f32, err);
  }

 private:
#if defined(ANNUL_HAS_CATALYST_CUDA) || defined(ANNUL_HAS_CATALYST_AQL) || defined(ANNUL_HAS_CATALYST_ZE)
  struct DiscAutLayerOffs {
    uint64_t ln1_w = 0, ln1_b = 0;
    uint64_t q_w = 0, q_b = 0;
    uint64_t k_w = 0, k_b = 0;
    uint64_t v_w = 0, v_b = 0;
    uint64_t o_w = 0, o_b = 0;
    uint64_t ln2_w = 0, ln2_b = 0;
    uint64_t fc1_w = 0, fc1_b = 0;
    uint64_t fc2_w = 0, fc2_b = 0;
  };

  struct DiscAutGraphKey {
    int32_t n_samples = 0;
    int32_t mel_frames = 0;
    int32_t B = 0;
    int32_t T0 = 0;
    int32_t N = 0;
    int32_t n_segs = 0;
    int32_t max_seg = 0;
    [[nodiscard]] bool operator==(const DiscAutGraphKey& o) const noexcept {
      return n_samples == o.n_samples && mel_frames == o.mel_frames &&
             B == o.B && T0 == o.T0 && N == o.N &&
             n_segs == o.n_segs && max_seg == o.max_seg;
    }
  };

  [[nodiscard]] bool load_discrete_gpu(
      BiweaveGpuBackend target,
      const std::filesystem::path& trunk_path,
      const biweave_audio::BiweaveQwen3AudioConfig& cfg,
      const BiweaveGpuOptions& opts,
      std::string& err) {
    const std::filesystem::path resolved = biweave_audio::resolve_biweave_audio_trunk_path(trunk_path);
    if (resolved.empty() || !biweave_q8::is_gguf_file(resolved)) {
      err = "BiweaveGpuAudioExtractor: Q8_0 GGUF trunk required for GPU execution ('" +
            trunk_path.string() + "')";
      return false;
    }
    biweave_audio::BiweaveQwen3AudioCpuModel host;
    if (!biweave_audio::load_biweave_qwen3_audio_cpu_gguf(resolved, host, err, cfg)) {
      return false;
    }
    auto drv = std::make_unique<detail::DiscreteGpuDriver>();
    if (!drv->init(target, opts, err)) return false;

    cfg_ = host.cfg;
    enable_graphs_ = opts.enable_graphs;
    const auto stft_tabs = biweave_audio::build_whisper_stft_tables_f32(cfg_);
    detail::DiscreteSlabPacker sp;
    sp.add_span<float>(host.conv1_w, &conv1_w_off_);
    sp.add_span<float>(host.conv1_b, &conv1_b_off_);
    sp.add_span<float>(host.conv2_w, &conv2_w_off_);
    sp.add_span<float>(host.conv2_b, &conv2_b_off_);
    sp.add_span<float>(host.conv3_w, &conv3_w_off_);
    sp.add_span<float>(host.conv3_b, &conv3_b_off_);
    sp.add_bytes(host.conv_out_q8.data, host.conv_out_q8.byte_size, &conv_out_w_off_);
    sp.add_span<float>(host.ln_post_w, &ln_post_w_off_);
    sp.add_span<float>(host.ln_post_b, &ln_post_b_off_);
    sp.add_span<float>(host.pos_embed_table, &pos_tab_off_);
    sp.add_span<float>(stft_tabs.w_cos, &stft_cos_off_);
    sp.add_span<float>(stft_tabs.w_sin, &stft_sin_off_);
    sp.add_span<float>(stft_tabs.mel_filters, &stft_mel_off_);

    disc_layers_.resize(host.q8_layers.size());
    for (size_t l = 0u; l < host.q8_layers.size(); ++l) {
      const auto& src = host.q8_layers[l];
      auto& dst = disc_layers_[l];
      sp.add_span<float>(src.ln1_w, &dst.ln1_w);
      sp.add_span<float>(src.ln1_b, &dst.ln1_b);
      sp.add_bytes(src.q_w.data, src.q_w.byte_size, &dst.q_w);
      sp.add_span<float>(src.q_b, &dst.q_b);
      sp.add_bytes(src.k_w.data, src.k_w.byte_size, &dst.k_w);
      sp.add_span<float>(src.k_b, &dst.k_b);
      sp.add_bytes(src.v_w.data, src.v_w.byte_size, &dst.v_w);
      sp.add_span<float>(src.v_b, &dst.v_b);
      sp.add_bytes(src.o_w.data, src.o_w.byte_size, &dst.o_w);
      sp.add_span<float>(src.o_b, &dst.o_b);
      sp.add_span<float>(src.ln2_w, &dst.ln2_w);
      sp.add_span<float>(src.ln2_b, &dst.ln2_b);
      sp.add_bytes(src.fc1_w.data, src.fc1_w.byte_size, &dst.fc1_w);
      sp.add_span<float>(src.fc1_b, &dst.fc1_b);
      sp.add_bytes(src.fc2_w.data, src.fc2_w.byte_size, &dst.fc2_w);
      sp.add_span<float>(src.fc2_b, &dst.fc2_b);
    }

    if (!sp.commit(*drv, w_slab_, err)) return false;
    drv_ = std::move(drv);
    active_backend_ = target;
    device_name_ = drv_->device_name();
    loaded_ = true;
    return true;
  }

  [[nodiscard]] bool ensure_disc_aut_scratch(
      size_t req_pcm, int32_t req_mel, int32_t req_b, int32_t req_t0,
      int32_t req_n, int32_t req_cu, std::string& err) {
    if (req_pcm <= cap_pcm_ && req_mel <= cap_mel_ && req_b <= cap_b_ &&
        req_t0 <= cap_t0_ && req_n <= cap_n_ && req_cu <= cap_cu_ &&
        sc_slab_.valid()) {
      return true;
    }
    disc_graphs_.clear(drv_.get());

    const size_t n_pcm = std::max<size_t>({req_pcm, cap_pcm_, 128000u});
    const int32_t n_mel = std::max<int32_t>({req_mel, cap_mel_, 800});
    const int32_t n_b = std::max<int32_t>({req_b, cap_b_, 8});
    const int32_t n_t0 = std::max<int32_t>({req_t0, cap_t0_, 100});
    const int32_t n_tok = std::max<int32_t>({req_n, cap_n_, 128});
    const int32_t n_cu = std::max<int32_t>({req_cu, cap_cu_, 16});

    const int32_t F0 = cfg_.num_mel_bins;
    const int32_t C = cfg_.downsample_hidden_size;
    const int32_t F1 = biweave_audio::BiweaveQwen3AudioConfig::conv2d_stride2_len(F0);
    const int32_t T1 = biweave_audio::BiweaveQwen3AudioConfig::conv2d_stride2_len(n_t0);
    const int32_t F2 = biweave_audio::BiweaveQwen3AudioConfig::conv2d_stride2_len(F1);
    const int32_t T2 = biweave_audio::BiweaveQwen3AudioConfig::conv2d_stride2_len(T1);
    const int32_t F3 = biweave_audio::BiweaveQwen3AudioConfig::conv2d_stride2_len(F2);
    const int32_t T3 = biweave_audio::BiweaveQwen3AudioConfig::conv2d_stride2_len(T2);
    const int32_t CF = C * F3;
    const int32_t D = cfg_.d_model;
    const int32_t FFN = cfg_.encoder_ffn_dim;

    size_t cur = 0u;
    auto push = [&](size_t bytes) -> size_t {
      const size_t o = cur;
      cur = detail::align256(cur + bytes);
      return o;
    };
    sc_pcm_off_ = push(n_pcm * sizeof(float));
    sc_mel_off_ = push(static_cast<size_t>(F0) * n_mel * sizeof(float));
    sc_fmax_off_ = push(static_cast<size_t>(n_mel) * sizeof(float));
    sc_cstarts_off_ = push(static_cast<size_t>(n_b) * sizeof(int32_t));
    sc_clens_off_ = push(static_cast<size_t>(n_b) * sizeof(int32_t));
    sc_x0_off_ = push(static_cast<size_t>(n_b) * F0 * n_t0 * sizeof(float));
    const size_t col_max = std::max<size_t>({
        static_cast<size_t>(n_b) * F1 * T1 * 9u,
        static_cast<size_t>(n_b) * F2 * T2 * C * 9u,
        static_cast<size_t>(n_b) * F3 * T3 * C * 9u,
    });
    sc_col_off_ = push(col_max * sizeof(float));
    sc_nhwc_off_ = push(static_cast<size_t>(n_b) * F1 * T1 * C * sizeof(float));
    sc_nchw_off_ = push(static_cast<size_t>(n_b) * F1 * T1 * C * sizeof(float));
    sc_flat_off_ = push(static_cast<size_t>(n_tok) * CF * sizeof(float));
    sc_hidden_off_ = push(static_cast<size_t>(n_tok) * D * sizeof(float));
    sc_norm_off_ = push(static_cast<size_t>(n_tok) * D * sizeof(float));
    sc_q_off_ = push(static_cast<size_t>(n_tok) * D * sizeof(float));
    sc_k_off_ = push(static_cast<size_t>(n_tok) * D * sizeof(float));
    sc_v_off_ = push(static_cast<size_t>(n_tok) * D * sizeof(float));
    sc_ctx_off_ = push(static_cast<size_t>(n_tok) * D * sizeof(float));
    sc_ffn_off_ = push(static_cast<size_t>(n_tok) * FFN * sizeof(float));
    sc_out_off_ = push(static_cast<size_t>(n_tok) * D * sizeof(float));
    sc_tchunk_off_ = push(static_cast<size_t>(n_tok) * sizeof(int32_t));
    sc_tt_off_ = push(static_cast<size_t>(n_tok) * sizeof(int32_t));
    sc_cu_off_ = push(static_cast<size_t>(n_cu) * sizeof(int32_t));

    if (!drv_->alloc(cur, sc_slab_, err)) return false;
    cap_pcm_ = n_pcm;
    cap_mel_ = n_mel;
    cap_b_ = n_b;
    cap_t0_ = n_t0;
    cap_n_ = n_tok;
    cap_cu_ = n_cu;
    return true;
  }

  template <typename Emitter>
  [[nodiscard]] bool emit_disc_aut_dispatches(
      Emitter& builder,
      int32_t n_samples,
      int32_t mel_frames,
      int32_t B,
      int32_t T0,
      int32_t N,
      int32_t n_segs,
      int32_t max_seg,
      std::string& err) {
    using detail::GpuPtr;
    const int32_t F0 = cfg_.num_mel_bins;
    const int32_t C = cfg_.downsample_hidden_size;
    const int32_t F1 = biweave_audio::BiweaveQwen3AudioConfig::conv2d_stride2_len(F0);
    const int32_t T1 = biweave_audio::BiweaveQwen3AudioConfig::conv2d_stride2_len(T0);
    const int32_t F2 = biweave_audio::BiweaveQwen3AudioConfig::conv2d_stride2_len(F1);
    const int32_t T2 = biweave_audio::BiweaveQwen3AudioConfig::conv2d_stride2_len(T1);
    const int32_t F3 = biweave_audio::BiweaveQwen3AudioConfig::conv2d_stride2_len(F2);
    const int32_t T3 = biweave_audio::BiweaveQwen3AudioConfig::conv2d_stride2_len(T2);
    const int32_t CF = C * F3;
    const int32_t D = cfg_.d_model;
    const int32_t FFN = cfg_.encoder_ffn_dim;
    const int32_t H = cfg_.encoder_attention_heads;
    const int32_t HD = cfg_.head_dim();
    const uint64_t wb = w_slab_.va;
    const uint64_t sb = sc_slab_.va;

    if (!builder.launch("k_biweave_whisper_stft_mel_f32",
                        static_cast<uint32_t>(mel_frames), 1u, 1u, 256u, 1u, 1u, true, err,
                        GpuPtr{sb + sc_pcm_off_}, GpuPtr{wb + stft_cos_off_},
                        GpuPtr{wb + stft_sin_off_}, GpuPtr{wb + stft_mel_off_},
                        GpuPtr{sb + sc_mel_off_}, GpuPtr{sb + sc_fmax_off_}, n_samples, mel_frames, F0) ||
        !builder.launch("k_biweave_whisper_logmel_norm_f32",
                        detail::ceil_div_u32(F0 * mel_frames, 256), 1u, 1u, 256u, 1u, 1u, true, err,
                        GpuPtr{sb + sc_mel_off_}, GpuPtr{sb + sc_fmax_off_}, mel_frames, F0) ||
        !builder.launch("k_biweave_pack_mel_chunks_f32",
                        detail::ceil_div_u32(T0, 64), static_cast<uint32_t>(F0),
                        static_cast<uint32_t>(B), 64u, 1u, 1u, true, err,
                        GpuPtr{sb + sc_mel_off_}, GpuPtr{sb + sc_cstarts_off_}, GpuPtr{sb + sc_clens_off_},
                        GpuPtr{sb + sc_x0_off_}, B, F0, T0, mel_frames)) {
      return false;
    }

    auto run_conv = [&](uint64_t src_va, uint64_t w_off, uint64_t b_off,
                        uint64_t dst_nhwc_va, uint64_t dst_nchw_va,
                        int32_t c_in, int32_t c_out, int32_t h_in, int32_t w_in,
                        int32_t h_out, int32_t w_out, bool to_nchw) -> bool {
      const int32_t M_hw = B * h_out * w_out;
      const int32_t K_col = c_in * 9;
      if (!builder.launch("k_biweave_im2col_k3_s2_p1_f32",
                          detail::ceil_div_u32(K_col, 128), static_cast<uint32_t>(M_hw), 1u,
                          128u, 1u, 1u, true, err,
                          GpuPtr{src_va}, GpuPtr{sb + sc_col_off_}, B, c_in, h_in, w_in, h_out, w_out) ||
          !builder.launch("k_biweave_f32_gemm_tiled",
                          detail::ceil_div_u32(c_out, 64), detail::ceil_div_u32(M_hw, 64), 1u,
                          256u, 1u, 1u, true, err,
                          GpuPtr{sb + sc_col_off_}, GpuPtr{wb + w_off}, GpuPtr{wb + b_off},
                          GpuPtr{dst_nhwc_va}, M_hw, c_out, K_col, int32_t{0}, int32_t{1})) {
        return false;
      }
      if (to_nchw) {
        if (!builder.launch("k_biweave_nhwc_to_nchw_f32",
                            detail::ceil_div_u32(c_out, 256), static_cast<uint32_t>(M_hw), 1u,
                            256u, 1u, 1u, true, err,
                            GpuPtr{dst_nhwc_va}, GpuPtr{dst_nchw_va}, B, h_out * w_out, c_out)) {
          return false;
        }
      }
      return true;
    };

    if (!run_conv(sb + sc_x0_off_, conv1_w_off_, conv1_b_off_, sb + sc_nhwc_off_, sb + sc_nchw_off_,
                  1, C, F0, T0, F1, T1, true) ||
        !run_conv(sb + sc_nchw_off_, conv2_w_off_, conv2_b_off_, sb + sc_nhwc_off_, sb + sc_nchw_off_,
                  C, C, F1, T1, F2, T2, true) ||
        !run_conv(sb + sc_nchw_off_, conv3_w_off_, conv3_b_off_, sb + sc_nhwc_off_, 0ull,
                  C, C, F2, T2, F3, T3, false)) {
      return false;
    }

    auto q8_gemm = [&](uint64_t x_va, uint64_t w_off, uint64_t b_off, bool has_b,
                       uint64_t out_va, int32_t M, int32_t N_cols, int32_t K_cols,
                       int32_t add_res, int32_t gelu, bool barrier) -> bool {
      return builder.launch("k_biweave_q8_0_gemm_f32",
                            detail::ceil_div_u32(N_cols, 64), detail::ceil_div_u32(M, 64), 1u,
                            256u, 1u, 1u, barrier, err,
                            GpuPtr{x_va}, GpuPtr{0ull}, GpuPtr{wb + w_off},
                            GpuPtr{has_b ? (wb + b_off) : 0ull}, GpuPtr{0ull},
                            GpuPtr{out_va}, GpuPtr{0ull},
                            M, N_cols, K_cols, add_res, gelu, int32_t{0}, int32_t{0});
    };

    if (!builder.launch("k_biweave_aut_unpad_f32",
                        detail::ceil_div_u32(CF, 256), static_cast<uint32_t>(N), 1u, 256u, 1u, 1u, true, err,
                        GpuPtr{sb + sc_nhwc_off_}, GpuPtr{sb + sc_tchunk_off_}, GpuPtr{sb + sc_tt_off_},
                        GpuPtr{sb + sc_flat_off_}, N, F3, T3, C) ||
        !q8_gemm(sb + sc_flat_off_, conv_out_w_off_, 0ull, false, sb + sc_hidden_off_, N, D, CF, 0, 0, true) ||
        !builder.launch("k_biweave_aut_add_pos_f32",
                        detail::ceil_div_u32(D, 256), static_cast<uint32_t>(N), 1u, 256u, 1u, 1u, true, err,
                        GpuPtr{sb + sc_hidden_off_}, GpuPtr{wb + pos_tab_off_}, GpuPtr{sb + sc_tt_off_}, N, D)) {
      return false;
    }

    const uint32_t attn_gx = detail::ceil_div_u32(max_seg, 4);
    const float attn_scale = 1.0f / std::sqrt(static_cast<float>(HD));

    for (const auto& ly : disc_layers_) {
      if (!builder.launch("k_biweave_layernorm_f32",
                          static_cast<uint32_t>(N), 1u, 1u, 256u, 1u, 1u, true, err,
                          GpuPtr{sb + sc_hidden_off_}, GpuPtr{wb + ly.ln1_w}, GpuPtr{wb + ly.ln1_b},
                          GpuPtr{sb + sc_norm_off_}, N, D, cfg_.layer_norm_eps) ||
          !q8_gemm(sb + sc_norm_off_, ly.q_w, ly.q_b, true, sb + sc_q_off_, N, D, D, 0, 0, true) ||
          !q8_gemm(sb + sc_norm_off_, ly.k_w, ly.k_b, true, sb + sc_k_off_, N, D, D, 0, 0, false) ||
          !q8_gemm(sb + sc_norm_off_, ly.v_w, ly.v_b, true, sb + sc_v_off_, N, D, D, 0, 0, false) ||
          !builder.launch("k_biweave_aut_attn_f32",
                          attn_gx, static_cast<uint32_t>(H), static_cast<uint32_t>(n_segs),
                          128u, 1u, 1u, true, err,
                          GpuPtr{sb + sc_q_off_}, GpuPtr{sb + sc_k_off_}, GpuPtr{sb + sc_v_off_},
                          GpuPtr{sb + sc_cu_off_}, GpuPtr{sb + sc_ctx_off_}, H, HD, n_segs, attn_scale) ||
          !q8_gemm(sb + sc_ctx_off_, ly.o_w, ly.o_b, true, sb + sc_hidden_off_, N, D, D, 1, 0, true) ||
          !builder.launch("k_biweave_layernorm_f32",
                          static_cast<uint32_t>(N), 1u, 1u, 256u, 1u, 1u, true, err,
                          GpuPtr{sb + sc_hidden_off_}, GpuPtr{wb + ly.ln2_w}, GpuPtr{wb + ly.ln2_b},
                          GpuPtr{sb + sc_norm_off_}, N, D, cfg_.layer_norm_eps) ||
          !q8_gemm(sb + sc_norm_off_, ly.fc1_w, ly.fc1_b, true, sb + sc_ffn_off_, N, FFN, D, 0, 1, true) ||
          !q8_gemm(sb + sc_ffn_off_, ly.fc2_w, ly.fc2_b, true, sb + sc_hidden_off_, N, D, FFN, 1, 0, true)) {
        return false;
      }
    }

    return builder.launch("k_biweave_layernorm_f32",
                          static_cast<uint32_t>(N), 1u, 1u, 256u, 1u, 1u, true, err,
                          GpuPtr{sb + sc_hidden_off_}, GpuPtr{wb + ln_post_w_off_},
                          GpuPtr{wb + ln_post_b_off_}, GpuPtr{sb + sc_out_off_},
                          N, D, cfg_.layer_norm_eps);
  }

  [[nodiscard]] bool encode_pcm_discrete_gpu(
      std::span<const float> pcm_16khz,
      std::vector<float>& out_tokens_1024,
      int32_t& out_num_tokens,
      std::string& err) {
    std::lock_guard<std::mutex> lk(mu_);
    const int32_t pad = cfg_.n_fft / 2;
    const int32_t n_samples = static_cast<int32_t>(pcm_16khz.size());
    const int32_t mel_frames =
        std::max<int32_t>(1, (n_samples + 2 * pad - cfg_.n_fft) / cfg_.hop_length);
    const auto plan = biweave_audio::build_biweave_audio_chunk_plan(mel_frames, cfg_);

    const int32_t B = plan.num_chunks;
    const int32_t T0 = plan.max_chunk_mel;
    const int32_t N = plan.total_out_tokens;
    const int32_t D = cfg_.d_model;

    if (!ensure_disc_aut_scratch(pcm_16khz.size(), mel_frames, B, T0, N,
                                 static_cast<int32_t>(plan.cu_seqlens.size()), err)) {
      return false;
    }

    std::vector<int32_t> cstarts(static_cast<size_t>(B));
    std::vector<int32_t> tok_chunk(static_cast<size_t>(N));
    std::vector<int32_t> tok_t(static_cast<size_t>(N));
    int32_t cur_mel = 0;
    int32_t row = 0;
    for (int32_t b = 0; b < B; ++b) {
      cstarts[static_cast<size_t>(b)] = cur_mel;
      cur_mel += plan.chunk_mel_lens[static_cast<size_t>(b)];
      const int32_t vt = plan.chunk_out_lens[static_cast<size_t>(b)];
      for (int32_t t = 0; t < vt; ++t) {
        tok_chunk[static_cast<size_t>(row)] = b;
        tok_t[static_cast<size_t>(row)] = t;
        ++row;
      }
    }

    const uint64_t sb = sc_slab_.va;
    if (!drv_->copy_h2d(sb + sc_pcm_off_, sc_slab_, sc_pcm_off_,
                        pcm_16khz.data(), pcm_16khz.size() * sizeof(float), err) ||
        !drv_->copy_h2d(sb + sc_cstarts_off_, sc_slab_, sc_cstarts_off_,
                        cstarts.data(), cstarts.size() * sizeof(int32_t), err) ||
        !drv_->copy_h2d(sb + sc_clens_off_, sc_slab_, sc_clens_off_,
                        plan.chunk_mel_lens.data(), plan.chunk_mel_lens.size() * sizeof(int32_t), err) ||
        !drv_->copy_h2d(sb + sc_tchunk_off_, sc_slab_, sc_tchunk_off_,
                        tok_chunk.data(), tok_chunk.size() * sizeof(int32_t), err) ||
        !drv_->copy_h2d(sb + sc_tt_off_, sc_slab_, sc_tt_off_,
                        tok_t.data(), tok_t.size() * sizeof(int32_t), err) ||
        !drv_->copy_h2d(sb + sc_cu_off_, sc_slab_, sc_cu_off_,
                        plan.cu_seqlens.data(), plan.cu_seqlens.size() * sizeof(int32_t), err)) {
      return false;
    }

    const int32_t n_segs = static_cast<int32_t>(plan.cu_seqlens.size()) - 1;
    int32_t max_seg = 0;
    for (int32_t si = 0; si < n_segs; ++si) {
      max_seg = std::max(max_seg, plan.cu_seqlens[static_cast<size_t>(si + 1)] -
                                      plan.cu_seqlens[static_cast<size_t>(si)]);
    }

    if (detail::biweave_graphs_enabled(enable_graphs_)) {
      const DiscAutGraphKey gk{n_samples, mel_frames, B, T0, N, n_segs, max_seg};
      auto* g = disc_graphs_.find(gk);
      if (g == nullptr) {
        detail::DiscretePrebakedGraph fresh{};
        detail::DiscreteGpuDriver::GraphBuilder rec(*drv_, fresh);
        if (!rec.begin(err) ||
            !emit_disc_aut_dispatches(rec, n_samples, mel_frames, B, T0, N, n_segs, max_seg, err) ||
            !rec.finalize(err)) {
          drv_->destroy_graph(fresh);
          return false;
        }
        g = &disc_graphs_.insert(*drv_, gk, std::move(fresh));
      }
      if (!drv_->replay_graph(*g, err)) return false;
    } else {
      detail::DiscreteGpuDriver::EagerBuilder eb(*drv_);
      if (!emit_disc_aut_dispatches(eb, n_samples, mel_frames, B, T0, N, n_segs, max_seg, err)) {
        return false;
      }
    }

    out_num_tokens = N;
    out_tokens_1024.resize(static_cast<size_t>(N) * static_cast<size_t>(D));
    return drv_->copy_d2h(out_tokens_1024.data(), sb + sc_out_off_, sc_slab_, sc_out_off_,
                          out_tokens_1024.size() * sizeof(float), err);
  }
#endif

  biweave_audio::BiweaveQwen3AudioConfig cfg_{};
  BiweaveGpuBackend active_backend_ = BiweaveGpuBackend::Cpu;
  std::string device_name_{};
  bool loaded_ = false;
  biweave_audio::BiweaveQwen3AudioCpuModel cpu_trunk_{};

#if defined(ANNUL_HAS_CATALYST_METAL)
  biweave_metal::BiweaveQwen3AudioMetalQ8Engine metal_eng_{};
#endif
#if defined(ANNUL_HAS_CATALYST_CUDA) || defined(ANNUL_HAS_CATALYST_AQL) || defined(ANNUL_HAS_CATALYST_ZE)
  std::unique_ptr<detail::DiscreteGpuDriver> drv_;
  detail::DiscreteGpuAlloc w_slab_{};
  detail::DiscreteGpuAlloc sc_slab_{};
  detail::DiscreteGraphCache<DiscAutGraphKey, 16u> disc_graphs_{};
  std::mutex mu_{};
  bool enable_graphs_ = true;
  size_t cap_pcm_ = 0u;
  int32_t cap_mel_ = 0, cap_b_ = 0, cap_t0_ = 0, cap_n_ = 0, cap_cu_ = 0;
  size_t sc_pcm_off_ = 0, sc_mel_off_ = 0, sc_fmax_off_ = 0;
  size_t sc_cstarts_off_ = 0, sc_clens_off_ = 0, sc_x0_off_ = 0;
  size_t sc_col_off_ = 0, sc_nhwc_off_ = 0, sc_nchw_off_ = 0;
  size_t sc_flat_off_ = 0, sc_hidden_off_ = 0, sc_norm_off_ = 0;
  size_t sc_q_off_ = 0, sc_k_off_ = 0, sc_v_off_ = 0, sc_ctx_off_ = 0;
  size_t sc_ffn_off_ = 0, sc_out_off_ = 0;
  size_t sc_tchunk_off_ = 0, sc_tt_off_ = 0, sc_cu_off_ = 0;
  uint64_t conv1_w_off_ = 0, conv1_b_off_ = 0;
  uint64_t conv2_w_off_ = 0, conv2_b_off_ = 0;
  uint64_t conv3_w_off_ = 0, conv3_b_off_ = 0;
  uint64_t conv_out_w_off_ = 0;
  uint64_t ln_post_w_off_ = 0, ln_post_b_off_ = 0, pos_tab_off_ = 0;
  uint64_t stft_cos_off_ = 0, stft_sin_off_ = 0, stft_mel_off_ = 0;
  std::vector<DiscAutLayerOffs> disc_layers_;
#endif
};

// ============================================================================
// 4. Unified GPU-Accelerated AST 527-Class AudioSet Tagger Sidecar
//    Uses exact 64-bit Kaldi mel filterbank extraction + Metal Q8_0 PrebakedMetalSequence
//    DeiT-B execution when available, with seamless CPU fallback for F32 safetensors.
// ============================================================================

class BiweaveGpuAstTagger {
 public:
  BiweaveGpuAstTagger() = default;
  ~BiweaveGpuAstTagger() { unload(); }

  BiweaveGpuAstTagger(const BiweaveGpuAstTagger&) = delete;
  BiweaveGpuAstTagger& operator=(const BiweaveGpuAstTagger&) = delete;

  [[nodiscard]] bool loaded() const noexcept { return cpu_tagger_.loaded(); }
  [[nodiscard]] bool is_ced() const noexcept { return cpu_tagger_.is_ced(); }
  [[nodiscard]] const std::string& model_name() const noexcept { return cpu_tagger_.model_name(); }
  [[nodiscard]] std::string weights_sha256_prefix(size_t n = 16u) const {
    return cpu_tagger_.weights_sha256_prefix(n);
  }
  [[nodiscard]] const ast::AstConfig& config() const noexcept { return cpu_tagger_.config(); }
  [[nodiscard]] bool gpu_active() const noexcept {
#if defined(ANNUL_HAS_CATALYST_METAL)
    return metal_ast_ != nullptr && metal_ast_->loaded();
#else
    return false;
#endif
  }
  [[nodiscard]] uint64_t graph_hits() const noexcept {
#if defined(ANNUL_HAS_CATALYST_METAL)
    return metal_ast_ != nullptr ? metal_ast_->graph_hits() : 0u;
#else
    return 0u;
#endif
  }
  [[nodiscard]] uint64_t graph_captures() const noexcept {
#if defined(ANNUL_HAS_CATALYST_METAL)
    return metal_ast_ != nullptr ? metal_ast_->graph_captures() : 0u;
#else
    return 0u;
#endif
  }
  [[nodiscard]] const ast::AstAudioTagger& cpu_tagger() const noexcept { return cpu_tagger_; }

  void unload() noexcept {
#if defined(ANNUL_HAS_CATALYST_METAL)
    if (metal_ast_) {
      metal_ast_->unload();
      metal_ast_.reset();
    }
#endif
    cpu_tagger_ = ast::AstAudioTagger{};
  }

  [[nodiscard]] bool load(
      const std::filesystem::path& model_dir,
      std::string& err,
      const BiweaveGpuOptions& opts = []() {
        BiweaveGpuOptions o{};
        o.backend = BiweaveGpuBackend::Auto;
        o.require_gpu = false;
        return o;
      }()) {
    unload();
    if (!cpu_tagger_.load(model_dir.string(), err)) return false;

#if defined(ANNUL_HAS_CATALYST_METAL)
    if (!cpu_tagger_.is_ced() && cpu_tagger_.is_q8_gguf() &&
        (opts.backend == BiweaveGpuBackend::Auto || opts.backend == BiweaveGpuBackend::Metal)) {
      auto& ctx = biweave_metal::shared_biweave_metal_context();
      std::string m_err;
      auto cand = std::make_unique<biweave_metal::BiweaveAstMetalQ8Engine>();
      if (ctx.init(m_err, opts.module_path) &&
          cand->load(ctx, model_dir, m_err, opts.enable_graphs)) {
        metal_ast_ = std::move(cand);
      } else if (opts.require_gpu) {
        err = "BiweaveGpuAstTagger(metal) failed closed: " + m_err;
        return false;
      }
    }
#else
    (void)opts;
#endif
    return true;
  }

  [[nodiscard]] bool tag_waveform(
      std::span<const float> mono_wave,
      uint32_t sample_rate,
      ast::AstTagResult& out,
      std::string& err,
      const ast::AstTagOptions& opts = ast::AstTagOptions{}) const {
#if defined(ANNUL_HAS_CATALYST_METAL)
    if (metal_ast_ != nullptr && metal_ast_->loaded()) {
      return tag_waveform_metal_gpu(mono_wave, sample_rate, out, err, opts);
    }
#endif
    return cpu_tagger_.tag_waveform(mono_wave, sample_rate, out, err, opts);
  }

 private:
#if defined(ANNUL_HAS_CATALYST_METAL)
  [[nodiscard]] bool forward_slice_metal_gpu(
      std::span<const float> mono_16k,
      std::vector<float>& out_probs,
      std::string& err) const {
    std::vector<float> fbank;
    cpu_tagger_.extract_features(mono_16k, fbank);
    std::vector<float> logits;
    if (!metal_ast_->forward_features(fbank, logits, err)) return false;
    out_probs.resize(logits.size());
    for (size_t i = 0u; i < logits.size(); ++i) {
      out_probs[i] = ast::detail::sigmoid_f32(logits[i]);
    }
    return true;
  }

  [[nodiscard]] bool tag_waveform_metal_gpu(
      std::span<const float> mono_wave,
      uint32_t sample_rate,
      ast::AstTagResult& out,
      std::string& err,
      const ast::AstTagOptions& opts) const {
    out = ast::AstTagResult{};
    if (!cpu_tagger_.loaded() || metal_ast_ == nullptr || !metal_ast_->loaded()) {
      err = "BiweaveGpuAstTagger is not loaded";
      return false;
    }
    if (mono_wave.empty() || sample_rate == 0u) {
      err = "BiweaveGpuAstTagger: empty waveform or zero sample_rate";
      return false;
    }
    const auto& cfg = cpu_tagger_.config();
    const std::vector<float> wave = kps::keel::gemma4::detail::resample_lanczos3(
        mono_wave, sample_rate, static_cast<uint32_t>(cfg.sampling_rate));
    const float sr_f = static_cast<float>(cfg.sampling_rate);
    const float dur_sec = static_cast<float>(wave.size()) / sr_f;
    const float total_rms = ast::detail::compute_rms(wave);
    out.duration_sec = dur_sec;
    out.rms = total_rms;
    out.overall.start_sec = 0.0f;
    out.overall.end_sec = dur_sec;
    out.overall.rms = total_rms;

    if (total_rms < opts.silence_rms_threshold) {
      out.formatted = ast::AstAudioTagger::format_result(out);
      return true;
    }

    const size_t max_win_samples =
        static_cast<size_t>(cfg.max_length - 1) *
            static_cast<size_t>((cfg.sampling_rate * 10) / 1000) +
        static_cast<size_t>((cfg.sampling_rate * 25) / 1000);
    std::vector<float> overall_probs(static_cast<size_t>(cfg.num_labels), 0.0f);
    if (wave.size() <= max_win_samples) {
      if (!forward_slice_metal_gpu(wave, overall_probs, err)) return false;
    } else {
      std::vector<float> probs_a, probs_b;
      if (!forward_slice_metal_gpu(std::span<const float>(wave.data(), max_win_samples),
                                   probs_a, err)) {
        return false;
      }
      const size_t tail_off = wave.size() - max_win_samples;
      if (!forward_slice_metal_gpu(std::span<const float>(wave.data() + tail_off, max_win_samples),
                                   probs_b, err)) {
        return false;
      }
      for (size_t i = 0u; i < overall_probs.size(); ++i) {
        overall_probs[i] = std::max(probs_a[i], probs_b[i]);
      }
    }
    out.overall.tags = cpu_tagger_.select_top_tags(overall_probs, opts);

    if (opts.segment_seconds > 0.0f && dur_sec > opts.multi_segment_min_seconds) {
      const size_t seg_samples = std::max<size_t>(
          1u, static_cast<size_t>(std::llround(opts.segment_seconds * sr_f)));
      size_t off = 0u;
      while (off < wave.size()) {
        size_t end = std::min(wave.size(), off + seg_samples);
        if (wave.size() - end > 0u &&
            wave.size() - end < static_cast<size_t>(cfg.sampling_rate)) {
          end = wave.size();
        }
        const std::span<const float> slice(wave.data() + off, end - off);
        ast::AstSegmentTags seg;
        seg.start_sec = static_cast<float>(off) / sr_f;
        seg.end_sec = static_cast<float>(end) / sr_f;
        seg.rms = ast::detail::compute_rms(slice);
        if (seg.rms >= opts.silence_rms_threshold) {
          std::vector<float> seg_probs;
          if (!forward_slice_metal_gpu(slice, seg_probs, err)) return false;
          seg.tags = cpu_tagger_.select_top_tags(seg_probs, opts);
        }
        out.segments.push_back(std::move(seg));
        off = end;
      }
    }
    out.formatted = ast::AstAudioTagger::format_result(out);
    return true;
  }
#endif

  ast::AstAudioTagger cpu_tagger_{};
#if defined(ANNUL_HAS_CATALYST_METAL)
  mutable std::unique_ptr<biweave_metal::BiweaveAstMetalQ8Engine> metal_ast_{};
#endif
};

}  // namespace kps::keel::biweave_gpu
