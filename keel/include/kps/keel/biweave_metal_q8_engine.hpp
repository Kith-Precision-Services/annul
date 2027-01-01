// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// Clean-room Apache-2.0 Native Apple Silicon Metal GPU Engine for Biweave Lean Q8_0.
//
// Executes all 3 Biweave Lean specialist encoders directly on Apple Silicon Metal GPU
// using zero-copy UMA shared slabs, hardware simdgroup_matrix Q8_0/F32 GEMM, fused
// bias/GELU/residual epilogues, exact two-pass LayerNorm, 2D axial RoPE, and tiled
// online-softmax segmented FlashAttention SDPA:
//   - BiweaveQwen4MetalQ8Engine  (Qwen4-35B-A3B ViT, 27L, H=1152, K_pad=4352, split QKV)
//   - BiweaveQwen3AudioMetalQ8Engine (Qwen3-ASR-1.7B AuT, 3x Conv2d + 24L, strict 393-tensor trunk)
//   - BiweaveAstMetalQ8Engine    (Audio Spectrogram Transformer, 12L DeiT-B, 527 classes)

#pragma once

#include "kps/keel/ast_audio_tagger.hpp"
#include "kps/keel/biweave_q8_gguf.hpp"
#include "kps/keel/biweave_qwen3_audio_engine.hpp"
#include "kps/keel/biweave_qwen4_vision_engine.hpp"
#include "kps/keel/catalyst_metal_runtime.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <span>
#include <sstream>
#include <string>
#include <vector>

namespace kps::keel::biweave_metal {

namespace cm = kps::keel::catalyst_metal;

// Epilogue bitmask matching metal_biweave_q8.metal.
inline constexpr uint32_t kEpilogueNone = 0u;
inline constexpr uint32_t kEpilogueBias = 1u;
inline constexpr uint32_t kEpilogueGeluTanh = 2u;
inline constexpr uint32_t kEpilogueGeluErf = 4u;
inline constexpr uint32_t kEpilogueResidualAdd = 8u;

// ============================================================================
// 1. Shared Metal Context, Kernel Registry, UMA Slab Builder & Transformer Core
// ============================================================================

struct BiweaveMetalKernels {
  const cm::MetalKernelInfo* q8_gemm = nullptr;
  const cm::MetalKernelInfo* f32_gemm = nullptr;
  const cm::MetalKernelInfo* layernorm = nullptr;
  const cm::MetalKernelInfo* bf16_linear = nullptr;
  const cm::MetalKernelInfo* add_pos_bilinear = nullptr;
  const cm::MetalKernelInfo* rope_2d = nullptr;
  const cm::MetalKernelInfo* sdpa_seg = nullptr;
  const cm::MetalKernelInfo* im2col = nullptr;
  const cm::MetalKernelInfo* nhwc_to_nchw = nullptr;
  const cm::MetalKernelInfo* aut_unpad = nullptr;
  const cm::MetalKernelInfo* aut_add_pos = nullptr;
  const cm::MetalKernelInfo* ast_embed = nullptr;
  const cm::MetalKernelInfo* ast_pool = nullptr;
};

class BiweaveMetalContext {
 public:
  BiweaveMetalContext() = default;
  BiweaveMetalContext(const BiweaveMetalContext&) = delete;
  BiweaveMetalContext& operator=(const BiweaveMetalContext&) = delete;

  [[nodiscard]] bool init(std::string& err, const std::string& shader_dir_override = "") {
    if (ready_) return true;
    if (!dev_.init(0, err)) return false;

    const std::filesystem::path dir = locate_shader_dir(shader_dir_override);
    if (dir.empty()) {
      err = "BiweaveMetalContext: unable to locate keel/src/metal shader directory";
      return false;
    }

    std::string common_src;
    std::string bw_src;
    if (!read_file_text(dir / "metal_common.metal", common_src, err) ||
        !read_file_text(dir / "metal_biweave_q8.metal", bw_src, err)) {
      return false;
    }
    std::string combined;
    combined.reserve(common_src.size() + bw_src.size() + 64u);
    combined.append(common_src);
    combined.append("\n// --- module: metal_biweave_q8.metal ---\n");
    combined.append(bw_src);

    if (!mod_.load_from_source(dev_, combined, "metal_biweave_q8.metal", err)) {
      return false;
    }
    if (!mod_.resolve("k_metal_bw_q8_gemm_wmma", k_.q8_gemm, err) ||
        !mod_.resolve("k_metal_bw_f32_gemm_wmma", k_.f32_gemm, err) ||
        !mod_.resolve("k_metal_bw_layernorm_f32", k_.layernorm, err) ||
        !mod_.resolve("k_metal_bw_bf16_linear_f32", k_.bf16_linear, err) ||
        !mod_.resolve("k_metal_bw_add_pos_embed_bilinear_bf16", k_.add_pos_bilinear, err) ||
        !mod_.resolve("k_metal_bw_rope_2d_f32", k_.rope_2d, err) ||
        !mod_.resolve("k_metal_bw_sdpa_segmented_f32", k_.sdpa_seg, err) ||
        !mod_.resolve("k_metal_bw_im2col_k3_s2_p1_f32", k_.im2col, err) ||
        !mod_.resolve("k_metal_bw_nhwc_to_nchw_f32", k_.nhwc_to_nchw, err) ||
        !mod_.resolve("k_metal_bw_aut_unpad_f32", k_.aut_unpad, err) ||
        !mod_.resolve("k_metal_bw_aut_add_pos_f32", k_.aut_add_pos, err) ||
        !mod_.resolve("k_metal_bw_ast_embed_f32", k_.ast_embed, err) ||
        !mod_.resolve("k_metal_bw_ast_pool_f32", k_.ast_pool, err)) {
      return false;
    }
    ready_ = true;
    return true;
  }

  [[nodiscard]] bool ready() const noexcept { return ready_; }
  [[nodiscard]] cm::MetalDevice& device() noexcept { return dev_; }
  [[nodiscard]] const BiweaveMetalKernels& kernels() const noexcept { return k_; }
  [[nodiscard]] const std::string& device_name() const noexcept { return dev_.device_name(); }

 private:
  static bool read_file_text(const std::filesystem::path& p, std::string& out, std::string& err) {
    std::ifstream ifs(p, std::ios::binary);
    if (!ifs) {
      err = "BiweaveMetalContext: cannot open '" + p.string() + "'";
      return false;
    }
    std::ostringstream oss;
    oss << ifs.rdbuf();
    out = oss.str();
    return true;
  }

  static std::filesystem::path locate_shader_dir(const std::string& override_dir) {
    std::vector<std::filesystem::path> cands;
    if (!override_dir.empty()) cands.emplace_back(override_dir);
    if (const char* env = std::getenv("ANNUL_CATALYST_METAL_DIR"); env && *env) {
      cands.emplace_back(env);
    }
#if defined(ANNUL_CATALYST_METAL_DEFAULT_DIR)
    cands.emplace_back(ANNUL_CATALYST_METAL_DEFAULT_DIR);
#endif
    cands.emplace_back("keel/src/metal");
    cands.emplace_back("../keel/src/metal");
    cands.emplace_back("../../keel/src/metal");
    std::error_code ec;
    for (const auto& c : cands) {
      if (!c.empty() &&
          std::filesystem::is_regular_file(c / "metal_biweave_q8.metal", ec) &&
          std::filesystem::is_regular_file(c / "metal_common.metal", ec)) {
        return c;
      }
    }
    return {};
  }

  cm::MetalDevice dev_{};
  cm::MetalModule mod_{};
  BiweaveMetalKernels k_{};
  bool ready_ = false;
};

namespace detail {

[[nodiscard]] inline size_t align256(size_t n) noexcept {
  return (n + 255u) & ~size_t{255u};
}

[[nodiscard]] inline uint32_t ceil_div(int32_t n, int32_t d) noexcept {
  return static_cast<uint32_t>((n + d - 1) / d);
}

// Single-slab UMA weight uploader: accumulates byte spans, allocates one contiguous
// MTLResourceStorageModeShared buffer, copies all payloads, and binds final GPU VAs.
class UmaWeightSlabBuilder {
 public:
  void add_bytes(const void* src, size_t n_bytes, uint64_t* dst_va) {
    const size_t off = align256(total_);
    total_ = off + n_bytes;
    ops_.push_back({src, n_bytes, dst_va, off});
  }

  void add_f32(std::span<const float> src, uint64_t* dst_va) {
    add_bytes(src.data(), src.size() * sizeof(float), dst_va);
  }

  void add_q8(const biweave_q8::Q8MatrixView& view, uint64_t* dst_va) {
    add_bytes(view.data, view.byte_size, dst_va);
  }

  [[nodiscard]] bool commit(cm::MetalDevice& dev, cm::MetalUmaAlloc& out_slab, std::string& err) {
    total_ = align256(total_);
    if (!dev.alloc_shared(total_, out_slab, err)) return false;
    uint8_t* dst_base = out_slab.host_bytes();
    for (const auto& op : ops_) {
      if (op.n_bytes > 0u) {
        std::memcpy(dst_base + op.off, op.src, op.n_bytes);
      }
      if (op.dst_va != nullptr) {
        *op.dst_va = out_slab.gpu_addr + static_cast<uint64_t>(op.off);
      }
    }
    return true;
  }

 private:
  struct CopyOp {
    const void* src = nullptr;
    size_t n_bytes = 0u;
    uint64_t* dst_va = nullptr;
    size_t off = 0u;
  };
  std::vector<CopyOp> ops_;
  size_t total_ = 0u;
};

struct MetalQ8LayerPtrs {
  uint64_t ln1_w = 0, ln1_b = 0;
  uint64_t q_w = 0, q_b = 0;
  uint64_t k_w = 0, k_b = 0;
  uint64_t v_w = 0, v_b = 0;
  uint64_t o_w = 0, o_b = 0;
  uint64_t ln2_w = 0, ln2_b = 0;
  uint64_t fc1_w = 0, fc1_b = 0;
  uint64_t fc2_w = 0, fc2_b = 0;
};

struct MetalTransformerRunArgs {
  uint64_t hidden_va = 0;
  uint64_t norm_va = 0;
  uint64_t q_va = 0;
  uint64_t k_va = 0;
  uint64_t v_va = 0;
  uint64_t ctx_va = 0;
  uint64_t ffn_va = 0;
  uint64_t cu_seqlens_va = 0;
  uint64_t rope_cos_va = 0;
  uint64_t rope_sin_va = 0;
  int32_t S = 0;
  int32_t D = 0;
  int32_t F = 0;
  int32_t F_active = 0;  // >0 => zero-tail clamp lanes [F_active..F) after fc1 GELU (e.g. 4304..4352)
  int32_t H = 0;
  int32_t HD = 0;
  int32_t num_segs = 0;
  float ln_eps = 1e-6f;
  uint32_t gelu_flag = kEpilogueGeluErf;
  bool use_rope = false;
};

// Shared Pre-LN Q8_0 Transformer layer encoder (defined once, composed by ViT, AuT, and AST).
[[nodiscard]] inline bool push_q8_transformer_layers(
    cm::MetalBurstBuilder& burst,
    const BiweaveMetalKernels& k,
    const std::vector<MetalQ8LayerPtrs>& layers,
    const MetalTransformerRunArgs& a,
    std::string& err) {
  const uint32_t gm_tiles = ceil_div(a.S, 32);
  const uint32_t gn_d_tiles = ceil_div(a.D, 64);
  const uint32_t gn_f_tiles = ceil_div(a.F, 64);
  const uint32_t sdpa_gx = ceil_div(a.S, 32);
  const float sdpa_scale = 1.0f / std::sqrt(static_cast<float>(a.HD));

  for (const auto& ly : layers) {
    if (!burst.push_args(*k.layernorm, static_cast<uint32_t>(a.S), 1u, 1u, 256u, 1u, 1u, true, err,
                         a.hidden_va, ly.ln1_w, ly.ln1_b, a.norm_va, a.S, a.D, a.ln_eps)) {
      return false;
    }
    if (!burst.push_args(*k.q8_gemm, gn_d_tiles, gm_tiles, 1u, 128u, 1u, 1u, true, err,
                         a.norm_va, ly.q_w, ly.q_b, a.q_va, a.S, a.D, a.D, kEpilogueBias, int32_t{0}) ||
        !burst.push_args(*k.q8_gemm, gn_d_tiles, gm_tiles, 1u, 128u, 1u, 1u, false, err,
                         a.norm_va, ly.k_w, ly.k_b, a.k_va, a.S, a.D, a.D, kEpilogueBias, int32_t{0}) ||
        !burst.push_args(*k.q8_gemm, gn_d_tiles, gm_tiles, 1u, 128u, 1u, 1u, false, err,
                         a.norm_va, ly.v_w, ly.v_b, a.v_va, a.S, a.D, a.D, kEpilogueBias, int32_t{0})) {
      return false;
    }
    if (a.use_rope) {
      if (!burst.push_args(*k.rope_2d, static_cast<uint32_t>(a.S), static_cast<uint32_t>(a.H), 2u,
                           64u, 1u, 1u, true, err,
                           a.q_va, a.k_va, a.rope_cos_va, a.rope_sin_va, a.S, a.H, a.HD)) {
        return false;
      }
    }
    if (!burst.push_args(*k.sdpa_seg, sdpa_gx, static_cast<uint32_t>(a.H), 1u,
                         128u, 1u, 1u, true, err,
                         a.q_va, a.k_va, a.v_va, a.cu_seqlens_va, a.ctx_va,
                         a.S, a.H, a.HD, a.num_segs, sdpa_scale)) {
      return false;
    }
    if (!burst.push_args(*k.q8_gemm, gn_d_tiles, gm_tiles, 1u, 128u, 1u, 1u, true, err,
                         a.ctx_va, ly.o_w, ly.o_b, a.hidden_va, a.S, a.D, a.D,
                         kEpilogueBias | kEpilogueResidualAdd, int32_t{0})) {
      return false;
    }

    if (!burst.push_args(*k.layernorm, static_cast<uint32_t>(a.S), 1u, 1u, 256u, 1u, 1u, true, err,
                         a.hidden_va, ly.ln2_w, ly.ln2_b, a.norm_va, a.S, a.D, a.ln_eps)) {
      return false;
    }
    if (!burst.push_args(*k.q8_gemm, gn_f_tiles, gm_tiles, 1u, 128u, 1u, 1u, true, err,
                         a.norm_va, ly.fc1_w, ly.fc1_b, a.ffn_va, a.S, a.F, a.D,
                         kEpilogueBias | a.gelu_flag, a.F_active)) {
      return false;
    }
    if (!burst.push_args(*k.q8_gemm, gn_d_tiles, gm_tiles, 1u, 128u, 1u, 1u, true, err,
                         a.ffn_va, ly.fc2_w, ly.fc2_b, a.hidden_va, a.S, a.D, a.F,
                         kEpilogueBias | kEpilogueResidualAdd, int32_t{0})) {
      return false;
    }
  }
  return true;
}

}  // namespace detail

// ============================================================================
// 2. Native Apple Silicon Metal GPU Q8_0 Qwen4 ViT Engine
// ============================================================================

class BiweaveQwen4MetalQ8Engine {
 public:
  BiweaveQwen4MetalQ8Engine() = default;
  ~BiweaveQwen4MetalQ8Engine() { unload(); }

  BiweaveQwen4MetalQ8Engine(const BiweaveQwen4MetalQ8Engine&) = delete;
  BiweaveQwen4MetalQ8Engine& operator=(const BiweaveQwen4MetalQ8Engine&) = delete;

  [[nodiscard]] bool loaded() const noexcept { return loaded_; }
  [[nodiscard]] const biweave_vision::BiweaveQwen4VisionConfig& config() const noexcept { return cfg_; }
  [[nodiscard]] size_t weight_slab_bytes() const noexcept { return weight_slab_.size; }

  void unload() noexcept {
    if (ctx_ != nullptr) {
      ctx_->device().free_shared(weight_slab_);
      ctx_->device().free_shared(scratch_slab_);
    }
    layers_.clear();
    scratch_cap_patches_ = 0;
    loaded_ = false;
    ctx_ = nullptr;
  }

  [[nodiscard]] bool load(
      BiweaveMetalContext& ctx,
      const std::filesystem::path& path,
      std::string& err,
      const biweave_vision::BiweaveQwen4VisionConfig& cfg_in =
          biweave_vision::BiweaveQwen4VisionConfig::ForMuseGlimmer15()) {
    unload();
    if (!ctx.ready()) {
      err = "BiweaveQwen4MetalQ8Engine: BiweaveMetalContext is not initialized";
      return false;
    }
    const std::filesystem::path resolved = biweave_vision::resolve_biweave_trunk_path(path);
    if (resolved.empty() || !biweave_q8::is_gguf_file(resolved)) {
      err = "BiweaveQwen4MetalQ8Engine: Q8_0 GGUF file not found at '" + path.string() + "'";
      return false;
    }

    biweave_vision::BiweaveQwen4HostTrunk host;
    if (!biweave_vision::load_biweave_qwen4_trunk_gguf(resolved, host, err, cfg_in)) {
      return false;
    }
    cfg_ = host.cfg;
    f_pad_ = host.intermediate_size_padded;
    if (cfg_.head_dim > 80) {
      err = "BiweaveQwen4MetalQ8Engine: head_dim exceeds Metal SDPA limit (80)";
      return false;
    }

    const size_t pe3d_bytes = static_cast<size_t>(cfg_.hidden_size) *
                              static_cast<size_t>(cfg_.patch_dim_3d()) * 2u;
    const size_t pos_bytes = static_cast<size_t>(cfg_.num_position_embeddings) *
                             static_cast<size_t>(cfg_.hidden_size) * 2u;

    detail::UmaWeightSlabBuilder sb;
    sb.add_bytes(host.patch_embed_3d_w, pe3d_bytes, &patch_embed_3d_va_);
    sb.add_f32(host.patch_embed_2d_f32, &patch_embed_2d_va_);
    sb.add_f32(host.patch_embed_b_f32, &patch_embed_b_va_);
    sb.add_bytes(host.pos_embed_w, pos_bytes, &pos_embed_va_);
    sb.add_f32(host.merger_norm_w_f32, &merger_norm_w_va_);
    sb.add_f32(host.merger_norm_b_f32, &merger_norm_b_va_);

    layers_.resize(host.q8_layers.size());
    for (size_t l = 0u; l < host.q8_layers.size(); ++l) {
      const auto& src = host.q8_layers[l];
      auto& dst = layers_[l];
      sb.add_f32(src.norm1_w, &dst.ln1_w);
      sb.add_f32(src.norm1_b, &dst.ln1_b);
      sb.add_q8(src.q_w, &dst.q_w);
      sb.add_f32(src.q_b, &dst.q_b);
      sb.add_q8(src.k_w, &dst.k_w);
      sb.add_f32(src.k_b, &dst.k_b);
      sb.add_q8(src.v_w, &dst.v_w);
      sb.add_f32(src.v_b, &dst.v_b);
      sb.add_q8(src.proj_w, &dst.o_w);
      sb.add_f32(src.proj_b, &dst.o_b);
      sb.add_f32(src.norm2_w, &dst.ln2_w);
      sb.add_f32(src.norm2_b, &dst.ln2_b);
      sb.add_q8(src.fc1_w, &dst.fc1_w);
      sb.add_f32(src.fc1_b, &dst.fc1_b);
      sb.add_q8(src.fc2_w, &dst.fc2_w);
      sb.add_f32(src.fc2_b, &dst.fc2_b);
    }

    if (!sb.commit(ctx.device(), weight_slab_, err)) return false;
    ctx_ = &ctx;
    loaded_ = true;
    return true;
  }

  [[nodiscard]] bool encode_trunk(
      const biweave_vision::PreprocessedBiweaveClip& clip,
      std::vector<float>& out_merged_4608,
      std::string& err) {
    std::lock_guard<std::mutex> lk(encode_mu_);
    if (!loaded_ || ctx_ == nullptr) {
      err = "BiweaveQwen4MetalQ8Engine: engine is not loaded";
      return false;
    }
    const int32_t S = clip.num_patches;
    if (S <= 0) {
      err = "BiweaveQwen4MetalQ8Engine: clip has zero patches";
      return false;
    }
    const auto sched =
        biweave_vision::build_biweave_vision_schedule(clip.grid_t, clip.grid_h, clip.grid_w, cfg_);
    if (!ensure_scratch(S, static_cast<int32_t>(sched.cu_seqlens.size()), err)) return false;

    const int32_t D = cfg_.hidden_size;
    uint8_t* s_host = scratch_slab_.host_bytes();
    const uint64_t s_gpu = scratch_slab_.gpu_addr;

    if (clip.is_single_image_fast_path) {
      std::memcpy(s_host + sc_patches_off_, clip.patches_2d_f32.data(),
                  clip.patches_2d_f32.size() * sizeof(float));
    } else {
      std::memcpy(s_host + sc_patches_off_, clip.patches_3d_f32.data(),
                  clip.patches_3d_f32.size() * sizeof(float));
    }
    std::memcpy(s_host + sc_pos_idx_off_, sched.pos_idx.data(), sched.pos_idx.size() * sizeof(int32_t));
    std::memcpy(s_host + sc_pos_w_off_, sched.pos_w.data(), sched.pos_w.size() * sizeof(float));
    std::memcpy(s_host + sc_rope_cos_off_, sched.rope_cos.data(), sched.rope_cos.size() * sizeof(float));
    std::memcpy(s_host + sc_rope_sin_off_, sched.rope_sin.data(), sched.rope_sin.size() * sizeof(float));
    std::memcpy(s_host + sc_cu_off_, sched.cu_seqlens.data(), sched.cu_seqlens.size() * sizeof(int32_t));

    const auto& k = ctx_->kernels();
    cm::MetalBurstBuilder burst(ctx_->device());
    if (!burst.begin(err)) return false;

    // 1. Patch embed
    if (clip.is_single_image_fast_path) {
      if (!burst.push_args(*k.f32_gemm, detail::ceil_div(D, 64), detail::ceil_div(S, 32), 1u,
                           128u, 1u, 1u, true, err,
                           s_gpu + sc_patches_off_, patch_embed_2d_va_, patch_embed_b_va_,
                           s_gpu + sc_hidden_off_, S, D, cfg_.patch_dim_2d(), kEpilogueBias)) {
        return false;
      }
    } else {
      if (!burst.push_args(*k.bf16_linear, detail::ceil_div(D, 4), static_cast<uint32_t>(S), 1u,
                           128u, 1u, 1u, true, err,
                           s_gpu + sc_patches_off_, patch_embed_3d_va_, patch_embed_b_va_,
                           s_gpu + sc_hidden_off_, S, D, cfg_.patch_dim_3d())) {
        return false;
      }
    }

    // 2. Bilinear pos_embed add
    if (!burst.push_args(*k.add_pos_bilinear, detail::ceil_div(D, 256), static_cast<uint32_t>(S), 1u,
                         256u, 1u, 1u, true, err,
                         s_gpu + sc_hidden_off_, pos_embed_va_,
                         s_gpu + sc_pos_idx_off_, s_gpu + sc_pos_w_off_, S, D)) {
      return false;
    }

    // 3. 27 Pre-LN Q8_0 Transformer layers
    detail::MetalTransformerRunArgs ta{};
    ta.hidden_va = s_gpu + sc_hidden_off_;
    ta.norm_va = s_gpu + sc_norm_off_;
    ta.q_va = s_gpu + sc_q_off_;
    ta.k_va = s_gpu + sc_k_off_;
    ta.v_va = s_gpu + sc_v_off_;
    ta.ctx_va = s_gpu + sc_ctx_off_;
    ta.ffn_va = s_gpu + sc_ffn_off_;
    ta.cu_seqlens_va = s_gpu + sc_cu_off_;
    ta.rope_cos_va = s_gpu + sc_rope_cos_off_;
    ta.rope_sin_va = s_gpu + sc_rope_sin_off_;
    ta.S = S;
    ta.D = D;
    ta.F = f_pad_;
    ta.F_active = (cfg_.intermediate_size < f_pad_) ? cfg_.intermediate_size : 0;
    ta.H = cfg_.num_heads;
    ta.HD = cfg_.head_dim;
    ta.num_segs = static_cast<int32_t>(sched.cu_seqlens.size()) - 1;
    ta.ln_eps = cfg_.layer_norm_eps;
    ta.gelu_flag = kEpilogueGeluTanh;
    ta.use_rope = true;
    if (!detail::push_q8_transformer_layers(burst, k, layers_, ta, err)) return false;

    // 4. Final merger.norm -> sc_out_off_
    if (!burst.push_args(*k.layernorm, static_cast<uint32_t>(S), 1u, 1u, 256u, 1u, 1u, true, err,
                         s_gpu + sc_hidden_off_, merger_norm_w_va_, merger_norm_b_va_,
                         s_gpu + sc_out_off_, S, D, cfg_.layer_norm_eps)) {
      return false;
    }

    if (!burst.submit_and_wait(err)) return false;

    const size_t n_out = static_cast<size_t>(S) * static_cast<size_t>(D);
    out_merged_4608.resize(n_out);
    std::memcpy(out_merged_4608.data(), s_host + sc_out_off_, n_out * sizeof(float));
    return true;
  }

 private:
  [[nodiscard]] bool ensure_scratch(int32_t S, int32_t cu_len, std::string& err) {
    if (S <= scratch_cap_patches_ && cu_len <= scratch_cap_cu_ && scratch_slab_.valid()) {
      return true;
    }
    ctx_->device().free_shared(scratch_slab_);
    const int32_t cap_s = std::max<int32_t>(S, 64);
    const int32_t cap_cu = std::max<int32_t>(cu_len, 16);
    const size_t D = static_cast<size_t>(cfg_.hidden_size);
    const size_t F = static_cast<size_t>(f_pad_);

    size_t cur = 0u;
    auto push = [&](size_t bytes) -> size_t {
      const size_t o = cur;
      cur = detail::align256(cur + bytes);
      return o;
    };
    sc_patches_off_ = push(static_cast<size_t>(cap_s) * static_cast<size_t>(cfg_.patch_dim_3d()) * sizeof(float));
    sc_hidden_off_ = push(static_cast<size_t>(cap_s) * D * sizeof(float));
    sc_norm_off_ = push(static_cast<size_t>(cap_s) * D * sizeof(float));
    sc_q_off_ = push(static_cast<size_t>(cap_s) * D * sizeof(float));
    sc_k_off_ = push(static_cast<size_t>(cap_s) * D * sizeof(float));
    sc_v_off_ = push(static_cast<size_t>(cap_s) * D * sizeof(float));
    sc_ctx_off_ = push(static_cast<size_t>(cap_s) * D * sizeof(float));
    sc_ffn_off_ = push(static_cast<size_t>(cap_s) * F * sizeof(float));
    sc_out_off_ = push(static_cast<size_t>(cap_s) * D * sizeof(float));
    sc_pos_idx_off_ = push(static_cast<size_t>(cap_s) * 4u * sizeof(int32_t));
    sc_pos_w_off_ = push(static_cast<size_t>(cap_s) * 4u * sizeof(float));
    sc_rope_cos_off_ = push(static_cast<size_t>(cap_s) * static_cast<size_t>(cfg_.head_dim) * sizeof(float));
    sc_rope_sin_off_ = push(static_cast<size_t>(cap_s) * static_cast<size_t>(cfg_.head_dim) * sizeof(float));
    sc_cu_off_ = push(static_cast<size_t>(cap_cu) * sizeof(int32_t));

    if (!ctx_->device().alloc_shared(cur, scratch_slab_, err)) return false;
    scratch_cap_patches_ = cap_s;
    scratch_cap_cu_ = cap_cu;
    return true;
  }

  BiweaveMetalContext* ctx_ = nullptr;
  biweave_vision::BiweaveQwen4VisionConfig cfg_{};
  int32_t f_pad_ = 0;
  bool loaded_ = false;

  cm::MetalUmaAlloc weight_slab_{};
  uint64_t patch_embed_3d_va_ = 0;
  uint64_t patch_embed_2d_va_ = 0;
  uint64_t patch_embed_b_va_ = 0;
  uint64_t pos_embed_va_ = 0;
  uint64_t merger_norm_w_va_ = 0;
  uint64_t merger_norm_b_va_ = 0;
  std::vector<detail::MetalQ8LayerPtrs> layers_;

  cm::MetalUmaAlloc scratch_slab_{};
  std::mutex encode_mu_{};
  int32_t scratch_cap_patches_ = 0;
  int32_t scratch_cap_cu_ = 0;
  size_t sc_patches_off_ = 0, sc_hidden_off_ = 0, sc_norm_off_ = 0;
  size_t sc_q_off_ = 0, sc_k_off_ = 0, sc_v_off_ = 0, sc_ctx_off_ = 0;
  size_t sc_ffn_off_ = 0, sc_out_off_ = 0;
  size_t sc_pos_idx_off_ = 0, sc_pos_w_off_ = 0;
  size_t sc_rope_cos_off_ = 0, sc_rope_sin_off_ = 0, sc_cu_off_ = 0;
};

// ============================================================================
// 3. Native Apple Silicon Metal GPU Q8_0 Qwen3-ASR AuT Engine
//    Strict 393-tensor trunk stopping at ln_post ([N, 1024]); optional proj1/proj2 ignored.
// ============================================================================

class BiweaveQwen3AudioMetalQ8Engine {
 public:
  BiweaveQwen3AudioMetalQ8Engine() = default;
  ~BiweaveQwen3AudioMetalQ8Engine() { unload(); }

  BiweaveQwen3AudioMetalQ8Engine(const BiweaveQwen3AudioMetalQ8Engine&) = delete;
  BiweaveQwen3AudioMetalQ8Engine& operator=(const BiweaveQwen3AudioMetalQ8Engine&) = delete;

  [[nodiscard]] bool loaded() const noexcept { return loaded_; }
  [[nodiscard]] const biweave_audio::BiweaveQwen3AudioConfig& config() const noexcept { return cfg_; }
  [[nodiscard]] size_t weight_slab_bytes() const noexcept { return weight_slab_.size; }

  void unload() noexcept {
    if (ctx_ != nullptr) {
      ctx_->device().free_shared(weight_slab_);
      ctx_->device().free_shared(scratch_slab_);
    }
    layers_.clear();
    scratch_bytes_ = 0u;
    loaded_ = false;
    ctx_ = nullptr;
  }

  [[nodiscard]] bool load(
      BiweaveMetalContext& ctx,
      const std::filesystem::path& path,
      std::string& err,
      const biweave_audio::BiweaveQwen3AudioConfig& cfg_in =
          biweave_audio::BiweaveQwen3AudioConfig::ForMuseGlimmer15()) {
    unload();
    if (!ctx.ready()) {
      err = "BiweaveQwen3AudioMetalQ8Engine: BiweaveMetalContext is not initialized";
      return false;
    }
    const std::filesystem::path resolved = biweave_audio::resolve_biweave_audio_trunk_path(path);
    if (resolved.empty() || !biweave_q8::is_gguf_file(resolved)) {
      err = "BiweaveQwen3AudioMetalQ8Engine: Q8_0 GGUF file not found at '" + path.string() + "'";
      return false;
    }

    biweave_audio::BiweaveQwen3AudioCpuModel host;
    if (!biweave_audio::load_biweave_qwen3_audio_cpu_gguf(resolved, host, err, cfg_in)) {
      return false;
    }
    cfg_ = host.cfg;
    if (cfg_.head_dim() > 80) {
      err = "BiweaveQwen3AudioMetalQ8Engine: head_dim exceeds Metal SDPA limit (80)";
      return false;
    }

    detail::UmaWeightSlabBuilder sb;
    sb.add_f32(host.conv1_w, &conv1_w_va_);
    sb.add_f32(host.conv1_b, &conv1_b_va_);
    sb.add_f32(host.conv2_w, &conv2_w_va_);
    sb.add_f32(host.conv2_b, &conv2_b_va_);
    sb.add_f32(host.conv3_w, &conv3_w_va_);
    sb.add_f32(host.conv3_b, &conv3_b_va_);
    sb.add_q8(host.conv_out_q8, &conv_out_w_va_);
    sb.add_f32(host.ln_post_w, &ln_post_w_va_);
    sb.add_f32(host.ln_post_b, &ln_post_b_va_);
    sb.add_f32(host.pos_embed_table, &pos_table_va_);

    layers_.resize(host.q8_layers.size());
    for (size_t l = 0u; l < host.q8_layers.size(); ++l) {
      const auto& src = host.q8_layers[l];
      auto& dst = layers_[l];
      sb.add_f32(src.ln1_w, &dst.ln1_w);
      sb.add_f32(src.ln1_b, &dst.ln1_b);
      sb.add_q8(src.q_w, &dst.q_w);
      sb.add_f32(src.q_b, &dst.q_b);
      sb.add_q8(src.k_w, &dst.k_w);
      sb.add_f32(src.k_b, &dst.k_b);
      sb.add_q8(src.v_w, &dst.v_w);
      sb.add_f32(src.v_b, &dst.v_b);
      sb.add_q8(src.o_w, &dst.o_w);
      sb.add_f32(src.o_b, &dst.o_b);
      sb.add_f32(src.ln2_w, &dst.ln2_w);
      sb.add_f32(src.ln2_b, &dst.ln2_b);
      sb.add_q8(src.fc1_w, &dst.fc1_w);
      sb.add_f32(src.fc1_b, &dst.fc1_b);
      sb.add_q8(src.fc2_w, &dst.fc2_w);
      sb.add_f32(src.fc2_b, &dst.fc2_b);
    }

    if (!sb.commit(ctx.device(), weight_slab_, err)) return false;
    ctx_ = &ctx;
    loaded_ = true;
    return true;
  }

  [[nodiscard]] bool forward(
      std::span<const float> log_mel_128_by_t,
      int32_t mel_frames,
      std::vector<float>& out_tokens_1024,
      int32_t& out_num_tokens,
      std::string& err) {
    std::lock_guard<std::mutex> lk(encode_mu_);
    if (!loaded_ || ctx_ == nullptr) {
      err = "BiweaveQwen3AudioMetalQ8Engine: engine is not loaded";
      return false;
    }
    if (mel_frames <= 0 ||
        log_mel_128_by_t.size() !=
            static_cast<size_t>(cfg_.num_mel_bins) * static_cast<size_t>(mel_frames)) {
      err = "BiweaveQwen3AudioMetalQ8Engine: invalid mel spectrogram dimensions";
      return false;
    }

    const auto plan = biweave_audio::build_biweave_audio_chunk_plan(mel_frames, cfg_);
    const int32_t B = plan.num_chunks;
    const int32_t F0 = cfg_.num_mel_bins;
    const int32_t T0 = plan.max_chunk_mel;
    const int32_t C = cfg_.downsample_hidden_size;
    const int32_t F1 = biweave_audio::BiweaveQwen3AudioConfig::conv2d_stride2_len(F0);
    const int32_t T1 = biweave_audio::BiweaveQwen3AudioConfig::conv2d_stride2_len(T0);
    const int32_t F2 = biweave_audio::BiweaveQwen3AudioConfig::conv2d_stride2_len(F1);
    const int32_t T2 = biweave_audio::BiweaveQwen3AudioConfig::conv2d_stride2_len(T1);
    const int32_t F3 = biweave_audio::BiweaveQwen3AudioConfig::conv2d_stride2_len(F2);
    const int32_t T3 = biweave_audio::BiweaveQwen3AudioConfig::conv2d_stride2_len(T2);
    const int32_t N = plan.total_out_tokens;
    const int32_t CF = C * F3;
    const int32_t D = cfg_.d_model;
    const int32_t FFN = cfg_.encoder_ffn_dim;

    // Plan single dynamic scratch layout for this clip.
    size_t cur = 0u;
    auto push = [&](size_t bytes) -> size_t {
      const size_t o = cur;
      cur = detail::align256(cur + bytes);
      return o;
    };
    const size_t x0_off = push(static_cast<size_t>(B) * F0 * T0 * sizeof(float));
    const size_t col_max_elems = std::max<size_t>({
        static_cast<size_t>(B) * F1 * T1 * 9u,
        static_cast<size_t>(B) * F2 * T2 * static_cast<size_t>(C) * 9u,
        static_cast<size_t>(B) * F3 * T3 * static_cast<size_t>(C) * 9u,
    });
    const size_t col_off = push(col_max_elems * sizeof(float));
    const size_t c_nhwc_off = push(static_cast<size_t>(B) * F1 * T1 * static_cast<size_t>(C) * sizeof(float));
    const size_t c_nchw_off = push(static_cast<size_t>(B) * F1 * T1 * static_cast<size_t>(C) * sizeof(float));
    const size_t flat_off = push(static_cast<size_t>(N) * static_cast<size_t>(CF) * sizeof(float));
    const size_t hidden_off = push(static_cast<size_t>(N) * static_cast<size_t>(D) * sizeof(float));
    const size_t norm_off = push(static_cast<size_t>(N) * static_cast<size_t>(D) * sizeof(float));
    const size_t q_off = push(static_cast<size_t>(N) * static_cast<size_t>(D) * sizeof(float));
    const size_t k_off = push(static_cast<size_t>(N) * static_cast<size_t>(D) * sizeof(float));
    const size_t v_off = push(static_cast<size_t>(N) * static_cast<size_t>(D) * sizeof(float));
    const size_t ctx_off = push(static_cast<size_t>(N) * static_cast<size_t>(D) * sizeof(float));
    const size_t ffn_off = push(static_cast<size_t>(N) * static_cast<size_t>(FFN) * sizeof(float));
    const size_t out_off = push(static_cast<size_t>(N) * static_cast<size_t>(D) * sizeof(float));
    const size_t tok_chunk_off = push(static_cast<size_t>(N) * sizeof(int32_t));
    const size_t tok_t_off = push(static_cast<size_t>(N) * sizeof(int32_t));
    const size_t cu_off = push(plan.cu_seqlens.size() * sizeof(int32_t));

    if (cur > scratch_bytes_ || !scratch_slab_.valid()) {
      ctx_->device().free_shared(scratch_slab_);
      if (!ctx_->device().alloc_shared(cur, scratch_slab_, err)) return false;
      scratch_bytes_ = cur;
    }

    uint8_t* s_host = scratch_slab_.host_bytes();
    const uint64_t s_gpu = scratch_slab_.gpu_addr;

    // Pack mel chunks into [B, 1, F0, T0] zero-padded.
    float* x0_ptr = reinterpret_cast<float*>(s_host + x0_off);
    std::memset(x0_ptr, 0, static_cast<size_t>(B) * F0 * T0 * sizeof(float));
    int32_t cursor = 0;
    for (int32_t b = 0; b < B; ++b) {
      const int32_t clen = plan.chunk_mel_lens[static_cast<size_t>(b)];
      float* xb = x0_ptr + static_cast<size_t>(b) * F0 * T0;
      for (int32_t f = 0; f < F0; ++f) {
        std::memcpy(xb + static_cast<size_t>(f) * T0,
                    log_mel_128_by_t.data() + static_cast<size_t>(f) * mel_frames + cursor,
                    static_cast<size_t>(clen) * sizeof(float));
      }
      cursor += clen;
    }

    int32_t* tok_chunk = reinterpret_cast<int32_t*>(s_host + tok_chunk_off);
    int32_t* tok_t = reinterpret_cast<int32_t*>(s_host + tok_t_off);
    int32_t row = 0;
    for (int32_t b = 0; b < B; ++b) {
      const int32_t vt = plan.chunk_out_lens[static_cast<size_t>(b)];
      for (int32_t t = 0; t < vt; ++t) {
        if (t >= cfg_.max_source_positions) {
          err = "BiweaveQwen3AudioMetalQ8Engine: chunk pos exceeds max_source_positions";
          return false;
        }
        tok_chunk[row] = b;
        tok_t[row] = t;
        ++row;
      }
    }
    std::memcpy(s_host + cu_off, plan.cu_seqlens.data(), plan.cu_seqlens.size() * sizeof(int32_t));

    const auto& k = ctx_->kernels();
    cm::MetalBurstBuilder burst(ctx_->device());
    if (!burst.begin(err)) return false;

    auto push_conv2d = [&](uint64_t src_va, uint64_t w_va, uint64_t b_va,
                           uint64_t dst_nhwc_va, uint64_t dst_nchw_va,
                           int32_t c_in, int32_t c_out,
                           int32_t h_in, int32_t w_in,
                           int32_t h_out, int32_t w_out,
                           bool transpose_to_nchw) -> bool {
      const int32_t M_hw = B * h_out * w_out;
      const int32_t K_col = c_in * 9;
      if (!burst.push_args(*k.im2col, detail::ceil_div(K_col, 128), static_cast<uint32_t>(M_hw), 1u,
                           128u, 1u, 1u, true, err,
                           src_va, s_gpu + col_off, B, c_in, h_in, w_in, h_out, w_out)) {
        return false;
      }
      if (!burst.push_args(*k.f32_gemm, detail::ceil_div(c_out, 64), detail::ceil_div(M_hw, 32), 1u,
                           128u, 1u, 1u, true, err,
                           s_gpu + col_off, w_va, b_va, dst_nhwc_va,
                           M_hw, c_out, K_col, kEpilogueBias | kEpilogueGeluErf)) {
        return false;
      }
      if (transpose_to_nchw) {
        if (!burst.push_args(*k.nhwc_to_nchw, detail::ceil_div(c_out, 256), static_cast<uint32_t>(M_hw), 1u,
                             256u, 1u, 1u, true, err,
                             dst_nhwc_va, dst_nchw_va, B, h_out * w_out, c_out)) {
          return false;
        }
      }
      return true;
    };

    // 1. 3x Conv2d(k=3, s=2, p=1) + exact erf GELU on GPU
    if (!push_conv2d(s_gpu + x0_off, conv1_w_va_, conv1_b_va_, s_gpu + c_nhwc_off, s_gpu + c_nchw_off,
                     1, C, F0, T0, F1, T1, true) ||
        !push_conv2d(s_gpu + c_nchw_off, conv2_w_va_, conv2_b_va_, s_gpu + c_nhwc_off, s_gpu + c_nchw_off,
                     C, C, F1, T1, F2, T2, true) ||
        !push_conv2d(s_gpu + c_nchw_off, conv3_w_va_, conv3_b_va_, s_gpu + c_nhwc_off, 0u,
                     C, C, F2, T2, F3, T3, false)) {
      return false;
    }

    // 2. Permute+unpad valid tokens directly from NHWC c3 -> [N, CF]
    if (!burst.push_args(*k.aut_unpad, detail::ceil_div(CF, 256), static_cast<uint32_t>(N), 1u,
                         256u, 1u, 1u, true, err,
                         s_gpu + c_nhwc_off, s_gpu + tok_chunk_off, s_gpu + tok_t_off,
                         s_gpu + flat_off, N, F3, T3, C)) {
      return false;
    }

    // 3. conv_out Q8_0 [N, 7680] -> [N, 1024] + per-chunk SinusoidsPosEmbed
    if (!burst.push_args(*k.q8_gemm, detail::ceil_div(D, 64), detail::ceil_div(N, 32), 1u,
                         128u, 1u, 1u, true, err,
                         s_gpu + flat_off, conv_out_w_va_, uint64_t{0u},
                         s_gpu + hidden_off, N, D, CF, kEpilogueNone, int32_t{0})) {
      return false;
    }
    if (!burst.push_args(*k.aut_add_pos, detail::ceil_div(D, 256), static_cast<uint32_t>(N), 1u,
                         256u, 1u, 1u, true, err,
                         s_gpu + hidden_off, pos_table_va_, s_gpu + tok_t_off, N, D)) {
      return false;
    }

    // 4. 24 Pre-LN Q8_0 Transformer layers + windowed FlashAttention
    detail::MetalTransformerRunArgs ta{};
    ta.hidden_va = s_gpu + hidden_off;
    ta.norm_va = s_gpu + norm_off;
    ta.q_va = s_gpu + q_off;
    ta.k_va = s_gpu + k_off;
    ta.v_va = s_gpu + v_off;
    ta.ctx_va = s_gpu + ctx_off;
    ta.ffn_va = s_gpu + ffn_off;
    ta.cu_seqlens_va = s_gpu + cu_off;
    ta.S = N;
    ta.D = D;
    ta.F = FFN;
    ta.H = cfg_.encoder_attention_heads;
    ta.HD = cfg_.head_dim();
    ta.num_segs = static_cast<int32_t>(plan.cu_seqlens.size()) - 1;
    ta.ln_eps = cfg_.layer_norm_eps;
    ta.gelu_flag = kEpilogueGeluErf;
    ta.use_rope = false;
    if (!detail::push_q8_transformer_layers(burst, k, layers_, ta, err)) return false;

    // 5. Final ln_post -> [N, 1024]
    if (!burst.push_args(*k.layernorm, static_cast<uint32_t>(N), 1u, 1u, 256u, 1u, 1u, true, err,
                         s_gpu + hidden_off, ln_post_w_va_, ln_post_b_va_,
                         s_gpu + out_off, N, D, cfg_.layer_norm_eps)) {
      return false;
    }

    if (!burst.submit_and_wait(err)) return false;

    out_num_tokens = N;
    out_tokens_1024.resize(static_cast<size_t>(N) * static_cast<size_t>(D));
    std::memcpy(out_tokens_1024.data(), s_host + out_off, out_tokens_1024.size() * sizeof(float));
    return true;
  }

 private:
  BiweaveMetalContext* ctx_ = nullptr;
  biweave_audio::BiweaveQwen3AudioConfig cfg_{};
  bool loaded_ = false;

  cm::MetalUmaAlloc weight_slab_{};
  uint64_t conv1_w_va_ = 0, conv1_b_va_ = 0;
  uint64_t conv2_w_va_ = 0, conv2_b_va_ = 0;
  uint64_t conv3_w_va_ = 0, conv3_b_va_ = 0;
  uint64_t conv_out_w_va_ = 0;
  uint64_t ln_post_w_va_ = 0, ln_post_b_va_ = 0;
  uint64_t pos_table_va_ = 0;
  std::vector<detail::MetalQ8LayerPtrs> layers_;

  cm::MetalUmaAlloc scratch_slab_{};
  std::mutex encode_mu_{};
  size_t scratch_bytes_ = 0u;
};

// ============================================================================
// 4. Native Apple Silicon Metal GPU Q8_0 AST AudioSet Tagger Engine
// ============================================================================

class BiweaveAstMetalQ8Engine {
 public:
  BiweaveAstMetalQ8Engine() = default;
  ~BiweaveAstMetalQ8Engine() { unload(); }

  BiweaveAstMetalQ8Engine(const BiweaveAstMetalQ8Engine&) = delete;
  BiweaveAstMetalQ8Engine& operator=(const BiweaveAstMetalQ8Engine&) = delete;

  [[nodiscard]] bool loaded() const noexcept { return loaded_; }
  [[nodiscard]] const ast::AstConfig& config() const noexcept { return cfg_; }
  [[nodiscard]] size_t weight_slab_bytes() const noexcept { return weight_slab_.size; }

  void unload() noexcept {
    if (ctx_ != nullptr) {
      ctx_->device().free_shared(weight_slab_);
      ctx_->device().free_shared(scratch_slab_);
    }
    layers_.clear();
    loaded_ = false;
    ctx_ = nullptr;
  }

  [[nodiscard]] bool load(
      BiweaveMetalContext& ctx,
      const std::filesystem::path& path,
      std::string& err) {
    unload();
    if (!ctx.ready()) {
      err = "BiweaveAstMetalQ8Engine: BiweaveMetalContext is not initialized";
      return false;
    }
    const std::filesystem::path resolved = biweave_q8::resolve_biweave_path(
        path, {"ast_q8_0.gguf", "biweave_ast.gguf"});
    if (resolved.empty() || !biweave_q8::is_gguf_file(resolved)) {
      err = "BiweaveAstMetalQ8Engine: Q8_0 GGUF file not found at '" + path.string() + "'";
      return false;
    }

    biweave_q8::BiweaveGgufArchive ar;
    if (!ar.open(resolved, err)) return false;
    if (!ar.validate_biweave_header(biweave_q8::BiweaveArchKind::Ast, err)) return false;

    cfg_ = ast::AstConfig{};
    if (auto v = ar.get_u32("biweave.hidden_size")) cfg_.hidden_size = static_cast<int32_t>(*v);
    if (auto v = ar.get_u32("biweave.num_hidden_layers")) cfg_.num_hidden_layers = static_cast<int32_t>(*v);
    if (auto v = ar.get_u32("biweave.num_attention_heads")) cfg_.num_attention_heads = static_cast<int32_t>(*v);
    if (auto v = ar.get_u32("biweave.intermediate_size")) cfg_.intermediate_size = static_cast<int32_t>(*v);
    if (auto v = ar.get_u32("biweave.patch_size")) cfg_.patch_size = static_cast<int32_t>(*v);
    if (auto v = ar.get_u32("biweave.frequency_stride")) cfg_.frequency_stride = static_cast<int32_t>(*v);
    if (auto v = ar.get_u32("biweave.time_stride")) cfg_.time_stride = static_cast<int32_t>(*v);
    if (auto v = ar.get_u32("biweave.max_length")) cfg_.max_length = static_cast<int32_t>(*v);
    if (auto v = ar.get_u32("biweave.num_mel_bins")) cfg_.num_mel_bins = static_cast<int32_t>(*v);
    if (auto v = ar.get_u32("biweave.num_labels")) cfg_.num_labels = static_cast<int32_t>(*v);
    if (auto v = ar.get_f32("biweave.layer_norm_eps")) cfg_.layer_norm_eps = *v;
    if (auto v = ar.get_f32("biweave.norm_mean")) cfg_.norm_mean = *v;
    if (auto v = ar.get_f32("biweave.norm_std")) cfg_.norm_std = *v;
    if (const auto* labels = ar.get_str_array("biweave.id2label")) {
      cfg_.id2label = *labels;
      if (cfg_.num_labels <= 0) cfg_.num_labels = static_cast<int32_t>(cfg_.id2label.size());
    }
    if (!ast::detail::validate_config(cfg_, err)) return false;
    if (cfg_.head_dim() > 80) {
      err = "BiweaveAstMetalQ8Engine: head_dim exceeds Metal SDPA limit (80)";
      return false;
    }

    const int32_t H = cfg_.hidden_size;
    const int32_t FFN = cfg_.intermediate_size;
    const int32_t P = cfg_.patch_size;
    const int32_t S = cfg_.seq_len();
    const int32_t C = cfg_.num_labels;

    std::vector<std::vector<float>> f32_hold;
    f32_hold.reserve(static_cast<size_t>(cfg_.num_hidden_layers) * 10u + 16u);
    detail::UmaWeightSlabBuilder sb;

    auto add_f32_t = [&](const std::string& name, size_t elems, uint64_t* dst_va) -> bool {
      f32_hold.emplace_back();
      if (!ar.read_tensor_f32(name, elems, f32_hold.back(), err)) return false;
      sb.add_f32(f32_hold.back(), dst_va);
      return true;
    };
    auto add_q8_t = [&](const std::string& name, int32_t rows, int32_t cols, uint64_t* dst_va) -> bool {
      biweave_q8::Q8MatrixView v;
      if (!ar.require_q8_matrix(name, rows, cols, v, err)) return false;
      sb.add_q8(v, dst_va);
      return true;
    };

    const std::string emb = "audio_spectrogram_transformer.embeddings.";
    if (!add_f32_t(emb + "cls_token", static_cast<size_t>(H), &cls_va_) ||
        !add_f32_t(emb + "distillation_token", static_cast<size_t>(H), &dist_va_) ||
        !add_f32_t(emb + "patch_embeddings.projection.weight", static_cast<size_t>(H) * P * P, &patch_w_va_) ||
        !add_f32_t(emb + "patch_embeddings.projection.bias", static_cast<size_t>(H), &patch_b_va_) ||
        !add_f32_t(emb + "position_embeddings", static_cast<size_t>(S) * H, &pos_va_) ||
        !add_f32_t("audio_spectrogram_transformer.layernorm.weight", static_cast<size_t>(H), &final_ln_w_va_) ||
        !add_f32_t("audio_spectrogram_transformer.layernorm.bias", static_cast<size_t>(H), &final_ln_b_va_) ||
        !add_f32_t("classifier.layernorm.weight", static_cast<size_t>(H), &cls_ln_w_va_) ||
        !add_f32_t("classifier.layernorm.bias", static_cast<size_t>(H), &cls_ln_b_va_) ||
        !add_f32_t("classifier.dense.weight", static_cast<size_t>(C) * H, &cls_w_va_) ||
        !add_f32_t("classifier.dense.bias", static_cast<size_t>(C), &cls_b_va_)) {
      return false;
    }

    layers_.resize(static_cast<size_t>(cfg_.num_hidden_layers));
    for (int32_t i = 0; i < cfg_.num_hidden_layers; ++i) {
      const std::string pfx = "audio_spectrogram_transformer.encoder.layer." + std::to_string(i) + ".";
      auto& ly = layers_[static_cast<size_t>(i)];
      if (!add_f32_t(pfx + "layernorm_before.weight", static_cast<size_t>(H), &ly.ln1_w) ||
          !add_f32_t(pfx + "layernorm_before.bias", static_cast<size_t>(H), &ly.ln1_b) ||
          !add_q8_t(pfx + "attention.attention.query.weight", H, H, &ly.q_w) ||
          !add_f32_t(pfx + "attention.attention.query.bias", static_cast<size_t>(H), &ly.q_b) ||
          !add_q8_t(pfx + "attention.attention.key.weight", H, H, &ly.k_w) ||
          !add_f32_t(pfx + "attention.attention.key.bias", static_cast<size_t>(H), &ly.k_b) ||
          !add_q8_t(pfx + "attention.attention.value.weight", H, H, &ly.v_w) ||
          !add_f32_t(pfx + "attention.attention.value.bias", static_cast<size_t>(H), &ly.v_b) ||
          !add_q8_t(pfx + "attention.output.dense.weight", H, H, &ly.o_w) ||
          !add_f32_t(pfx + "attention.output.dense.bias", static_cast<size_t>(H), &ly.o_b) ||
          !add_f32_t(pfx + "layernorm_after.weight", static_cast<size_t>(H), &ly.ln2_w) ||
          !add_f32_t(pfx + "layernorm_after.bias", static_cast<size_t>(H), &ly.ln2_b) ||
          !add_q8_t(pfx + "intermediate.dense.weight", FFN, H, &ly.fc1_w) ||
          !add_f32_t(pfx + "intermediate.dense.bias", static_cast<size_t>(FFN), &ly.fc1_b) ||
          !add_q8_t(pfx + "output.dense.weight", H, FFN, &ly.fc2_w) ||
          !add_f32_t(pfx + "output.dense.bias", static_cast<size_t>(H), &ly.fc2_b)) {
        return false;
      }
    }

    if (!sb.commit(ctx.device(), weight_slab_, err)) return false;

    // Pre-allocate fixed-size AST scratch slab (S is constant for a loaded AST config).
    size_t cur = 0u;
    auto push = [&](size_t bytes) -> size_t {
      const size_t o = cur;
      cur = detail::align256(cur + bytes);
      return o;
    };
    sc_patches_off_ = push(static_cast<size_t>(cfg_.num_patches()) * P * P * sizeof(float));
    sc_hidden_off_ = push(static_cast<size_t>(S) * H * sizeof(float));
    sc_norm_off_ = push(static_cast<size_t>(S) * H * sizeof(float));
    sc_q_off_ = push(static_cast<size_t>(S) * H * sizeof(float));
    sc_k_off_ = push(static_cast<size_t>(S) * H * sizeof(float));
    sc_v_off_ = push(static_cast<size_t>(S) * H * sizeof(float));
    sc_ctx_off_ = push(static_cast<size_t>(S) * H * sizeof(float));
    sc_ffn_off_ = push(static_cast<size_t>(S) * FFN * sizeof(float));
    sc_top2_off_ = push(2u * static_cast<size_t>(H) * sizeof(float));
    sc_pool_off_ = push(static_cast<size_t>(H) * sizeof(float));
    sc_clsin_off_ = push(static_cast<size_t>(H) * sizeof(float));
    sc_logits_off_ = push(static_cast<size_t>(C) * sizeof(float));
    sc_cu_off_ = push(2u * sizeof(int32_t));
    if (!ctx.device().alloc_shared(cur, scratch_slab_, err)) {
      ctx.device().free_shared(weight_slab_);
      return false;
    }

    int32_t* cu = reinterpret_cast<int32_t*>(scratch_slab_.host_bytes() + sc_cu_off_);
    cu[0] = 0;
    cu[1] = S;

    ctx_ = &ctx;
    loaded_ = true;
    return true;
  }

  [[nodiscard]] bool forward_features(
      std::span<const float> fbank,
      std::vector<float>& out_logits,
      std::string& err) {
    std::lock_guard<std::mutex> lk(encode_mu_);
    if (!loaded_ || ctx_ == nullptr) {
      err = "BiweaveAstMetalQ8Engine: engine is not loaded";
      return false;
    }
    const size_t max_len = static_cast<size_t>(cfg_.max_length);
    const size_t n_mels = static_cast<size_t>(cfg_.num_mel_bins);
    if (fbank.size() != max_len * n_mels) {
      err = "BiweaveAstMetalQ8Engine: fbank size mismatch";
      return false;
    }

    const int32_t H = cfg_.hidden_size;
    const int32_t FFN = cfg_.intermediate_size;
    const int32_t P = cfg_.patch_size;
    const int32_t f_stride = cfg_.frequency_stride;
    const int32_t t_stride = cfg_.time_stride;
    const int32_t f_out = cfg_.freq_out();
    const int32_t t_out = cfg_.time_out();
    const int32_t n_patches = cfg_.num_patches();
    const int32_t S = cfg_.seq_len();
    const int32_t C = cfg_.num_labels;
    const int32_t patch_dim = P * P;

    uint8_t* s_host = scratch_slab_.host_bytes();
    const uint64_t s_gpu = scratch_slab_.gpu_addr;

    // Extract patches directly into zero-copy UMA scratch buffer.
    float* patches = reinterpret_cast<float*>(s_host + sc_patches_off_);
    for (int32_t fi = 0; fi < f_out; ++fi) {
      const int32_t f0 = fi * f_stride;
      for (int32_t ti = 0; ti < t_out; ++ti) {
        const int32_t t0 = ti * t_stride;
        float* dst = patches + static_cast<size_t>(fi * t_out + ti) * static_cast<size_t>(patch_dim);
        for (int32_t df = 0; df < P; ++df) {
          const int32_t f_idx = f0 + df;
          for (int32_t dt = 0; dt < P; ++dt) {
            dst[df * P + dt] = fbank[static_cast<size_t>(t0 + dt) * n_mels + static_cast<size_t>(f_idx)];
          }
        }
      }
    }

    const auto& k = ctx_->kernels();
    cm::MetalBurstBuilder burst(ctx_->device());
    if (!burst.begin(err)) return false;

    // 1. Patch projection -> hidden[2..S-1]
    const uint64_t hidden_patches_va = s_gpu + sc_hidden_off_ + 2ull * static_cast<uint64_t>(H) * sizeof(float);
    if (!burst.push_args(*k.f32_gemm, detail::ceil_div(H, 64), detail::ceil_div(n_patches, 32), 1u,
                         128u, 1u, 1u, true, err,
                         s_gpu + sc_patches_off_, patch_w_va_, patch_b_va_, hidden_patches_va,
                         n_patches, H, patch_dim, kEpilogueBias)) {
      return false;
    }

    // 2. Prepend cls/dist tokens & add position_embeddings
    if (!burst.push_args(*k.ast_embed, detail::ceil_div(H, 256), static_cast<uint32_t>(S), 1u,
                         256u, 1u, 1u, true, err,
                         s_gpu + sc_hidden_off_, cls_va_, dist_va_, pos_va_, S, H)) {
      return false;
    }

    // 3. 12 Pre-LN Q8_0 Transformer layers
    detail::MetalTransformerRunArgs ta{};
    ta.hidden_va = s_gpu + sc_hidden_off_;
    ta.norm_va = s_gpu + sc_norm_off_;
    ta.q_va = s_gpu + sc_q_off_;
    ta.k_va = s_gpu + sc_k_off_;
    ta.v_va = s_gpu + sc_v_off_;
    ta.ctx_va = s_gpu + sc_ctx_off_;
    ta.ffn_va = s_gpu + sc_ffn_off_;
    ta.cu_seqlens_va = s_gpu + sc_cu_off_;
    ta.S = S;
    ta.D = H;
    ta.F = FFN;
    ta.H = cfg_.num_attention_heads;
    ta.HD = cfg_.head_dim();
    ta.num_segs = 1;
    ta.ln_eps = cfg_.layer_norm_eps;
    ta.gelu_flag = kEpilogueGeluErf;
    ta.use_rope = false;
    if (!detail::push_q8_transformer_layers(burst, k, layers_, ta, err)) return false;

    // 4. Final layernorm on top 2 tokens -> average pool -> classifier LN -> dense
    if (!burst.push_args(*k.layernorm, 2u, 1u, 1u, 256u, 1u, 1u, true, err,
                         s_gpu + sc_hidden_off_, final_ln_w_va_, final_ln_b_va_,
                         s_gpu + sc_top2_off_, 2, H, cfg_.layer_norm_eps) ||
        !burst.push_args(*k.ast_pool, detail::ceil_div(H, 256), 1u, 1u, 256u, 1u, 1u, true, err,
                         s_gpu + sc_top2_off_, s_gpu + sc_pool_off_, H) ||
        !burst.push_args(*k.layernorm, 1u, 1u, 1u, 256u, 1u, 1u, true, err,
                         s_gpu + sc_pool_off_, cls_ln_w_va_, cls_ln_b_va_,
                         s_gpu + sc_clsin_off_, 1, H, cfg_.layer_norm_eps) ||
        !burst.push_args(*k.f32_gemm, detail::ceil_div(C, 64), 1u, 1u, 128u, 1u, 1u, true, err,
                         s_gpu + sc_clsin_off_, cls_w_va_, cls_b_va_,
                         s_gpu + sc_logits_off_, 1, C, H, kEpilogueBias)) {
      return false;
    }

    if (!burst.submit_and_wait(err)) return false;

    out_logits.resize(static_cast<size_t>(C));
    std::memcpy(out_logits.data(), s_host + sc_logits_off_, static_cast<size_t>(C) * sizeof(float));
    return true;
  }

 private:
  BiweaveMetalContext* ctx_ = nullptr;
  ast::AstConfig cfg_{};
  bool loaded_ = false;

  cm::MetalUmaAlloc weight_slab_{};
  uint64_t cls_va_ = 0, dist_va_ = 0;
  uint64_t patch_w_va_ = 0, patch_b_va_ = 0, pos_va_ = 0;
  uint64_t final_ln_w_va_ = 0, final_ln_b_va_ = 0;
  uint64_t cls_ln_w_va_ = 0, cls_ln_b_va_ = 0;
  uint64_t cls_w_va_ = 0, cls_b_va_ = 0;
  std::vector<detail::MetalQ8LayerPtrs> layers_;

  cm::MetalUmaAlloc scratch_slab_{};
  std::mutex encode_mu_{};
  size_t sc_patches_off_ = 0, sc_hidden_off_ = 0, sc_norm_off_ = 0;
  size_t sc_q_off_ = 0, sc_k_off_ = 0, sc_v_off_ = 0, sc_ctx_off_ = 0;
  size_t sc_ffn_off_ = 0, sc_top2_off_ = 0, sc_pool_off_ = 0;
  size_t sc_clsin_off_ = 0, sc_logits_off_ = 0, sc_cu_off_ = 0;
};

}  // namespace kps::keel::biweave_metal
