// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// Clean-room Apache-2.0 Native Apple Silicon Metal GPU Engine for Biweave Lean Q8_0.
//
// Executes all 3 Biweave Lean specialist encoders + per-LLM projectors directly on Apple
// Silicon Metal GPU using zero-copy UMA shared slabs, hardware simdgroup_matrix Q8_0/BF16/F32
// GEMM, fused bias/GELU/residual epilogues, exact two-pass LayerNorm, 2D axial RoPE, tiled
// online-softmax segmented FlashAttention SDPA, PrebakedMetalSequence execution graphs, and
// single-command-buffer Zero-Bounce Trunk+Projector fusion:
//   - BiweaveProjectorMetalEngine    (BF16/F32 2-layer MLP + Weightless/LearnedGamma RMSNorm)
//   - BiweaveQwen4MetalQ8Engine      (Qwen4-35B-A3B ViT, 27L, H=1152, K_pad=4352, split QKV)
//   - BiweaveQwen3AudioMetalQ8Engine (Qwen3-ASR-1.7B AuT, 3x Conv2d + 24L, strict 393-tensor trunk)
//   - BiweaveAstMetalQ8Engine        (Audio Spectrogram Transformer, 12L DeiT-B, 527 classes)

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
// 1. Shared Metal Context, Kernel Registry, UMA Slab Builder & Graph Core
// ============================================================================

struct BiweaveMetalKernels {
  const cm::MetalKernelInfo* q8_gemm = nullptr;
  const cm::MetalKernelInfo* f32_gemm = nullptr;
  const cm::MetalKernelInfo* bf16_gemm = nullptr;
  const cm::MetalKernelInfo* layernorm = nullptr;
  const cm::MetalKernelInfo* rmsnorm_gamma = nullptr;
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
  const cm::MetalKernelInfo* resize_h = nullptr;
  const cm::MetalKernelInfo* resize_v_patchify = nullptr;
  const cm::MetalKernelInfo* whisper_stft_mel = nullptr;
  const cm::MetalKernelInfo* whisper_logmel_norm = nullptr;
  const cm::MetalKernelInfo* pack_mel_chunks = nullptr;
};

class BiweaveMetalContext {
 public:
  BiweaveMetalContext() = default;
  BiweaveMetalContext(const BiweaveMetalContext&) = delete;
  BiweaveMetalContext& operator=(const BiweaveMetalContext&) = delete;

  [[nodiscard]] bool init(std::string& err, const std::string& shader_dir_override = "") {
    std::lock_guard<std::mutex> lk(init_mu_);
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
        !mod_.resolve("k_metal_bw_bf16_gemm_wmma", k_.bf16_gemm, err) ||
        !mod_.resolve("k_metal_bw_layernorm_f32", k_.layernorm, err) ||
        !mod_.resolve("k_metal_bw_rmsnorm_gamma_f32", k_.rmsnorm_gamma, err) ||
        !mod_.resolve("k_metal_bw_bf16_linear_f32", k_.bf16_linear, err) ||
        !mod_.resolve("k_metal_bw_add_pos_embed_bilinear_bf16", k_.add_pos_bilinear, err) ||
        !mod_.resolve("k_metal_bw_rope_2d_f32", k_.rope_2d, err) ||
        !mod_.resolve("k_metal_bw_sdpa_segmented_f32", k_.sdpa_seg, err) ||
        !mod_.resolve("k_metal_bw_im2col_k3_s2_p1_f32", k_.im2col, err) ||
        !mod_.resolve("k_metal_bw_nhwc_to_nchw_f32", k_.nhwc_to_nchw, err) ||
        !mod_.resolve("k_metal_bw_aut_unpad_f32", k_.aut_unpad, err) ||
        !mod_.resolve("k_metal_bw_aut_add_pos_f32", k_.aut_add_pos, err) ||
        !mod_.resolve("k_metal_bw_ast_embed_f32", k_.ast_embed, err) ||
        !mod_.resolve("k_metal_bw_ast_pool_f32", k_.ast_pool, err) ||
        !mod_.resolve("k_metal_bw_resize_bicubic_h_f32", k_.resize_h, err) ||
        !mod_.resolve("k_metal_bw_resize_v_patchify", k_.resize_v_patchify, err) ||
        !mod_.resolve("k_metal_bw_whisper_stft_mel_f32", k_.whisper_stft_mel, err) ||
        !mod_.resolve("k_metal_bw_whisper_logmel_norm_f32", k_.whisper_logmel_norm, err) ||
        !mod_.resolve("k_metal_bw_pack_mel_chunks_f32", k_.pack_mel_chunks, err)) {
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

  std::mutex init_mu_{};
  cm::MetalDevice dev_{};
  cm::MetalModule mod_{};
  BiweaveMetalKernels k_{};
  bool ready_ = false;
};

// Process-wide shared Metal context so multiple Biweave pipelines share 1 MTLDevice + PSO library.
inline BiweaveMetalContext& shared_biweave_metal_context() {
  static BiweaveMetalContext ctx;
  return ctx;
}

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

// Re-reads ANNUL_BIWEAVE_NO_GRAPHS dynamically when requested or defaults to enabled so both
// production servers and same-process graph-vs-eager parity tests can toggle cleanly.
[[nodiscard]] inline bool biweave_metal_graphs_enabled(bool opt_enable = true) noexcept {
  if (!opt_enable) return false;
  const char* v = std::getenv("ANNUL_BIWEAVE_NO_GRAPHS");
  return !(v != nullptr && *v != '\0' && *v != '0');
}

// Lightweight dispatch recorder that packs kernel arguments into a reusable
// PrebakedMetalSequence with the exact same push_args(...) interface as MetalBurstBuilder.
class MetalPrebakeBuilder {
 public:
  explicit MetalPrebakeBuilder(cm::PrebakedMetalSequence& seq) noexcept : seq_(seq) {}

  template <typename... Args>
  [[nodiscard]] bool push_args(
      const cm::MetalKernelInfo& k,
      uint32_t gx,
      uint32_t gy,
      uint32_t gz,
      uint32_t bx,
      uint32_t by,
      uint32_t bz,
      bool barrier,
      std::string& err,
      const Args&... args) {
    if (!k.valid()) {
      err = "MetalPrebakeBuilder: invalid kernel PSO for '" + k.name + "'";
      return false;
    }
    if (gx == 0u || gy == 0u || gz == 0u) return true;
    packer_.pack_all(args...);
    const uint32_t off = static_cast<uint32_t>(seq_.arg_blob.size());
    const uint32_t sz = static_cast<uint32_t>(packer_.size());
    seq_.arg_blob.insert(seq_.arg_blob.end(), packer_.data(), packer_.data() + sz);
    seq_.dispatches.push_back(
        cm::MetalDispatch{&k, gx, gy, gz, bx, by, bz, off, sz, barrier});
    return true;
  }

 private:
  cm::PrebakedMetalSequence& seq_;
  cm::MetalArgPacker packer_{};
};

template <typename Key, size_t kMaxEntries = 16u>
class MetalGraphCache {
 public:
  struct Entry {
    Key key{};
    cm::PrebakedMetalSequence seq{};
    uint64_t last_touch = 0u;
  };

  void clear() noexcept {
    entries_.clear();
    clock_ = 0u;
  }

  void reset_stats() noexcept {
    hits_ = 0u;
    captures_ = 0u;
  }

  [[nodiscard]] const cm::PrebakedMetalSequence* find(const Key& k) noexcept {
    for (auto& e : entries_) {
      if (e.key == k) {
        e.last_touch = ++clock_;
        ++hits_;
        return &e.seq;
      }
    }
    return nullptr;
  }

  const cm::PrebakedMetalSequence& insert(const Key& k, cm::PrebakedMetalSequence&& seq) {
    ++captures_;
    for (auto& e : entries_) {
      if (e.key == k) {
        e.seq = std::move(seq);
        e.last_touch = ++clock_;
        return e.seq;
      }
    }
    if (entries_.size() >= kMaxEntries) {
      size_t victim = 0u;
      for (size_t i = 1u; i < entries_.size(); ++i) {
        if (entries_[i].last_touch < entries_[victim].last_touch) victim = i;
      }
      entries_[victim] = Entry{k, std::move(seq), ++clock_};
      return entries_[victim].seq;
    }
    entries_.push_back(Entry{k, std::move(seq), ++clock_});
    return entries_.back().seq;
  }

  [[nodiscard]] size_t size() const noexcept { return entries_.size(); }
  [[nodiscard]] uint64_t hits() const noexcept { return hits_; }
  [[nodiscard]] uint64_t captures() const noexcept { return captures_; }

 private:
  std::vector<Entry> entries_;
  uint64_t clock_ = 0u;
  uint64_t hits_ = 0u;
  uint64_t captures_ = 0u;
};

// Shared Pre-LN Q8_0 Transformer layer encoder (defined once, composed by ViT, AuT, and AST
// across both eager MetalBurstBuilder and cached MetalPrebakeBuilder execution graphs).
template <typename Emitter>
[[nodiscard]] inline bool push_q8_transformer_layers(
    Emitter& burst,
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
// 2. Native Apple Silicon Metal GPU Biweave Projector Engine (Vision & Audio)
//    Executes fc1 (F32 or BF16 simdgroup_matrix + gelu_exact_erf) -> fc2 ->
//    WeightlessRmsNorm / LearnedGammaRmsNorm (FP32 vector gamma) 100% on GPU.
//    Supports both standalone PrebakedMetalSequence graph replay and zero-bounce
//    single-command-buffer fusion directly onto ViT / AuT scratch GPU VAs!
// ============================================================================

class BiweaveProjectorMetalEngine {
 public:
  class ScopedExternalSession {
   public:
    ScopedExternalSession(BiweaveProjectorMetalEngine& eng, int32_t num_tokens, std::string& err)
        : eng_(eng), lk_(eng.mu_), num_tokens_(num_tokens) {
      if (!eng_.loaded_ || eng_.ctx_ == nullptr) {
        err = "BiweaveProjectorMetalEngine: not loaded";
        return;
      }
      if (num_tokens <= 0) {
        ok_ = true;
        return;
      }
      ok_ = eng_.ensure_scratch(num_tokens, err);
    }

    [[nodiscard]] bool valid() const noexcept { return ok_; }
    [[nodiscard]] uint64_t scratch_gpu_addr() const noexcept {
      return eng_.scratch_slab_.gpu_addr;
    }
    [[nodiscard]] uint64_t weight_gpu_addr() const noexcept {
      return eng_.weight_slab_.gpu_addr;
    }

    template <typename Emitter>
    [[nodiscard]] bool push_dispatches_from_va(
        Emitter& burst, uint64_t src_va, std::string& err) const {
      return eng_.push_projector_dispatches(burst, src_va, num_tokens_, err);
    }

    void copy_output(std::vector<float>& out_embeds) const {
      if (num_tokens_ <= 0) {
        out_embeds.clear();
        return;
      }
      const size_t n_out =
          static_cast<size_t>(num_tokens_) * static_cast<size_t>(eng_.out_dim_);
      out_embeds.resize(n_out);
      std::memcpy(out_embeds.data(),
                  eng_.scratch_slab_.host_bytes() + eng_.sc_out_off_,
                  n_out * sizeof(float));
    }

   private:
    BiweaveProjectorMetalEngine& eng_;
    std::unique_lock<std::mutex> lk_;
    int32_t num_tokens_ = 0;
    bool ok_ = false;
  };

  BiweaveProjectorMetalEngine() = default;
  ~BiweaveProjectorMetalEngine() { unload(); }

  BiweaveProjectorMetalEngine(const BiweaveProjectorMetalEngine&) = delete;
  BiweaveProjectorMetalEngine& operator=(const BiweaveProjectorMetalEngine&) = delete;

  [[nodiscard]] bool loaded() const noexcept { return loaded_; }
  [[nodiscard]] int32_t in_dim() const noexcept { return in_dim_; }
  [[nodiscard]] int32_t out_dim() const noexcept { return out_dim_; }
  [[nodiscard]] bool use_bf16_weights() const noexcept { return use_bf16_; }
  [[nodiscard]] bool has_learned_gamma() const noexcept { return has_gamma_; }
  [[nodiscard]] uint64_t graph_hits() const noexcept { return graph_cache_.hits(); }
  [[nodiscard]] uint64_t graph_captures() const noexcept { return graph_cache_.captures(); }
  void set_enable_graphs(bool en) noexcept { enable_graphs_ = en; }

  void unload() noexcept {
    if (ctx_ != nullptr) {
      ctx_->device().free_shared(weight_slab_);
      ctx_->device().free_shared(scratch_slab_);
    }
    graph_cache_.clear();
    graph_cache_.reset_stats();
    scratch_cap_tokens_ = 0;
    loaded_ = false;
    ctx_ = nullptr;
  }

  [[nodiscard]] bool load_weights(
      BiweaveMetalContext& ctx,
      int32_t in_dim,
      int32_t out_dim,
      std::span<const float> fc1_w_f32,
      std::span<const float> fc1_b_f32,
      std::span<const float> fc2_w_f32,
      std::span<const float> fc2_b_f32,
      std::span<const float> norm_gamma_f32,
      bool apply_rms_norm,
      float norm_eps,
      bool store_weights_bf16,
      std::string& err,
      bool enable_graphs = true) {
    unload();
    if (!ctx.ready()) {
      err = "BiweaveProjectorMetalEngine: BiweaveMetalContext is not initialized";
      return false;
    }
    if (in_dim <= 0 || out_dim <= 0 ||
        fc1_w_f32.size() != static_cast<size_t>(out_dim) * static_cast<size_t>(in_dim) ||
        fc1_b_f32.size() != static_cast<size_t>(out_dim) ||
        fc2_w_f32.size() != static_cast<size_t>(out_dim) * static_cast<size_t>(out_dim) ||
        fc2_b_f32.size() != static_cast<size_t>(out_dim)) {
      err = "BiweaveProjectorMetalEngine: invalid projector matrix dimensions";
      return false;
    }
    if (!norm_gamma_f32.empty() && norm_gamma_f32.size() != static_cast<size_t>(out_dim)) {
      err = "BiweaveProjectorMetalEngine: norm_gamma size mismatch";
      return false;
    }

    std::vector<uint16_t> fc1_bf16;
    std::vector<uint16_t> fc2_bf16;
    detail::UmaWeightSlabBuilder sb;
    if (store_weights_bf16) {
      auto pack_bf16 = [](std::span<const float> src, std::vector<uint16_t>& dst) {
        dst.resize(src.size());
        for (size_t i = 0u; i < src.size(); ++i) {
          uint32_t bits = 0u;
          std::memcpy(&bits, &src[i], sizeof(uint32_t));
          if ((bits & 0x7fffffffu) > 0x7f800000u) {
            dst[i] = static_cast<uint16_t>((bits >> 16u) | 0x0040u);
          } else {
            const uint32_t rb = 0x7fffu + ((bits >> 16u) & 1u);
            dst[i] = static_cast<uint16_t>((bits + rb) >> 16u);
          }
        }
      };
      pack_bf16(fc1_w_f32, fc1_bf16);
      pack_bf16(fc2_w_f32, fc2_bf16);
      sb.add_bytes(fc1_bf16.data(), fc1_bf16.size() * sizeof(uint16_t), &fc1_w_va_);
      sb.add_bytes(fc2_bf16.data(), fc2_bf16.size() * sizeof(uint16_t), &fc2_w_va_);
    } else {
      sb.add_f32(fc1_w_f32, &fc1_w_va_);
      sb.add_f32(fc2_w_f32, &fc2_w_va_);
    }
    sb.add_f32(fc1_b_f32, &fc1_b_va_);
    sb.add_f32(fc2_b_f32, &fc2_b_va_);
    has_gamma_ = !norm_gamma_f32.empty();
    if (has_gamma_) {
      sb.add_f32(norm_gamma_f32, &gamma_va_);
    } else {
      gamma_va_ = 0ull;
    }
    if (!sb.commit(ctx.device(), weight_slab_, err)) return false;

    ctx_ = &ctx;
    in_dim_ = in_dim;
    out_dim_ = out_dim;
    apply_rms_norm_ = apply_rms_norm;
    norm_eps_ = norm_eps;
    use_bf16_ = store_weights_bf16;
    enable_graphs_ = enable_graphs;
    loaded_ = true;
    return true;
  }

  [[nodiscard]] bool forward(
      std::span<const float> x_in,
      int32_t num_tokens,
      std::vector<float>& out_embeds,
      std::string& err) {
    std::lock_guard<std::mutex> lk(mu_);
    if (!loaded_ || ctx_ == nullptr) {
      err = "BiweaveProjectorMetalEngine: not loaded";
      return false;
    }
    if (num_tokens <= 0) {
      out_embeds.clear();
      return true;
    }
    if (x_in.size() != static_cast<size_t>(num_tokens) * static_cast<size_t>(in_dim_)) {
      err = "BiweaveProjectorMetalEngine: input token shape mismatch";
      return false;
    }
    if (!ensure_scratch(num_tokens, err)) return false;

    uint8_t* s_host = scratch_slab_.host_bytes();
    const uint64_t s_gpu = scratch_slab_.gpu_addr;
    std::memcpy(s_host + sc_in_off_, x_in.data(), x_in.size() * sizeof(float));

    if (detail::biweave_metal_graphs_enabled(enable_graphs_)) {
      const cm::PrebakedMetalSequence* seq = graph_cache_.find(num_tokens);
      if (seq == nullptr) {
        cm::PrebakedMetalSequence fresh{};
        detail::MetalPrebakeBuilder rec(fresh);
        if (!push_projector_dispatches(rec, s_gpu + sc_in_off_, num_tokens, err)) return false;
        seq = &graph_cache_.insert(num_tokens, std::move(fresh));
      }
      if (!ctx_->device().replay_sequence(*seq, /*wait_completion=*/true, err)) return false;
    } else {
      cm::MetalBurstBuilder burst(ctx_->device());
      if (!burst.begin(err)) return false;
      if (!push_projector_dispatches(burst, s_gpu + sc_in_off_, num_tokens, err)) return false;
      if (!burst.submit_and_wait(err)) return false;
    }

    const size_t n_out = static_cast<size_t>(num_tokens) * static_cast<size_t>(out_dim_);
    out_embeds.resize(n_out);
    std::memcpy(out_embeds.data(), s_host + sc_out_off_, n_out * sizeof(float));
    return true;
  }

 private:
  template <typename Emitter>
  [[nodiscard]] bool push_projector_dispatches(
      Emitter& burst, uint64_t src_va, int32_t num_tokens, std::string& err) const {
    const auto& k = ctx_->kernels();
    const uint64_t s_gpu = scratch_slab_.gpu_addr;
    const cm::MetalKernelInfo& gemm_k = use_bf16_ ? *k.bf16_gemm : *k.f32_gemm;
    const uint32_t gx = detail::ceil_div(out_dim_, 64);
    const uint32_t gy = detail::ceil_div(num_tokens, 32);
    if (!burst.push_args(gemm_k, gx, gy, 1u, 128u, 1u, 1u, true, err,
                         src_va, fc1_w_va_, fc1_b_va_,
                         s_gpu + sc_mid_off_, num_tokens, out_dim_, in_dim_,
                         kEpilogueBias | kEpilogueGeluErf) ||
        !burst.push_args(gemm_k, gx, gy, 1u, 128u, 1u, 1u, true, err,
                         s_gpu + sc_mid_off_, fc2_w_va_, fc2_b_va_,
                         s_gpu + sc_out_off_, num_tokens, out_dim_, out_dim_,
                         kEpilogueBias)) {
      return false;
    }
    if (apply_rms_norm_) {
      if (!burst.push_args(*k.rmsnorm_gamma, static_cast<uint32_t>(num_tokens), 1u, 1u,
                           256u, 1u, 1u, true, err,
                           s_gpu + sc_out_off_, has_gamma_ ? gamma_va_ : uint64_t{0ull},
                           num_tokens, out_dim_, norm_eps_)) {
        return false;
      }
    }
    return true;
  }

  [[nodiscard]] bool ensure_scratch(int32_t n_tok, std::string& err) {
    if (n_tok <= scratch_cap_tokens_ && scratch_slab_.valid()) return true;
    ctx_->device().free_shared(scratch_slab_);
    graph_cache_.clear();
    const int32_t cap = std::max<int32_t>(n_tok, 64);
    size_t cur = 0u;
    auto push = [&](size_t bytes) -> size_t {
      const size_t o = cur;
      cur = detail::align256(cur + bytes);
      return o;
    };
    sc_in_off_ = push(static_cast<size_t>(cap) * static_cast<size_t>(in_dim_) * sizeof(float));
    sc_mid_off_ = push(static_cast<size_t>(cap) * static_cast<size_t>(out_dim_) * sizeof(float));
    sc_out_off_ = push(static_cast<size_t>(cap) * static_cast<size_t>(out_dim_) * sizeof(float));
    if (!ctx_->device().alloc_shared(cur, scratch_slab_, err)) return false;
    scratch_cap_tokens_ = cap;
    return true;
  }

  BiweaveMetalContext* ctx_ = nullptr;
  int32_t in_dim_ = 0;
  int32_t out_dim_ = 0;
  float norm_eps_ = 1e-5f;
  bool apply_rms_norm_ = true;
  bool has_gamma_ = false;
  bool use_bf16_ = false;
  bool enable_graphs_ = true;
  bool loaded_ = false;

  cm::MetalUmaAlloc weight_slab_{};
  uint64_t fc1_w_va_ = 0, fc1_b_va_ = 0;
  uint64_t fc2_w_va_ = 0, fc2_b_va_ = 0;
  uint64_t gamma_va_ = 0;

  cm::MetalUmaAlloc scratch_slab_{};
  detail::MetalGraphCache<int32_t, 16u> graph_cache_{};
  std::mutex mu_{};
  int32_t scratch_cap_tokens_ = 0;
  size_t sc_in_off_ = 0, sc_mid_off_ = 0, sc_out_off_ = 0;
};

// ============================================================================
// 3. Native Apple Silicon Metal GPU Q8_0 Qwen4 ViT Engine
//    Supports shape-cached PrebakedMetalSequence execution graphs AND single-CB
//    Zero-Bounce Trunk + Projector fusion (Resize + Patchify + 27L ViT + Proj).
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
  [[nodiscard]] uint64_t graph_hits() const noexcept { return graph_cache_.hits(); }
  [[nodiscard]] uint64_t graph_captures() const noexcept { return graph_cache_.captures(); }
  void set_enable_graphs(bool en) noexcept { enable_graphs_ = en; }

  void unload() noexcept {
    if (ctx_ != nullptr) {
      ctx_->device().free_shared(weight_slab_);
      ctx_->device().free_shared(scratch_slab_);
    }
    graph_cache_.clear();
    graph_cache_.reset_stats();
    layers_.clear();
    scratch_cap_patches_ = 0;
    scratch_cap_cu_ = 0;
    scratch_cap_raw_rgb_ = 0u;
    scratch_cap_tmp_rgb_ = 0u;
    loaded_ = false;
    ctx_ = nullptr;
  }

  [[nodiscard]] bool load(
      BiweaveMetalContext& ctx,
      const std::filesystem::path& path,
      std::string& err,
      const biweave_vision::BiweaveQwen4VisionConfig& cfg_in =
          biweave_vision::BiweaveQwen4VisionConfig::ForMuseGlimmer15(),
      bool enable_graphs = true) {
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
    enable_graphs_ = enable_graphs;
    loaded_ = true;
    return true;
  }

  [[nodiscard]] bool encode_trunk(
      const biweave_vision::PreprocessedBiweaveClip& clip,
      std::vector<float>& out_merged_4608,
      std::string& err) {
    if (clip.has_deferred_gpu_rgb()) {
      int32_t n_toks = 0;
      return encode_image_rgb_gpu(clip.deferred_gpu_rgb, out_merged_4608, n_toks, err,
                                  clip.deferred_max_pixels, clip.deferred_min_pixels);
    }
    return encode_clip_impl(clip, nullptr, &out_merged_4608, nullptr, err);
  }

  // Single-command-buffer Zero-Bounce Clip + Projector fusion (zero intermediate merged_4608 copy).
  [[nodiscard]] bool encode_trunk_and_project(
      const biweave_vision::PreprocessedBiweaveClip& clip,
      BiweaveProjectorMetalEngine& proj,
      std::vector<float>& out_embeds_f32,
      std::string& err) {
    if (clip.has_deferred_gpu_rgb()) {
      int32_t n_toks = 0;
      return encode_image_rgb_and_project(clip.deferred_gpu_rgb, proj, out_embeds_f32,
                                          n_toks, err, clip.deferred_max_pixels,
                                          clip.deferred_min_pixels);
    }
    return encode_clip_impl(clip, &proj, nullptr, &out_embeds_f32, err);
  }

  // Zero-CPU Image Preprocess + ViT Trunk: raw RGB F32 -> GPU bicubic resize + patchify + Q8_0 ViT.
  [[nodiscard]] bool encode_image_rgb_gpu(
      const gemma4::ImageBuffer& img,
      std::vector<float>& out_merged_4608,
      int32_t& out_num_soft_tokens,
      std::string& err,
      int64_t max_pixels_override = 0,
      int64_t min_pixels_override = 0) {
    std::span<const gemma4::ImageBuffer> one(&img, 1u);
    return encode_frames_rgb_gpu_impl(one, /*single_image=*/true, nullptr, &out_merged_4608,
                                      nullptr, out_num_soft_tokens, err,
                                      max_pixels_override, min_pixels_override);
  }

  // Zero-CPU + Zero-Bounce Image Preprocess + 27L ViT + Projector in ONE Metal command buffer!
  [[nodiscard]] bool encode_image_rgb_and_project(
      const gemma4::ImageBuffer& img,
      BiweaveProjectorMetalEngine& proj,
      std::vector<float>& out_embeds_f32,
      int32_t& out_num_soft_tokens,
      std::string& err,
      int64_t max_pixels_override = 0,
      int64_t min_pixels_override = 0) {
    std::span<const gemma4::ImageBuffer> one(&img, 1u);
    return encode_frames_rgb_gpu_impl(one, /*single_image=*/true, &proj, nullptr,
                                      &out_embeds_f32, out_num_soft_tokens, err,
                                      max_pixels_override, min_pixels_override);
  }

  // Zero-CPU Video Preprocess + ViT Trunk: raw RGB F32 frames -> GPU bicubic resize + 3D patchify + Q8_0 ViT.
  [[nodiscard]] bool encode_video_frames_rgb_gpu(
      std::span<const gemma4::ImageBuffer> frames,
      std::vector<float>& out_merged_4608,
      int32_t& out_num_soft_tokens,
      std::string& err,
      int64_t max_pixels_per_frame_override = 0) {
    const bool single_img = (frames.size() == 1u);
    return encode_frames_rgb_gpu_impl(frames, single_img, nullptr, &out_merged_4608,
                                      nullptr, out_num_soft_tokens, err,
                                      max_pixels_per_frame_override, 0);
  }

  [[nodiscard]] bool encode_video_frames_rgb_and_project(
      std::span<const gemma4::ImageBuffer> frames,
      BiweaveProjectorMetalEngine& proj,
      std::vector<float>& out_embeds_f32,
      int32_t& out_num_soft_tokens,
      std::string& err,
      int64_t max_pixels_per_frame_override = 0) {
    const bool single_img = (frames.size() == 1u);
    return encode_frames_rgb_gpu_impl(frames, single_img, &proj, nullptr,
                                      &out_embeds_f32, out_num_soft_tokens, err,
                                      max_pixels_per_frame_override, 0);
  }

 private:
  struct VitGraphKey {
    uint8_t mode = 0u;  // 0 = clip_patches, 1 = rgb_resize_patchify
    uint8_t single_img = 0u;
    int32_t S = 0;
    int32_t num_segs = 0;
    int32_t src_w = 0;
    int32_t src_h = 0;
    int32_t target_w = 0;
    int32_t target_h = 0;
    int32_t grid_t = 0;
    int32_t n_frames = 0;
    uint64_t proj_scratch_va = 0ull;
    uint64_t proj_weight_va = 0ull;

    [[nodiscard]] bool operator==(const VitGraphKey& o) const noexcept {
      return mode == o.mode && single_img == o.single_img && S == o.S &&
             num_segs == o.num_segs && src_w == o.src_w && src_h == o.src_h &&
             target_w == o.target_w && target_h == o.target_h &&
             grid_t == o.grid_t && n_frames == o.n_frames &&
             proj_scratch_va == o.proj_scratch_va && proj_weight_va == o.proj_weight_va;
    }
  };

  template <typename Emitter>
  [[nodiscard]] bool push_vit_trunk_dispatches(
      Emitter& burst,
      int32_t S,
      bool single_image_fast_path,
      int32_t num_segs,
      std::string& err) {
    const auto& k = ctx_->kernels();
    const int32_t D = cfg_.hidden_size;
    const uint64_t s_gpu = scratch_slab_.gpu_addr;
    if (single_image_fast_path) {
      if (!burst.push_args(*k.f32_gemm, detail::ceil_div(D, 64), detail::ceil_div(S, 32), 1u,
                           128u, 1u, 1u, true, err,
                           s_gpu + sc_patches_off_, patch_embed_2d_va_, patch_embed_b_va_,
                           s_gpu + sc_hidden_off_, S, D, cfg_.patch_dim_2d(), kEpilogueBias)) {
        return false;
      }
    } else {
      if (!burst.push_args(*k.bf16_gemm, detail::ceil_div(D, 64), detail::ceil_div(S, 32), 1u,
                           128u, 1u, 1u, true, err,
                           s_gpu + sc_patches_off_, patch_embed_3d_va_, patch_embed_b_va_,
                           s_gpu + sc_hidden_off_, S, D, cfg_.patch_dim_3d(), kEpilogueBias)) {
        return false;
      }
    }
    if (!burst.push_args(*k.add_pos_bilinear, detail::ceil_div(D, 256), static_cast<uint32_t>(S), 1u,
                         256u, 1u, 1u, true, err,
                         s_gpu + sc_hidden_off_, pos_embed_va_,
                         s_gpu + sc_pos_idx_off_, s_gpu + sc_pos_w_off_, S, D)) {
      return false;
    }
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
    ta.num_segs = num_segs;
    ta.ln_eps = cfg_.layer_norm_eps;
    ta.gelu_flag = kEpilogueGeluTanh;
    ta.use_rope = true;
    if (!detail::push_q8_transformer_layers(burst, k, layers_, ta, err)) return false;
    return burst.push_args(*k.layernorm, static_cast<uint32_t>(S), 1u, 1u, 256u, 1u, 1u, true, err,
                           s_gpu + sc_hidden_off_, merger_norm_w_va_, merger_norm_b_va_,
                           s_gpu + sc_out_off_, S, D, cfg_.layer_norm_eps);
  }

  template <typename Emitter>
  [[nodiscard]] bool push_rgb_resize_dispatches(
      Emitter& burst,
      int32_t src_w,
      int32_t src_h,
      int32_t target_w,
      int32_t target_h,
      int32_t grid_t,
      size_t n_frames,
      bool single_image,
      std::string& err) {
    const auto& k = ctx_->kernels();
    const uint64_t s_gpu = scratch_slab_.gpu_addr;
    const size_t one_src_bytes =
        static_cast<size_t>(src_w) * static_cast<size_t>(src_h) * 3u * sizeof(float);
    const size_t one_tmp_bytes =
        static_cast<size_t>(src_h) * static_cast<size_t>(target_w) * 3u * sizeof(float);
    const uint32_t gx_h = detail::ceil_div(target_w, 16);
    const uint32_t gy_h = detail::ceil_div(src_h, 16);
    const uint32_t gx_v = detail::ceil_div(target_w, 16);
    const uint32_t gy_v = detail::ceil_div(target_h, 16);
    const float inv_s0 = 1.0f / cfg_.image_std[0];
    const float inv_s1 = 1.0f / cfg_.image_std[1];
    const float inv_s2 = 1.0f / cfg_.image_std[2];

    for (int32_t t = 0; t < grid_t; ++t) {
      const size_t f0_idx = single_image ? 0u : static_cast<size_t>(t * 2);
      const size_t f1_idx = single_image ? 0u : std::min<size_t>(f0_idx + 1u, n_frames - 1u);
      const uint64_t src0_va = s_gpu + sc_raw_rgb_off_ + f0_idx * one_src_bytes;
      const uint64_t tmp0_va = s_gpu + sc_tmp_rgb_off_;
      if (!burst.push_args(*k.resize_h, gx_h, gy_h, 1u, 16u, 16u, 1u, true, err,
                           src0_va, tmp0_va, src_w, src_h, target_w, int32_t{1})) {
        return false;
      }
      uint64_t tmp1_va = 0ull;
      if (!single_image) {
        if (f1_idx != f0_idx) {
          const uint64_t src1_va = s_gpu + sc_raw_rgb_off_ + f1_idx * one_src_bytes;
          tmp1_va = s_gpu + sc_tmp_rgb_off_ + one_tmp_bytes;
          if (!burst.push_args(*k.resize_h, gx_h, gy_h, 1u, 16u, 16u, 1u, true, err,
                               src1_va, tmp1_va, src_w, src_h, target_w, int32_t{1})) {
            return false;
          }
        } else {
          tmp1_va = tmp0_va;
        }
      }
      const uint64_t out2d_va = single_image ? (s_gpu + sc_patches_off_) : 0ull;
      const uint64_t out3d_va = single_image ? 0ull : (s_gpu + sc_patches_off_);
      if (!burst.push_args(*k.resize_v_patchify, gx_v, gy_v, 1u, 16u, 16u, 1u, true, err,
                           tmp0_va, tmp1_va, out2d_va, out3d_va, uint64_t{0ull},
                           src_h, target_w, target_h, t,
                           cfg_.patch_size, cfg_.spatial_merge_size, int32_t{1},
                           cfg_.image_mean[0], cfg_.image_mean[1], cfg_.image_mean[2],
                           inv_s0, inv_s1, inv_s2)) {
        return false;
      }
    }
    return true;
  }

  [[nodiscard]] bool encode_clip_impl(
      const biweave_vision::PreprocessedBiweaveClip& clip,
      BiweaveProjectorMetalEngine* opt_proj,
      std::vector<float>* out_merged_4608,
      std::vector<float>* out_proj_embeds,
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
    const int32_t num_soft_tokens = S / cfg_.merge_area();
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

    const int32_t num_segs = static_cast<int32_t>(sched.cu_seqlens.size()) - 1;
    std::optional<BiweaveProjectorMetalEngine::ScopedExternalSession> proj_sess;
    if (opt_proj != nullptr) {
      proj_sess.emplace(*opt_proj, num_soft_tokens, err);
      if (!proj_sess->valid()) return false;
    }

    auto emit_all = [&](auto& builder) -> bool {
      if (!push_vit_trunk_dispatches(builder, S, clip.is_single_image_fast_path, num_segs, err)) {
        return false;
      }
      if (proj_sess.has_value()) {
        // ViT patches are already laid out in (t, bh, bw, mh, mw) merge-block order, so
        // 4 contiguous [1152] patches form 1 contiguous [4608] projector input row directly!
        if (!proj_sess->push_dispatches_from_va(builder, s_gpu + sc_out_off_, err)) return false;
      }
      return true;
    };

    if (detail::biweave_metal_graphs_enabled(enable_graphs_)) {
      VitGraphKey gk{};
      gk.mode = 0u;
      gk.single_img = clip.is_single_image_fast_path ? 1u : 0u;
      gk.S = S;
      gk.num_segs = num_segs;
      if (proj_sess.has_value()) {
        gk.proj_scratch_va = proj_sess->scratch_gpu_addr();
        gk.proj_weight_va = proj_sess->weight_gpu_addr();
      }
      const cm::PrebakedMetalSequence* seq = graph_cache_.find(gk);
      if (seq == nullptr) {
        cm::PrebakedMetalSequence fresh{};
        detail::MetalPrebakeBuilder rec(fresh);
        if (!emit_all(rec)) return false;
        seq = &graph_cache_.insert(gk, std::move(fresh));
      }
      if (!ctx_->device().replay_sequence(*seq, /*wait_completion=*/true, err)) return false;
    } else {
      cm::MetalBurstBuilder burst(ctx_->device());
      if (!burst.begin(err)) return false;
      if (!emit_all(burst)) return false;
      if (!burst.submit_and_wait(err)) return false;
    }

    if (proj_sess.has_value() && out_proj_embeds != nullptr) {
      proj_sess->copy_output(*out_proj_embeds);
    }
    if (out_merged_4608 != nullptr) {
      const size_t n_out = static_cast<size_t>(S) * static_cast<size_t>(D);
      out_merged_4608->resize(n_out);
      std::memcpy(out_merged_4608->data(), s_host + sc_out_off_, n_out * sizeof(float));
    }
    return true;
  }

  [[nodiscard]] bool encode_frames_rgb_gpu_impl(
      std::span<const gemma4::ImageBuffer> frames,
      bool single_image,
      BiweaveProjectorMetalEngine* opt_proj,
      std::vector<float>* out_merged_4608,
      std::vector<float>* out_proj_embeds,
      int32_t& out_num_soft_tokens,
      std::string& err,
      int64_t max_pixels_override,
      int64_t min_pixels_override) {
    std::lock_guard<std::mutex> lk(encode_mu_);
    if (!loaded_ || ctx_ == nullptr) {
      err = "BiweaveQwen4MetalQ8Engine: engine is not loaded";
      return false;
    }
    if (frames.empty()) {
      err = "BiweaveQwen4MetalQ8Engine: empty frame list";
      return false;
    }
    const uint32_t src_w = frames[0].width;
    const uint32_t src_h = frames[0].height;
    if (src_w == 0u || src_h == 0u) {
      err = "BiweaveQwen4MetalQ8Engine: invalid 0x0 image";
      return false;
    }
    for (const auto& f : frames) {
      if (f.width != src_w || f.height != src_h ||
          f.rgb_f32.size() != static_cast<size_t>(src_w) * src_h * 3u) {
        err = "BiweaveQwen4MetalQ8Engine: mismatched or malformed RGB frame buffer";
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
    const size_t n_frames_upload = single_image ? 1u : frames.size();
    const size_t raw_rgb_floats = n_frames_upload * static_cast<size_t>(src_w) * src_h * 3u;
    const size_t tmp_rgb_floats = (single_image ? 1u : 2u) * static_cast<size_t>(src_h) *
                                  static_cast<size_t>(target_w) * 3u;
    if (!ensure_scratch(S, static_cast<int32_t>(sched.cu_seqlens.size()), err,
                        raw_rgb_floats, tmp_rgb_floats)) {
      return false;
    }

    uint8_t* s_host = scratch_slab_.host_bytes();
    const uint64_t s_gpu = scratch_slab_.gpu_addr;
    const size_t one_src_bytes = static_cast<size_t>(src_w) * src_h * 3u * sizeof(float);
    for (size_t fi = 0u; fi < n_frames_upload; ++fi) {
      std::memcpy(s_host + sc_raw_rgb_off_ + fi * one_src_bytes,
                  frames[fi].rgb_f32.data(), one_src_bytes);
    }
    std::memcpy(s_host + sc_pos_idx_off_, sched.pos_idx.data(), sched.pos_idx.size() * sizeof(int32_t));
    std::memcpy(s_host + sc_pos_w_off_, sched.pos_w.data(), sched.pos_w.size() * sizeof(float));
    std::memcpy(s_host + sc_rope_cos_off_, sched.rope_cos.data(), sched.rope_cos.size() * sizeof(float));
    std::memcpy(s_host + sc_rope_sin_off_, sched.rope_sin.data(), sched.rope_sin.size() * sizeof(float));
    std::memcpy(s_host + sc_cu_off_, sched.cu_seqlens.data(), sched.cu_seqlens.size() * sizeof(int32_t));

    const int32_t num_segs = static_cast<int32_t>(sched.cu_seqlens.size()) - 1;
    std::optional<BiweaveProjectorMetalEngine::ScopedExternalSession> proj_sess;
    if (opt_proj != nullptr) {
      proj_sess.emplace(*opt_proj, out_num_soft_tokens, err);
      if (!proj_sess->valid()) return false;
    }

    auto emit_all = [&](auto& builder) -> bool {
      if (!push_rgb_resize_dispatches(builder, static_cast<int32_t>(src_w),
                                      static_cast<int32_t>(src_h), target_w, target_h,
                                      grid_t, frames.size(), single_image, err)) {
        return false;
      }
      if (!push_vit_trunk_dispatches(builder, S, single_image, num_segs, err)) {
        return false;
      }
      if (proj_sess.has_value()) {
        if (!proj_sess->push_dispatches_from_va(builder, s_gpu + sc_out_off_, err)) return false;
      }
      return true;
    };

    if (detail::biweave_metal_graphs_enabled(enable_graphs_)) {
      VitGraphKey gk{};
      gk.mode = 1u;
      gk.single_img = single_image ? 1u : 0u;
      gk.S = S;
      gk.num_segs = num_segs;
      gk.src_w = static_cast<int32_t>(src_w);
      gk.src_h = static_cast<int32_t>(src_h);
      gk.target_w = target_w;
      gk.target_h = target_h;
      gk.grid_t = grid_t;
      gk.n_frames = static_cast<int32_t>(frames.size());
      if (proj_sess.has_value()) {
        gk.proj_scratch_va = proj_sess->scratch_gpu_addr();
        gk.proj_weight_va = proj_sess->weight_gpu_addr();
      }
      const cm::PrebakedMetalSequence* seq = graph_cache_.find(gk);
      if (seq == nullptr) {
        cm::PrebakedMetalSequence fresh{};
        detail::MetalPrebakeBuilder rec(fresh);
        if (!emit_all(rec)) return false;
        seq = &graph_cache_.insert(gk, std::move(fresh));
      }
      if (!ctx_->device().replay_sequence(*seq, /*wait_completion=*/true, err)) return false;
    } else {
      cm::MetalBurstBuilder burst(ctx_->device());
      if (!burst.begin(err)) return false;
      if (!emit_all(burst)) return false;
      if (!burst.submit_and_wait(err)) return false;
    }

    if (proj_sess.has_value() && out_proj_embeds != nullptr) {
      proj_sess->copy_output(*out_proj_embeds);
    }
    if (out_merged_4608 != nullptr) {
      const size_t n_out = static_cast<size_t>(S) * static_cast<size_t>(cfg_.hidden_size);
      out_merged_4608->resize(n_out);
      std::memcpy(out_merged_4608->data(), s_host + sc_out_off_, n_out * sizeof(float));
    }
    return true;
  }

  [[nodiscard]] bool ensure_scratch(
      int32_t S,
      int32_t cu_len,
      std::string& err,
      size_t raw_rgb_floats = 0u,
      size_t tmp_rgb_floats = 0u) {
    if (S <= scratch_cap_patches_ && cu_len <= scratch_cap_cu_ &&
        raw_rgb_floats <= scratch_cap_raw_rgb_ && tmp_rgb_floats <= scratch_cap_tmp_rgb_ &&
        scratch_slab_.valid()) {
      return true;
    }
    ctx_->device().free_shared(scratch_slab_);
    graph_cache_.clear();
    const int32_t cap_s = std::max<int32_t>({S, scratch_cap_patches_, 64});
    const int32_t cap_cu = std::max<int32_t>({cu_len, scratch_cap_cu_, 16});
    const size_t cap_raw = std::max<size_t>({raw_rgb_floats, scratch_cap_raw_rgb_, 16u});
    const size_t cap_tmp = std::max<size_t>({tmp_rgb_floats, scratch_cap_tmp_rgb_, 16u});
    const size_t D = static_cast<size_t>(cfg_.hidden_size);
    const size_t F = static_cast<size_t>(f_pad_);

    size_t cur = 0u;
    auto push = [&](size_t bytes) -> size_t {
      const size_t o = cur;
      cur = detail::align256(cur + bytes);
      return o;
    };
    sc_raw_rgb_off_ = push(cap_raw * sizeof(float));
    sc_tmp_rgb_off_ = push(cap_tmp * sizeof(float));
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
    scratch_cap_raw_rgb_ = cap_raw;
    scratch_cap_tmp_rgb_ = cap_tmp;
    return true;
  }

  BiweaveMetalContext* ctx_ = nullptr;
  biweave_vision::BiweaveQwen4VisionConfig cfg_{};
  int32_t f_pad_ = 0;
  bool enable_graphs_ = true;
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
  detail::MetalGraphCache<VitGraphKey, 16u> graph_cache_{};
  std::mutex encode_mu_{};
  int32_t scratch_cap_patches_ = 0;
  int32_t scratch_cap_cu_ = 0;
  size_t scratch_cap_raw_rgb_ = 0u;
  size_t scratch_cap_tmp_rgb_ = 0u;
  size_t sc_raw_rgb_off_ = 0, sc_tmp_rgb_off_ = 0;
  size_t sc_patches_off_ = 0, sc_hidden_off_ = 0, sc_norm_off_ = 0;
  size_t sc_q_off_ = 0, sc_k_off_ = 0, sc_v_off_ = 0, sc_ctx_off_ = 0;
  size_t sc_ffn_off_ = 0, sc_out_off_ = 0;
  size_t sc_pos_idx_off_ = 0, sc_pos_w_off_ = 0;
  size_t sc_rope_cos_off_ = 0, sc_rope_sin_off_ = 0, sc_cu_off_ = 0;
};

// ============================================================================
// 4. Native Apple Silicon Metal GPU Q8_0 Qwen3-ASR AuT Engine
//    Strict 393-tensor trunk stopping at ln_post ([N, 1024]); optional proj1/proj2 ignored.
//    Uses capacity-bucketed invariant scratch offsets + PrebakedMetalSequence graph replay
//    AND single-command-buffer Zero-Bounce STFT + Mel + AuT + Projector fusion!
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
  [[nodiscard]] uint64_t graph_hits() const noexcept { return graph_cache_.hits(); }
  [[nodiscard]] uint64_t graph_captures() const noexcept { return graph_cache_.captures(); }
  void set_enable_graphs(bool en) noexcept { enable_graphs_ = en; }

  void unload() noexcept {
    if (ctx_ != nullptr) {
      ctx_->device().free_shared(weight_slab_);
      ctx_->device().free_shared(scratch_slab_);
    }
    graph_cache_.clear();
    graph_cache_.reset_stats();
    layers_.clear();
    cap_pcm_ = 0u;
    cap_mel_ = 0;
    cap_b_ = 0;
    cap_t0_ = 0;
    cap_n_ = 0;
    cap_cu_ = 0;
    loaded_ = false;
    ctx_ = nullptr;
  }

  [[nodiscard]] bool load(
      BiweaveMetalContext& ctx,
      const std::filesystem::path& path,
      std::string& err,
      const biweave_audio::BiweaveQwen3AudioConfig& cfg_in =
          biweave_audio::BiweaveQwen3AudioConfig::ForMuseGlimmer15(),
      bool enable_graphs = true) {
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

    const auto stft_tabs = biweave_audio::build_whisper_stft_tables_f32(cfg_);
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
    sb.add_f32(stft_tabs.w_cos, &stft_w_cos_va_);
    sb.add_f32(stft_tabs.w_sin, &stft_w_sin_va_);
    sb.add_f32(stft_tabs.mel_filters, &stft_mel_filters_va_);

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
    enable_graphs_ = enable_graphs;
    loaded_ = true;
    return true;
  }

  // Zero-CPU Audio Preprocess + AuT Trunk: 16 kHz PCM -> GPU STFT + Whisper-128 Mel + Q8_0 AuT.
  [[nodiscard]] bool forward_pcm_16khz_gpu(
      std::span<const float> pcm_16khz,
      std::vector<float>& out_tokens_1024,
      int32_t& out_num_tokens,
      std::string& err) {
    if (pcm_16khz.empty()) {
      out_tokens_1024.clear();
      out_num_tokens = 0;
      return true;
    }
    const int32_t pad = cfg_.n_fft / 2;
    const int32_t n_samples = static_cast<int32_t>(pcm_16khz.size());
    const int32_t mel_frames =
        std::max<int32_t>(1, (n_samples + 2 * pad - cfg_.n_fft) / cfg_.hop_length);
    return forward_impl(pcm_16khz, std::span<const float>{}, mel_frames,
                        nullptr, &out_tokens_1024, nullptr, out_num_tokens, err);
  }

  // Zero-CPU + Zero-Bounce Audio Preprocess + 24L AuT + Projector in ONE Metal command buffer!
  [[nodiscard]] bool forward_pcm_16khz_and_project(
      std::span<const float> pcm_16khz,
      BiweaveProjectorMetalEngine& proj,
      std::vector<float>& out_embeds_f32,
      int32_t& out_num_tokens,
      std::string& err) {
    if (pcm_16khz.empty()) {
      out_embeds_f32.clear();
      out_num_tokens = 0;
      return true;
    }
    const int32_t pad = cfg_.n_fft / 2;
    const int32_t n_samples = static_cast<int32_t>(pcm_16khz.size());
    const int32_t mel_frames =
        std::max<int32_t>(1, (n_samples + 2 * pad - cfg_.n_fft) / cfg_.hop_length);
    return forward_impl(pcm_16khz, std::span<const float>{}, mel_frames,
                        &proj, nullptr, &out_embeds_f32, out_num_tokens, err);
  }

  [[nodiscard]] bool forward(
      std::span<const float> log_mel_128_by_t,
      int32_t mel_frames,
      std::vector<float>& out_tokens_1024,
      int32_t& out_num_tokens,
      std::string& err) {
    if (mel_frames <= 0 ||
        log_mel_128_by_t.size() !=
            static_cast<size_t>(cfg_.num_mel_bins) * static_cast<size_t>(mel_frames)) {
      err = "BiweaveQwen3AudioMetalQ8Engine: invalid mel spectrogram dimensions";
      return false;
    }
    return forward_impl(std::span<const float>{}, log_mel_128_by_t, mel_frames,
                        nullptr, &out_tokens_1024, nullptr, out_num_tokens, err);
  }

 private:
  struct AutGraphKey {
    uint8_t gpu_mel = 0u;
    int32_t n_samples = 0;
    int32_t mel_frames = 0;
    int32_t B = 0;
    int32_t T0 = 0;
    int32_t N = 0;
    int32_t num_segs = 0;
    uint64_t proj_scratch_va = 0ull;
    uint64_t proj_weight_va = 0ull;

    [[nodiscard]] bool operator==(const AutGraphKey& o) const noexcept {
      return gpu_mel == o.gpu_mel && n_samples == o.n_samples &&
             mel_frames == o.mel_frames && B == o.B && T0 == o.T0 &&
             N == o.N && num_segs == o.num_segs &&
             proj_scratch_va == o.proj_scratch_va &&
             proj_weight_va == o.proj_weight_va;
    }
  };

  [[nodiscard]] bool ensure_scratch(
      size_t req_pcm, int32_t req_mel, int32_t req_b, int32_t req_t0,
      int32_t req_n, int32_t req_cu, std::string& err) {
    if (req_pcm <= cap_pcm_ && req_mel <= cap_mel_ && req_b <= cap_b_ &&
        req_t0 <= cap_t0_ && req_n <= cap_n_ && req_cu <= cap_cu_ &&
        scratch_slab_.valid()) {
      return true;
    }
    ctx_->device().free_shared(scratch_slab_);
    graph_cache_.clear();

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
    sc_mel_off_ = push(static_cast<size_t>(F0) * static_cast<size_t>(n_mel) * sizeof(float));
    sc_fmax_off_ = push(static_cast<size_t>(n_mel) * sizeof(float));
    sc_cstarts_off_ = push(static_cast<size_t>(n_b) * sizeof(int32_t));
    sc_clens_off_ = push(static_cast<size_t>(n_b) * sizeof(int32_t));
    sc_x0_off_ = push(static_cast<size_t>(n_b) * F0 * n_t0 * sizeof(float));
    const size_t col_max_elems = std::max<size_t>({
        static_cast<size_t>(n_b) * F1 * T1 * 9u,
        static_cast<size_t>(n_b) * F2 * T2 * static_cast<size_t>(C) * 9u,
        static_cast<size_t>(n_b) * F3 * T3 * static_cast<size_t>(C) * 9u,
    });
    sc_col_off_ = push(col_max_elems * sizeof(float));
    sc_c_nhwc_off_ = push(static_cast<size_t>(n_b) * F1 * T1 * static_cast<size_t>(C) * sizeof(float));
    sc_c_nchw_off_ = push(static_cast<size_t>(n_b) * F1 * T1 * static_cast<size_t>(C) * sizeof(float));
    sc_flat_off_ = push(static_cast<size_t>(n_tok) * static_cast<size_t>(CF) * sizeof(float));
    sc_hidden_off_ = push(static_cast<size_t>(n_tok) * static_cast<size_t>(D) * sizeof(float));
    sc_norm_off_ = push(static_cast<size_t>(n_tok) * static_cast<size_t>(D) * sizeof(float));
    sc_q_off_ = push(static_cast<size_t>(n_tok) * static_cast<size_t>(D) * sizeof(float));
    sc_k_off_ = push(static_cast<size_t>(n_tok) * static_cast<size_t>(D) * sizeof(float));
    sc_v_off_ = push(static_cast<size_t>(n_tok) * static_cast<size_t>(D) * sizeof(float));
    sc_ctx_off_ = push(static_cast<size_t>(n_tok) * static_cast<size_t>(D) * sizeof(float));
    sc_ffn_off_ = push(static_cast<size_t>(n_tok) * static_cast<size_t>(FFN) * sizeof(float));
    sc_out_off_ = push(static_cast<size_t>(n_tok) * static_cast<size_t>(D) * sizeof(float));
    sc_tok_chunk_off_ = push(static_cast<size_t>(n_tok) * sizeof(int32_t));
    sc_tok_t_off_ = push(static_cast<size_t>(n_tok) * sizeof(int32_t));
    sc_cu_off_ = push(static_cast<size_t>(n_cu) * sizeof(int32_t));

    if (!ctx_->device().alloc_shared(cur, scratch_slab_, err)) return false;
    cap_pcm_ = n_pcm;
    cap_mel_ = n_mel;
    cap_b_ = n_b;
    cap_t0_ = n_t0;
    cap_n_ = n_tok;
    cap_cu_ = n_cu;
    return true;
  }

  template <typename Emitter>
  [[nodiscard]] bool push_aut_dispatches(
      Emitter& burst,
      bool gpu_mel,
      int32_t n_samples,
      int32_t mel_frames,
      int32_t B,
      int32_t T0,
      int32_t N,
      int32_t num_segs,
      std::string& err) {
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
    const auto& k = ctx_->kernels();
    const uint64_t s_gpu = scratch_slab_.gpu_addr;

    if (gpu_mel) {
      if (!burst.push_args(*k.whisper_stft_mel, static_cast<uint32_t>(mel_frames), 1u, 1u,
                           256u, 1u, 1u, true, err,
                           s_gpu + sc_pcm_off_, stft_w_cos_va_, stft_w_sin_va_, stft_mel_filters_va_,
                           s_gpu + sc_mel_off_, s_gpu + sc_fmax_off_, n_samples, mel_frames, F0) ||
          !burst.push_args(*k.whisper_logmel_norm, detail::ceil_div(F0 * mel_frames, 256), 1u, 1u,
                           256u, 1u, 1u, true, err,
                           s_gpu + sc_mel_off_, s_gpu + sc_fmax_off_, mel_frames, F0)) {
        return false;
      }
    }
    if (!burst.push_args(*k.pack_mel_chunks, detail::ceil_div(T0, 64), static_cast<uint32_t>(F0),
                         static_cast<uint32_t>(B), 64u, 1u, 1u, true, err,
                         s_gpu + sc_mel_off_, s_gpu + sc_cstarts_off_, s_gpu + sc_clens_off_,
                         s_gpu + sc_x0_off_, B, F0, T0, mel_frames)) {
      return false;
    }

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
                           src_va, s_gpu + sc_col_off_, B, c_in, h_in, w_in, h_out, w_out)) {
        return false;
      }
      if (!burst.push_args(*k.f32_gemm, detail::ceil_div(c_out, 64), detail::ceil_div(M_hw, 32), 1u,
                           128u, 1u, 1u, true, err,
                           s_gpu + sc_col_off_, w_va, b_va, dst_nhwc_va,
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

    if (!push_conv2d(s_gpu + sc_x0_off_, conv1_w_va_, conv1_b_va_,
                     s_gpu + sc_c_nhwc_off_, s_gpu + sc_c_nchw_off_,
                     1, C, F0, T0, F1, T1, true) ||
        !push_conv2d(s_gpu + sc_c_nchw_off_, conv2_w_va_, conv2_b_va_,
                     s_gpu + sc_c_nhwc_off_, s_gpu + sc_c_nchw_off_,
                     C, C, F1, T1, F2, T2, true) ||
        !push_conv2d(s_gpu + sc_c_nchw_off_, conv3_w_va_, conv3_b_va_,
                     s_gpu + sc_c_nhwc_off_, 0u,
                     C, C, F2, T2, F3, T3, false)) {
      return false;
    }

    if (!burst.push_args(*k.aut_unpad, detail::ceil_div(CF, 256), static_cast<uint32_t>(N), 1u,
                         256u, 1u, 1u, true, err,
                         s_gpu + sc_c_nhwc_off_, s_gpu + sc_tok_chunk_off_, s_gpu + sc_tok_t_off_,
                         s_gpu + sc_flat_off_, N, F3, T3, C) ||
        !burst.push_args(*k.q8_gemm, detail::ceil_div(D, 64), detail::ceil_div(N, 32), 1u,
                         128u, 1u, 1u, true, err,
                         s_gpu + sc_flat_off_, conv_out_w_va_, uint64_t{0u},
                         s_gpu + sc_hidden_off_, N, D, CF, kEpilogueNone, int32_t{0}) ||
        !burst.push_args(*k.aut_add_pos, detail::ceil_div(D, 256), static_cast<uint32_t>(N), 1u,
                         256u, 1u, 1u, true, err,
                         s_gpu + sc_hidden_off_, pos_table_va_, s_gpu + sc_tok_t_off_, N, D)) {
      return false;
    }

    detail::MetalTransformerRunArgs ta{};
    ta.hidden_va = s_gpu + sc_hidden_off_;
    ta.norm_va = s_gpu + sc_norm_off_;
    ta.q_va = s_gpu + sc_q_off_;
    ta.k_va = s_gpu + sc_k_off_;
    ta.v_va = s_gpu + sc_v_off_;
    ta.ctx_va = s_gpu + sc_ctx_off_;
    ta.ffn_va = s_gpu + sc_ffn_off_;
    ta.cu_seqlens_va = s_gpu + sc_cu_off_;
    ta.S = N;
    ta.D = D;
    ta.F = FFN;
    ta.H = cfg_.encoder_attention_heads;
    ta.HD = cfg_.head_dim();
    ta.num_segs = num_segs;
    ta.ln_eps = cfg_.layer_norm_eps;
    ta.gelu_flag = kEpilogueGeluErf;
    ta.use_rope = false;
    if (!detail::push_q8_transformer_layers(burst, k, layers_, ta, err)) return false;

    return burst.push_args(*k.layernorm, static_cast<uint32_t>(N), 1u, 1u, 256u, 1u, 1u, true, err,
                           s_gpu + sc_hidden_off_, ln_post_w_va_, ln_post_b_va_,
                           s_gpu + sc_out_off_, N, D, cfg_.layer_norm_eps);
  }

  [[nodiscard]] bool forward_impl(
      std::span<const float> pcm_16khz,
      std::span<const float> log_mel_128_by_t,
      int32_t mel_frames,
      BiweaveProjectorMetalEngine* opt_proj,
      std::vector<float>* out_tokens_1024,
      std::vector<float>* out_proj_embeds,
      int32_t& out_num_tokens,
      std::string& err) {
    std::lock_guard<std::mutex> lk(encode_mu_);
    if (!loaded_ || ctx_ == nullptr) {
      err = "BiweaveQwen3AudioMetalQ8Engine: engine is not loaded";
      return false;
    }
    const bool gpu_mel = !pcm_16khz.empty();
    const auto plan = biweave_audio::build_biweave_audio_chunk_plan(mel_frames, cfg_);
    const int32_t B = plan.num_chunks;
    const int32_t T0 = plan.max_chunk_mel;
    const int32_t N = plan.total_out_tokens;
    const int32_t D = cfg_.d_model;
    const int32_t num_segs = static_cast<int32_t>(plan.cu_seqlens.size()) - 1;

    if (!ensure_scratch(pcm_16khz.size(), mel_frames, B, T0, N,
                        static_cast<int32_t>(plan.cu_seqlens.size()), err)) {
      return false;
    }

    uint8_t* s_host = scratch_slab_.host_bytes();
    const uint64_t s_gpu = scratch_slab_.gpu_addr;
    if (gpu_mel) {
      std::memcpy(s_host + sc_pcm_off_, pcm_16khz.data(), pcm_16khz.size() * sizeof(float));
    } else {
      std::memcpy(s_host + sc_mel_off_, log_mel_128_by_t.data(),
                  log_mel_128_by_t.size() * sizeof(float));
    }

    int32_t* cstarts = reinterpret_cast<int32_t*>(s_host + sc_cstarts_off_);
    int32_t* clens = reinterpret_cast<int32_t*>(s_host + sc_clens_off_);
    int32_t cursor = 0;
    for (int32_t b = 0; b < B; ++b) {
      cstarts[b] = cursor;
      clens[b] = plan.chunk_mel_lens[static_cast<size_t>(b)];
      cursor += clens[b];
    }

    int32_t* tok_chunk = reinterpret_cast<int32_t*>(s_host + sc_tok_chunk_off_);
    int32_t* tok_t = reinterpret_cast<int32_t*>(s_host + sc_tok_t_off_);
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
    std::memcpy(s_host + sc_cu_off_, plan.cu_seqlens.data(),
                plan.cu_seqlens.size() * sizeof(int32_t));

    std::optional<BiweaveProjectorMetalEngine::ScopedExternalSession> proj_sess;
    if (opt_proj != nullptr) {
      proj_sess.emplace(*opt_proj, N, err);
      if (!proj_sess->valid()) return false;
    }

    const int32_t n_samples = static_cast<int32_t>(pcm_16khz.size());
    auto emit_all = [&](auto& builder) -> bool {
      if (!push_aut_dispatches(builder, gpu_mel, n_samples, mel_frames,
                               B, T0, N, num_segs, err)) {
        return false;
      }
      if (proj_sess.has_value()) {
        if (!proj_sess->push_dispatches_from_va(builder, s_gpu + sc_out_off_, err)) return false;
      }
      return true;
    };

    if (detail::biweave_metal_graphs_enabled(enable_graphs_)) {
      AutGraphKey gk{};
      gk.gpu_mel = gpu_mel ? 1u : 0u;
      gk.n_samples = gpu_mel ? n_samples : 0;
      gk.mel_frames = mel_frames;
      gk.B = B;
      gk.T0 = T0;
      gk.N = N;
      gk.num_segs = num_segs;
      if (proj_sess.has_value()) {
        gk.proj_scratch_va = proj_sess->scratch_gpu_addr();
        gk.proj_weight_va = proj_sess->weight_gpu_addr();
      }
      const cm::PrebakedMetalSequence* seq = graph_cache_.find(gk);
      if (seq == nullptr) {
        cm::PrebakedMetalSequence fresh{};
        detail::MetalPrebakeBuilder rec(fresh);
        if (!emit_all(rec)) return false;
        seq = &graph_cache_.insert(gk, std::move(fresh));
      }
      if (!ctx_->device().replay_sequence(*seq, /*wait_completion=*/true, err)) return false;
    } else {
      cm::MetalBurstBuilder burst(ctx_->device());
      if (!burst.begin(err)) return false;
      if (!emit_all(burst)) return false;
      if (!burst.submit_and_wait(err)) return false;
    }

    out_num_tokens = N;
    if (proj_sess.has_value() && out_proj_embeds != nullptr) {
      proj_sess->copy_output(*out_proj_embeds);
    }
    if (out_tokens_1024 != nullptr) {
      out_tokens_1024->resize(static_cast<size_t>(N) * static_cast<size_t>(D));
      std::memcpy(out_tokens_1024->data(), s_host + sc_out_off_,
                  out_tokens_1024->size() * sizeof(float));
    }
    return true;
  }

  BiweaveMetalContext* ctx_ = nullptr;
  biweave_audio::BiweaveQwen3AudioConfig cfg_{};
  bool enable_graphs_ = true;
  bool loaded_ = false;

  cm::MetalUmaAlloc weight_slab_{};
  uint64_t stft_w_cos_va_ = 0, stft_w_sin_va_ = 0, stft_mel_filters_va_ = 0;
  uint64_t conv1_w_va_ = 0, conv1_b_va_ = 0;
  uint64_t conv2_w_va_ = 0, conv2_b_va_ = 0;
  uint64_t conv3_w_va_ = 0, conv3_b_va_ = 0;
  uint64_t conv_out_w_va_ = 0;
  uint64_t ln_post_w_va_ = 0, ln_post_b_va_ = 0;
  uint64_t pos_table_va_ = 0;
  std::vector<detail::MetalQ8LayerPtrs> layers_;

  cm::MetalUmaAlloc scratch_slab_{};
  detail::MetalGraphCache<AutGraphKey, 16u> graph_cache_{};
  std::mutex encode_mu_{};
  size_t cap_pcm_ = 0u;
  int32_t cap_mel_ = 0, cap_b_ = 0, cap_t0_ = 0, cap_n_ = 0, cap_cu_ = 0;
  size_t sc_pcm_off_ = 0, sc_mel_off_ = 0, sc_fmax_off_ = 0;
  size_t sc_cstarts_off_ = 0, sc_clens_off_ = 0, sc_x0_off_ = 0;
  size_t sc_col_off_ = 0, sc_c_nhwc_off_ = 0, sc_c_nchw_off_ = 0;
  size_t sc_flat_off_ = 0, sc_hidden_off_ = 0, sc_norm_off_ = 0;
  size_t sc_q_off_ = 0, sc_k_off_ = 0, sc_v_off_ = 0, sc_ctx_off_ = 0;
  size_t sc_ffn_off_ = 0, sc_out_off_ = 0;
  size_t sc_tok_chunk_off_ = 0, sc_tok_t_off_ = 0, sc_cu_off_ = 0;
};

// ============================================================================
// 5. Native Apple Silicon Metal GPU Q8_0 AST AudioSet Tagger Engine
//    Fixed S=1214 sequence length -> single static PrebakedMetalSequence graph!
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
  [[nodiscard]] uint64_t graph_hits() const noexcept { return graph_hits_; }
  [[nodiscard]] uint64_t graph_captures() const noexcept { return graph_captures_; }
  void set_enable_graphs(bool en) noexcept { enable_graphs_ = en; }

  void unload() noexcept {
    if (ctx_ != nullptr) {
      ctx_->device().free_shared(weight_slab_);
      ctx_->device().free_shared(scratch_slab_);
    }
    ast_seq_ = cm::PrebakedMetalSequence{};
    graph_hits_ = 0u;
    graph_captures_ = 0u;
    layers_.clear();
    loaded_ = false;
    ctx_ = nullptr;
  }

  [[nodiscard]] bool load(
      BiweaveMetalContext& ctx,
      const std::filesystem::path& path,
      std::string& err,
      bool enable_graphs = true) {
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
    enable_graphs_ = enable_graphs;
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

    const int32_t P = cfg_.patch_size;
    const int32_t f_stride = cfg_.frequency_stride;
    const int32_t t_stride = cfg_.time_stride;
    const int32_t f_out = cfg_.freq_out();
    const int32_t t_out = cfg_.time_out();
    const int32_t C = cfg_.num_labels;
    const int32_t patch_dim = P * P;

    uint8_t* s_host = scratch_slab_.host_bytes();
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

    if (detail::biweave_metal_graphs_enabled(enable_graphs_)) {
      if (!ast_seq_.valid()) {
        detail::MetalPrebakeBuilder rec(ast_seq_);
        if (!push_ast_dispatches(rec, err)) {
          ast_seq_ = cm::PrebakedMetalSequence{};
          return false;
        }
        ++graph_captures_;
      } else {
        ++graph_hits_;
      }
      if (!ctx_->device().replay_sequence(ast_seq_, /*wait_completion=*/true, err)) return false;
    } else {
      cm::MetalBurstBuilder burst(ctx_->device());
      if (!burst.begin(err)) return false;
      if (!push_ast_dispatches(burst, err)) return false;
      if (!burst.submit_and_wait(err)) return false;
    }

    out_logits.resize(static_cast<size_t>(C));
    std::memcpy(out_logits.data(), s_host + sc_logits_off_, static_cast<size_t>(C) * sizeof(float));
    return true;
  }

 private:
  template <typename Emitter>
  [[nodiscard]] bool push_ast_dispatches(Emitter& burst, std::string& err) {
    const int32_t H = cfg_.hidden_size;
    const int32_t FFN = cfg_.intermediate_size;
    const int32_t P = cfg_.patch_size;
    const int32_t n_patches = cfg_.num_patches();
    const int32_t S = cfg_.seq_len();
    const int32_t C = cfg_.num_labels;
    const int32_t patch_dim = P * P;
    const uint64_t s_gpu = scratch_slab_.gpu_addr;
    const auto& k = ctx_->kernels();

    const uint64_t hidden_patches_va =
        s_gpu + sc_hidden_off_ + 2ull * static_cast<uint64_t>(H) * sizeof(float);
    if (!burst.push_args(*k.f32_gemm, detail::ceil_div(H, 64), detail::ceil_div(n_patches, 32), 1u,
                         128u, 1u, 1u, true, err,
                         s_gpu + sc_patches_off_, patch_w_va_, patch_b_va_, hidden_patches_va,
                         n_patches, H, patch_dim, kEpilogueBias) ||
        !burst.push_args(*k.ast_embed, detail::ceil_div(H, 256), static_cast<uint32_t>(S), 1u,
                         256u, 1u, 1u, true, err,
                         s_gpu + sc_hidden_off_, cls_va_, dist_va_, pos_va_, S, H)) {
      return false;
    }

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

    return burst.push_args(*k.layernorm, 2u, 1u, 1u, 256u, 1u, 1u, true, err,
                           s_gpu + sc_hidden_off_, final_ln_w_va_, final_ln_b_va_,
                           s_gpu + sc_top2_off_, 2, H, cfg_.layer_norm_eps) &&
           burst.push_args(*k.ast_pool, detail::ceil_div(H, 256), 1u, 1u, 256u, 1u, 1u, true, err,
                           s_gpu + sc_top2_off_, s_gpu + sc_pool_off_, H) &&
           burst.push_args(*k.layernorm, 1u, 1u, 1u, 256u, 1u, 1u, true, err,
                           s_gpu + sc_pool_off_, cls_ln_w_va_, cls_ln_b_va_,
                           s_gpu + sc_clsin_off_, 1, H, cfg_.layer_norm_eps) &&
           burst.push_args(*k.f32_gemm, detail::ceil_div(C, 64), 1u, 1u, 128u, 1u, 1u, true, err,
                           s_gpu + sc_clsin_off_, cls_w_va_, cls_b_va_,
                           s_gpu + sc_logits_off_, 1, C, H, kEpilogueBias);
  }

  BiweaveMetalContext* ctx_ = nullptr;
  ast::AstConfig cfg_{};
  bool enable_graphs_ = true;
  bool loaded_ = false;

  cm::MetalUmaAlloc weight_slab_{};
  uint64_t cls_va_ = 0, dist_va_ = 0;
  uint64_t patch_w_va_ = 0, patch_b_va_ = 0, pos_va_ = 0;
  uint64_t final_ln_w_va_ = 0, final_ln_b_va_ = 0;
  uint64_t cls_ln_w_va_ = 0, cls_ln_b_va_ = 0;
  uint64_t cls_w_va_ = 0, cls_b_va_ = 0;
  std::vector<detail::MetalQ8LayerPtrs> layers_;

  cm::MetalUmaAlloc scratch_slab_{};
  cm::PrebakedMetalSequence ast_seq_{};
  uint64_t graph_hits_ = 0u;
  uint64_t graph_captures_ = 0u;
  std::mutex encode_mu_{};
  size_t sc_patches_off_ = 0, sc_hidden_off_ = 0, sc_norm_off_ = 0;
  size_t sc_q_off_ = 0, sc_k_off_ = 0, sc_v_off_ = 0, sc_ctx_off_ = 0;
  size_t sc_ffn_off_ = 0, sc_top2_off_ = 0, sc_pool_off_ = 0;
  size_t sc_clsin_off_ = 0, sc_logits_off_ = 0, sc_cu_off_ = 0;
};

}  // namespace kps::keel::biweave_metal
