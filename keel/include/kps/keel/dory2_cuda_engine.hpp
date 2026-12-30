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
#include <unordered_map>
#include <utility>
#include <vector>

namespace kps::keel::dory2 {

// ---------------------------------------------------------------------------
// 1. Utility Helpers (BF16 conversion, Pinned Default Layer Schedule, Mmap)
// ---------------------------------------------------------------------------

[[nodiscard]] inline uint16_t f32_to_bf16_rne_host(float f) noexcept {
  uint32_t u = 0;
  std::memcpy(&u, &f, sizeof(u));
  if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
    return static_cast<uint16_t>((u >> 16u) | 0x0040u);  // quiet NaN
  }
  const uint32_t lsb = (u >> 16u) & 1u;
  u += 0x7FFFu + lsb;
  return static_cast<uint16_t>(u >> 16u);
}

[[nodiscard]] inline float fp16_bits_to_f32_host(uint16_t h) noexcept {
  const uint32_t sign = (static_cast<uint32_t>(h) & 0x8000u) << 16u;
  const uint32_t exp = (static_cast<uint32_t>(h) >> 10u) & 0x1Fu;
  const uint32_t mant = static_cast<uint32_t>(h) & 0x03FFu;
  uint32_t out = 0;
  if (exp == 0u) {
    if (mant == 0u) {
      out = sign;
    } else {
      uint32_t m = mant;
      int32_t e = -14;
      while ((m & 0x0400u) == 0u) {
        m <<= 1u;
        --e;
      }
      m &= 0x03FFu;
      out = sign | (static_cast<uint32_t>(e + 127) << 23u) | (m << 13u);
    }
  } else if (exp == 31u) {
    out = sign | 0x7F800000u | (mant << 13u);
  } else {
    out = sign | ((exp + 112u) << 23u) | (mant << 13u);
  }
  float f = 0.0f;
  std::memcpy(&f, &out, sizeof(f));
  return f;
}

[[nodiscard]] inline std::vector<std::string> default_dory2_layer_types() {
  return {
      "linear_attention", "mlp", "linear_attention", "mlp", "linear_attention",
      "full_attention",   "mlp", "linear_attention", "mlp", "linear_attention",
      "mlp",              "linear_attention", "full_attention", "mlp",
      "linear_attention", "mlp", "linear_attention", "mlp", "linear_attention",
      "full_attention",   "mlp", "linear_attention", "mlp", "linear_attention",
      "mlp",              "linear_attention", "full_attention", "mlp",
      "linear_attention", "mlp", "linear_attention", "mlp", "linear_attention",
      "full_attention",   "mlp", "linear_attention", "mlp", "linear_attention",
      "mlp",              "linear_attention", "mlp", "linear_attention",
      "full_attention",   "mlp", "linear_attention", "mlp", "linear_attention",
      "mlp",              "linear_attention", "mlp", "linear_attention", "mlp",
  };
}

class MmapRegion {
 public:
  MmapRegion() = default;
  ~MmapRegion() { close(); }
  MmapRegion(const MmapRegion&) = delete;
  MmapRegion& operator=(const MmapRegion&) = delete;
  MmapRegion(MmapRegion&& o) noexcept : data_(o.data_), size_(o.size_), fd_(o.fd_) {
    o.data_ = nullptr;
    o.size_ = 0;
    o.fd_ = -1;
  }
  MmapRegion& operator=(MmapRegion&& o) noexcept {
    if (this != &o) {
      close();
      data_ = o.data_;
      size_ = o.size_;
      fd_ = o.fd_;
      o.data_ = nullptr;
      o.size_ = 0;
      o.fd_ = -1;
    }
    return *this;
  }

  [[nodiscard]] bool open(const std::string& path, std::string& err) {
    close();
    fd_ = ::open(path.c_str(), O_RDONLY);
    if (fd_ < 0) {
      err = "failed to open file: " + path;
      return false;
    }
    struct stat st{};
    if (::fstat(fd_, &st) != 0 || st.st_size <= 0) {
      err = "failed to stat file: " + path;
      close();
      return false;
    }
    size_ = static_cast<size_t>(st.st_size);
    void* p = ::mmap(nullptr, size_, PROT_READ, MAP_PRIVATE, fd_, 0);
    if (p == MAP_FAILED) {
      err = "mmap failed for: " + path;
      close();
      return false;
    }
    data_ = static_cast<const uint8_t*>(p);
    return true;
  }

  void close() noexcept {
    if (data_ != nullptr && size_ > 0) {
      ::munmap(const_cast<uint8_t*>(data_), size_);
    }
    if (fd_ >= 0) ::close(fd_);
    data_ = nullptr;
    size_ = 0;
    fd_ = -1;
  }

  [[nodiscard]] const uint8_t* data() const noexcept { return data_; }
  [[nodiscard]] size_t size() const noexcept { return size_; }
  [[nodiscard]] bool valid() const noexcept { return data_ != nullptr && size_ > 0; }

 private:
  const uint8_t* data_ = nullptr;
  size_t size_ = 0;
  int fd_ = -1;
};

// Fast read-only mmap reader over a directory of BF16/F32 safetensors shards.
class MmapSafetensorsDir {
 public:
  struct Entry {
    size_t shard_idx = 0;
    std::string dtype;
    std::vector<int64_t> shape;
    uint64_t data_offset = 0;
    uint64_t byte_len = 0;
  };

  [[nodiscard]] bool open(const std::string& dir, std::string& err) {
    shards_.clear();
    entries_.clear();
    dir_ = dir;

    std::vector<std::string> files;
    namespace fs = std::filesystem;
    if (!fs::exists(dir)) {
      err = "safetensors path does not exist: " + dir;
      return false;
    }
    if (fs::is_regular_file(dir)) {
      files.push_back(dir);
    } else {
      for (const auto& de : fs::directory_iterator(dir)) {
        if (de.is_regular_file() && de.path().extension() == ".safetensors") {
          files.push_back(de.path().string());
        }
      }
      std::sort(files.begin(), files.end());
    }
    if (files.empty()) {
      err = "no .safetensors shards found in: " + dir;
      return false;
    }

    shards_.reserve(files.size());
    for (size_t s = 0; s < files.size(); ++s) {
      MmapRegion mr;
      if (!mr.open(files[s], err)) return false;
      if (mr.size() < 8u) {
        err = "truncated safetensors shard: " + files[s];
        return false;
      }
      uint64_t hlen = 0;
      std::memcpy(&hlen, mr.data(), sizeof(hlen));
      if (hlen == 0u || 8u + hlen > mr.size()) {
        err = "invalid safetensors header length in: " + files[s];
        return false;
      }
      const std::string_view hdr(reinterpret_cast<const char*>(mr.data() + 8u),
                                 static_cast<size_t>(hlen));
      if (!parse_header(hdr, s, 8u + hlen, mr.size(), err)) return false;
      shards_.push_back(std::move(mr));
    }
    return !entries_.empty();
  }

  [[nodiscard]] bool has(const std::string& name) const noexcept {
    return entries_.find(name) != entries_.end();
  }

  [[nodiscard]] const Entry* find(const std::string& name) const noexcept {
    const auto it = entries_.find(name);
    return (it == entries_.end()) ? nullptr : &it->second;
  }

  [[nodiscard]] const uint8_t* raw_ptr(const Entry& e) const noexcept {
    return shards_[e.shard_idx].data() + e.data_offset;
  }

  [[nodiscard]] bool load_f32(const std::string& name, std::vector<float>& out,
                              std::vector<int64_t>* out_shape, std::string& err) const {
    const Entry* e = find(name);
    if (!e) {
      err = "tensor not found in safetensors: " + name;
      return false;
    }
    int64_t count = 1;
    for (int64_t d : e->shape) count *= d;
    const uint8_t* ptr = raw_ptr(*e);
    out.resize(static_cast<size_t>(count));
    if (e->dtype == "BF16") {
      if (e->byte_len != static_cast<uint64_t>(count) * 2u) {
        err = "BF16 byte length mismatch: " + name;
        return false;
      }
      const auto* words = reinterpret_cast<const uint16_t*>(ptr);
      for (int64_t i = 0; i < count; ++i) out[static_cast<size_t>(i)] = bf16_bits_to_f32(words[i]);
    } else if (e->dtype == "F32") {
      if (e->byte_len != static_cast<uint64_t>(count) * 4u) {
        err = "F32 byte length mismatch: " + name;
        return false;
      }
      std::memcpy(out.data(), ptr, static_cast<size_t>(e->byte_len));
    } else if (e->dtype == "F16") {
      if (e->byte_len != static_cast<uint64_t>(count) * 2u) {
        err = "F16 byte length mismatch: " + name;
        return false;
      }
      const auto* words = reinterpret_cast<const uint16_t*>(ptr);
      for (int64_t i = 0; i < count; ++i) out[static_cast<size_t>(i)] = fp16_bits_to_f32_host(words[i]);
    } else {
      err = "unsupported safetensors dtype '" + e->dtype + "' for: " + name;
      return false;
    }
    if (out_shape) *out_shape = e->shape;
    return true;
  }

  [[nodiscard]] bool open() const noexcept { return !shards_.empty(); }

 private:
  static void skip_ws(std::string_view s, size_t& i) noexcept {
    while (i < s.size() && (s[i] == ' ' || s[i] == '\n' || s[i] == '\r' || s[i] == '\t')) ++i;
  }

  static bool parse_json_str(std::string_view s, size_t& i, std::string& out) {
    skip_ws(s, i);
    if (i >= s.size() || s[i] != '"') return false;
    ++i;
    out.clear();
    while (i < s.size() && s[i] != '"') {
      if (s[i] == '\\' && i + 1 < s.size()) {
        ++i;
        out.push_back(s[i]);
      } else {
        out.push_back(s[i]);
      }
      ++i;
    }
    if (i >= s.size() || s[i] != '"') return false;
    ++i;
    return true;
  }

  static bool skip_json_val(std::string_view s, size_t& i) {
    skip_ws(s, i);
    if (i >= s.size()) return false;
    if (s[i] == '"') {
      std::string dummy;
      return parse_json_str(s, i, dummy);
    }
    if (s[i] == '{' || s[i] == '[') {
      const char open_c = s[i];
      const char close_c = (open_c == '{') ? '}' : ']';
      int depth = 1;
      ++i;
      while (i < s.size() && depth > 0) {
        if (s[i] == '"') {
          std::string dummy;
          if (!parse_json_str(s, i, dummy)) return false;
        } else {
          if (s[i] == open_c) ++depth;
          else if (s[i] == close_c) --depth;
          ++i;
        }
      }
      return depth == 0;
    }
    while (i < s.size() && s[i] != ',' && s[i] != '}' && s[i] != ']') ++i;
    return true;
  }

  bool parse_header(std::string_view hdr, size_t shard_idx, uint64_t base_off, size_t file_sz,
                    std::string& err) {
    size_t i = 0;
    skip_ws(hdr, i);
    if (i >= hdr.size() || hdr[i] != '{') {
      err = "safetensors header must be a JSON object";
      return false;
    }
    ++i;
    while (i < hdr.size()) {
      skip_ws(hdr, i);
      if (i < hdr.size() && hdr[i] == '}') break;
      std::string key;
      if (!parse_json_str(hdr, i, key)) {
        err = "safetensors header malformed key";
        return false;
      }
      skip_ws(hdr, i);
      if (i >= hdr.size() || hdr[i] != ':') return false;
      ++i;
      if (key == "__metadata__") {
        if (!skip_json_val(hdr, i)) return false;
      } else {
        skip_ws(hdr, i);
        if (i >= hdr.size() || hdr[i] != '{') return false;
        const size_t obj_start = i;
        if (!skip_json_val(hdr, i)) return false;
        const std::string_view obj = hdr.substr(obj_start, i - obj_start);
        Entry e{};
        e.shard_idx = shard_idx;
        e.dtype = std::string(json_value_after(obj, "dtype", obj));
        e.shape = parse_int_array(json_value_after(obj, "shape", obj));
        const auto offs = parse_int_array(json_value_after(obj, "data_offsets", obj));
        if (offs.size() != 2 || offs[0] < 0 || offs[1] < offs[0]) {
          err = "invalid data_offsets for tensor: " + key;
          return false;
        }
        e.data_offset = base_off + static_cast<uint64_t>(offs[0]);
        e.byte_len = static_cast<uint64_t>(offs[1] - offs[0]);
        if (e.data_offset + e.byte_len > file_sz) {
          err = "out-of-range data_offsets for tensor: " + key;
          return false;
        }
        entries_[std::move(key)] = std::move(e);
      }
      skip_ws(hdr, i);
      if (i < hdr.size() && hdr[i] == ',') ++i;
    }
    return true;
  }

  std::string dir_;
  std::vector<MmapRegion> shards_;
  std::unordered_map<std::string, Entry> entries_;
};

// ---------------------------------------------------------------------------
// 2. Engine Configuration, Quant Types & Device Weight Structures
// ---------------------------------------------------------------------------

enum class MatrixKind : uint8_t {
  BF16 = 0,
  Q8_0 = 1,
  FTQ2 = 2,
};

struct DeviceMatrix {
  MatrixKind kind = MatrixKind::BF16;
  uint32_t rows = 0;
  uint32_t cols = 0;
  catalyst_cuda::CudaDeviceBuffer data;    // BF16 weights, Q8_0 blocks, or FTQ2 tiles
  catalyst_cuda::CudaDeviceBuffer scales;  // FTQ2 s_eff[rows]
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

struct EngineOptions {
  std::string model_dir;        // BF16 safetensors directory
  std::string gguf_path;        // Optional FTQ2 / Q8_0 / BF16 GGUF path
  std::string weights_f32_dir;  // Optional per-tensor .f32 weights directory
  std::string stock_fallback;   // Optional BF16 safetensors fallback for missing .f32 tensors
  std::string cubin_path;       // Path to compiled dory2_sm80.cubin
  int device_ordinal = 0;
  int32_t default_loops = 4;    // 1..4
  int32_t num_slots = 1;
  int32_t max_ctx = 4096;
  int32_t max_chunk = 256;
  size_t max_vram_mib = 9800;   // HARD VRAM CAP (<= 9.8 GiB)
};

struct ParityPositionStats {
  int32_t pos = 0;
  int32_t token_id = 0;
  double max_abs = 0.0;
  double rmse = 0.0;
  int32_t gpu_top1 = 0;
  int32_t cpu_top1 = 0;
  bool top1_match = false;
  bool top5_match = false;
};

struct KldEvalReport {
  int32_t n_tokens = 0;
  int32_t loops = 1;
  double mean_kld = 0.0;
  double max_kld = 0.0;
  double top1_match_pct = 0.0;
  double ref_nll = 0.0;
  double test_nll = 0.0;
  double ref_ppl = 0.0;
  double test_ppl = 0.0;
  double delta_ppl = 0.0;
};

// Per-matrix input Hessian accumulator (host FP64 diagonal + block-128 Gram blocks).
struct HessianSpace {
  uint32_t K = 0;
  uint64_t n_samples = 0;
  double weighted_samples = 0.0;
  std::vector<double> diag;    // [K]
  std::vector<double> blk128;  // [(K/128) * 128 * 128]
};

// ---------------------------------------------------------------------------
// 3. Clean-Room Catalyst-CUDA Dory 2.0 Engine
// ---------------------------------------------------------------------------

class Dory2CudaEngine {
 public:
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
    loaded_ = true;
    return true;
  }

  void shutdown() noexcept {
    loaded_ = false;
    if (rt_.is_initialized()) {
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

      rt_.unload_module(mod_);
      rt_.shutdown();
    }
    vram_allocated_bytes_ = 0;
    embed_f32_mmap_.close();
    embed_host_f32_.clear();
    gguf_file_.reset();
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
  [[nodiscard]] size_t weights_vram_bytes() const noexcept { return weights_vram_bytes_; }
  [[nodiscard]] size_t kv_vram_bytes() const noexcept { return kv_vram_bytes_; }
  [[nodiscard]] size_t gdp_vram_bytes() const noexcept { return gdp_vram_bytes_; }
  [[nodiscard]] size_t scratch_vram_bytes() const noexcept { return scratch_vram_bytes_; }
  [[nodiscard]] std::string device_name() const { return rt_.device_name(); }
  [[nodiscard]] int32_t slot_pos(int32_t slot) const noexcept {
    return (slot >= 0 && slot < static_cast<int32_t>(slots_.size())) ? slots_[slot].pos : 0;
  }

  [[nodiscard]] bool reset_slot(int32_t slot, std::string& err) {
    if (slot < 0 || slot >= static_cast<int32_t>(slots_.size())) {
      err = "dory2: invalid slot index";
      return false;
    }
    auto& sl = slots_[slot];
    sl.pos = 0;
    if (!rt_.memset_d8(sl.gdp_s.dev_void_ptr(), 0, sl.gdp_s.size, err)) return false;
    if (!rt_.memset_d8(sl.gdp_conv.dev_void_ptr(), 0, sl.gdp_conv.size, err)) return false;
    return true;
  }

  // Forward a sequence of tokens through a slot with loop budget `loops` (1..4).
  // Optionally outputs the last token's logits (`out_last_logits`) and/or every token's logits
  // (`out_all_logits`). Optionally accumulates input Hessians when `hessians` is non-null.
  [[nodiscard]] bool forward_tokens(
      int32_t slot,
      std::span<const int32_t> tokens,
      int32_t loops,
      std::vector<float>* out_last_logits,
      std::vector<std::vector<float>>* out_all_logits,
      std::string& err,
      std::map<std::string, HessianSpace>* hessians = nullptr,
      bool linear_depth_weighting = false) {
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
    if (tokens.empty()) return true;
    auto& sl = slots_[slot];
    if (sl.pos + static_cast<int32_t>(tokens.size()) > opts_.max_ctx) {
      err = "dory2: sequence exceeds max_ctx (" + std::to_string(opts_.max_ctx) + ")";
      return false;
    }

    const int32_t total = static_cast<int32_t>(tokens.size());
    std::vector<float> host_emb;
    for (int32_t off = 0; off < total; off += opts_.max_chunk) {
      const int32_t chunk = std::min(opts_.max_chunk, total - off);
      const bool is_last_chunk = (off + chunk == total);

      // 1. Gather embeddings on host & upload [chunk, 3072] FP32.
      host_emb.resize(static_cast<size_t>(chunk) * 3072u);
      for (int32_t t = 0; t < chunk; ++t) {
        const int32_t tok = tokens[static_cast<size_t>(off + t)];
        if (tok < 0 || tok >= cfg_.vocab_size) {
          err = "dory2: token id out of range: " + std::to_string(tok);
          return false;
        }
        gather_embedding_row(tok, host_emb.data() + static_cast<size_t>(t) * 3072u);
      }
      if (!rt_.copy_h2d_async(d_hidden_.dev_void_ptr(), host_emb.data(),
                              host_emb.size() * sizeof(float), err)) {
        return false;
      }

      // 2. Run 52-layer ELR forward on GPU for `chunk` tokens starting at `sl.pos`.
      if (!run_chunk_gpu(sl, chunk, sl.pos, loops, hessians, linear_depth_weighting, err)) return false;
      sl.pos += chunk;

      // 3. LM Head projections.
      if (out_all_logits != nullptr) {
        for (int32_t t = 0; t < chunk; ++t) {
          const void* h_ptr = ptr_off(d_hidden_, static_cast<size_t>(t) * 3072u * sizeof(float));
          if (hessians) {
            if (!record_hessian(*hessians, "lm_head.in_x", h_ptr, 1u, 3072u, err)) return false;
          }
          if (!launch_linear(lm_head_, h_ptr, nullptr, d_logits_.dev_void_ptr(),
                             1u, 0u, 0u, 0u, err)) {
            return false;
          }
          std::vector<float> lv(static_cast<size_t>(cfg_.vocab_size));
          if (!rt_.copy_d2h(lv.data(), d_logits_.dev_void_ptr(), lv.size() * sizeof(float), err)) {
            return false;
          }
          out_all_logits->push_back(std::move(lv));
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
      } else if (hessians) {
        if (!record_hessian(*hessians, "lm_head.in_x", d_hidden_.dev_void_ptr(),
                            static_cast<uint32_t>(chunk), 3072u, err)) {
          return false;
        }
      }
    }
    return rt_.synchronize(err);
  }

  // Fast single-token greedy decode step (downloads only 4 bytes argmax id).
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
    std::array<float, 3072> emb{};
    gather_embedding_row(token, emb.data());
    if (!rt_.copy_h2d_async(d_hidden_.dev_void_ptr(), emb.data(), sizeof(emb), err)) return false;
    if (!run_chunk_gpu(sl, 1, sl.pos, loops, nullptr, false, err)) return false;
    ++sl.pos;
    if (!launch_linear(lm_head_, d_hidden_.dev_void_ptr(), nullptr, d_logits_.dev_void_ptr(),
                       1u, 0u, 0u, 0u, err)) {
      return false;
    }
    void* logits_p = d_logits_.dev_void_ptr();
    void* idx_p = d_argmax_.dev_void_ptr();
    uint32_t vocab = static_cast<uint32_t>(cfg_.vocab_size);
    void* args[] = {&logits_p, &idx_p, &vocab};
    if (!rt_.launch_raw(*k_argmax_, 1u, 1u, 1u, 256u, 1u, 1u, args, err)) return false;
    return rt_.copy_d2h(&out_next_token, d_argmax_.dev_void_ptr(), sizeof(int32_t), err);
  }

  // -------------------------------------------------------------------------
  // 4. Built-in Host FP32 Oracle Parity Check (K=1 & K=4)
  // -------------------------------------------------------------------------
  [[nodiscard]] bool run_parity_check(
      std::span<const int32_t> tokens,
      int32_t loops,
      std::vector<ParityPositionStats>& out_stats,
      std::string& err) {
    out_stats.clear();
    if (source_mode_ == SourceMode::Gguf) {
      err = "parity-check against FP32 host oracle requires safetensors or weights-f32-dir";
      return false;
    }
    if (!reset_slot(0, err)) return false;

    // 1. Run GPU forward collecting all per-token logits.
    std::vector<std::vector<float>> gpu_logits;
    if (!forward_tokens(0, tokens, loops, nullptr, &gpu_logits, err)) return false;

    // 2. Run exact FP32 host oracle (composing dory2_stock_sequence.hpp).
    std::unordered_map<std::string, ShardTensor> host_cache;
    StockTensorLoader host_load = [&](const std::string& name, ShardTensor& t, std::string& e) -> bool {
      if (const auto it = host_cache.find(name); it != host_cache.end()) {
        t = it->second;
        return true;
      }
      if (!load_host_tensor_f32(name, t.values, &t.shape, e)) return false;
      host_cache.emplace(name, t);
      return true;
    };

    // Precompute conditioning vectors c[0..loops-1] via stock_conditioning_vector.
    ShardTensor m0w, m0b, m2w, m2b, entry_norm, base_alpha;
    if (!host_load("model.loop_conditioner.mlp.0.weight", m0w, err) ||
        !host_load("model.loop_conditioner.mlp.0.bias", m0b, err) ||
        !host_load("model.loop_conditioner.mlp.2.weight", m2w, err) ||
        !host_load("model.loop_conditioner.mlp.2.bias", m2b, err) ||
        !host_load("model.loop_seam.entry_norm.weight", entry_norm, err) ||
        !host_load("model.state_update.base_alpha_raw", base_alpha, err)) {
      return false;
    }
    std::vector<float> lm_w_vals;
    if (!load_host_tensor_f32("lm_head.weight", lm_w_vals, nullptr, err)) return false;

    auto mt_lm_head = [&](std::span<const float> h) -> std::vector<float> {
      const size_t vocab = static_cast<size_t>(cfg_.vocab_size);
      std::vector<float> out(vocab);
      const unsigned n_threads = std::max(1u, std::min(8u, std::thread::hardware_concurrency()));
      std::vector<std::thread> workers;
      workers.reserve(n_threads);
      const size_t chunk = (vocab + n_threads - 1u) / n_threads;
      for (unsigned tid = 0; tid < n_threads; ++tid) {
        const size_t r0 = tid * chunk;
        const size_t r1 = std::min(vocab, r0 + chunk);
        workers.emplace_back([&, r0, r1]() {
          for (size_t o = r0; o < r1; ++o) {
            float acc = 0.0f;
            const float* row = lm_w_vals.data() + o * 3072u;
            for (size_t i = 0; i < 3072u; ++i) acc += row[i] * h[i];
            out[o] = acc;
          }
        });
      }
      for (auto& th : workers) th.join();
      return out;
    };
    std::vector<std::vector<float>> conds;
    for (int32_t d = 1; d <= loops; ++d) {
      auto c = stock_conditioning_vector(
          static_cast<double>(d) / static_cast<double>(loops),
          static_cast<double>(loops) / 4.0,
          m0w.values, m0b.values, m2w.values, m2b.values, err);
      if (c.size() != 256u) return false;
      conds.push_back(std::move(c));
    }

    auto seam_affine = [&](const std::string& prefix, std::span<const float> x,
                           std::vector<float>& y) -> bool {
      ShardTensor w, b;
      if (!host_load(prefix + ".weight", w, err) || !host_load(prefix + ".bias", b, err)) return false;
      y = gemv_row_major(w.values, x, 3072, static_cast<int32_t>(x.size()));
      for (size_t i = 0; i < 3072u; ++i) y[i] += b.values[i];
      return true;
    };

    Dory2SequenceCache outer;
    struct HostLoopCache {
      std::map<int32_t, GdpState> gdp;
      std::map<int32_t, AttnCache> attn;
    };
    std::vector<HostLoopCache> rec_caches(static_cast<size_t>(loops));

    for (size_t pos = 0; pos < tokens.size(); ++pos) {
      std::vector<float> emb(3072);
      gather_embedding_row(tokens[pos], emb.data());
      std::vector<float> hidden(3072);
      if (loops == 1) {
        if (!stock_k1_token_forward(emb, host_load, cfg_.layer_types, conds[0], outer,
                                    hidden, 1e-5f, err)) {
          return false;
        }
      } else {
        std::vector<float> h_in(3072);
        if (!stock_input_block_forward(emb, host_load, cfg_.layer_types, &outer.gdp_states,
                                       &outer.attn_caches, h_in, nullptr, 1e-5f, err)) {
          return false;
        }
        std::vector<float> state = h_in;
        for (int32_t depth = 0; depth < loops; ++depth) {
          const auto& c = conds[static_cast<size_t>(depth)];
          auto& hc = rec_caches[static_cast<size_t>(depth)];
          std::vector<float> loop_input(3072);
          for (size_t i = 0; i < 3072u; ++i) loop_input[i] = state[i] + h_in[i];
          std::vector<float> cur = loop_input;
          if (depth > 0) {
            const auto nrm = rms_norm_pre(loop_input, entry_norm.values, 1e-5f);
            std::vector<float> eg, eb, im;
            if (!seam_affine("model.loop_seam.entry_gamma", c, eg) ||
                !seam_affine("model.loop_seam.entry_beta", c, eb) ||
                !seam_affine("model.loop_seam.input_mix", c, im)) {
              return false;
            }
            for (size_t i = 0; i < 3072u; ++i) {
              cur[i] = (1.0f + eg[i]) * nrm[i] + eb[i] + im[i] * h_in[i];
            }
          }
          for (int32_t layer = 14; layer < 38; ++layer) {
            const auto& ltype = cfg_.layer_types[static_cast<size_t>(layer)];
            GdpState dummy;
            GdpState* gp = &dummy;
            AttnCache* ap = nullptr;
            if (ltype == "linear_attention") {
              if (hc.gdp.find(layer) == hc.gdp.end()) {
                hc.gdp.emplace(layer, GdpState::zero(kDory2GdpGeometry));
              }
              gp = &hc.gdp[layer];
            } else if (ltype == "full_attention") {
              ap = &hc.attn[layer];
            }
            std::vector<float> nxt(3072);
            if (!stock_conditioned_layer_forward(cur, ltype, layer, host_load, c, *gp, ap,
                                                 nxt, 1e-5f, err)) {
              return false;
            }
            cur.swap(nxt);
          }
          std::vector<float> upd, ex;
          if (!seam_affine("model.state_update.proj", loop_input, upd) ||
              !seam_affine("model.loop_seam.exit_gate", c, ex)) {
            return false;
          }
          const float prior = (depth == 0) ? 1.0f : 0.0f;
          for (size_t i = 0; i < 3072u; ++i) {
            const float b = gdp_sigmoid(upd[i]) * gdp_softplus(base_alpha.values[i]);
            const float ns = state[i] + b * (cur[i] - state[i]);
            state[i] += (prior + ex[i]) * (ns - state[i]);
          }
          std::fprintf(stderr, "[dory2 parity] K=%d pos=%zu/%zu depth=%d/%d\n",
                       loops, pos + 1u, tokens.size(), depth + 1, loops);
          std::fflush(stderr);
        }
        if (!stock_output_k1(state, host_load, cfg_.layer_types, &outer.gdp_states,
                             &outer.attn_caches, conds.back(), hidden, 1e-5f, err)) {
          return false;
        }
        ++outer.tokens;
      }

      const auto cpu_logits = mt_lm_head(hidden);
      std::fprintf(stderr, "[dory2 parity] K=%d pos=%zu/%zu host_oracle_done\n",
                   loops, pos + 1u, tokens.size());
      std::fflush(stderr);
      const auto& gl = gpu_logits[pos];
      double max_abs = 0.0, sq = 0.0;
      for (size_t i = 0; i < cpu_logits.size(); ++i) {
        const double d = std::abs(static_cast<double>(gl[i]) - static_cast<double>(cpu_logits[i]));
        max_abs = std::max(max_abs, d);
        sq += d * d;
      }
      auto top5 = [](const std::vector<float>& v) {
        std::vector<int32_t> idx(v.size());
        std::iota(idx.begin(), idx.end(), 0);
        std::partial_sort(idx.begin(), idx.begin() + 5, idx.end(),
                          [&](int32_t a, int32_t b) { return v[a] > v[b]; });
        idx.resize(5);
        return idx;
      };
      const auto g5 = top5(gl);
      const auto c5 = top5(cpu_logits);
      ParityPositionStats st{};
      st.pos = static_cast<int32_t>(pos);
      st.token_id = tokens[pos];
      st.max_abs = max_abs;
      st.rmse = std::sqrt(sq / static_cast<double>(cpu_logits.size()));
      st.gpu_top1 = g5[0];
      st.cpu_top1 = c5[0];
      st.top1_match = (g5[0] == c5[0]);
      st.top5_match = (g5 == c5);
      out_stats.push_back(st);
    }
    return true;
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
    catalyst_cuda::CudaDeviceBuffer k_cache;   // [15, max_ctx, 1024] FP16
    catalyst_cuda::CudaDeviceBuffer v_cache;   // [15, max_ctx, 1024] FP16
    catalyst_cuda::CudaDeviceBuffer gdp_s;     // [56, 96*64*32] FP32
    catalyst_cuda::CudaDeviceBuffer gdp_conv;  // [56, 3*11264] FP32
  };

  static constexpr int32_t kNumVirtualAttn = 15;
  static constexpr int32_t kNumVirtualGdp = 56;
  static constexpr size_t kGdpSFloats = 96ull * 64ull * 32ull;
  static constexpr size_t kGdpConvFloats = 3ull * 11264ull;

  [[nodiscard]] static int32_t cond_state_index(int32_t loops, int32_t depth) noexcept {
    return (loops * (loops - 1)) / 2 + depth;  // 0..9
  }

  [[nodiscard]] static void* ptr_off(const catalyst_cuda::CudaDeviceBuffer& b, size_t byte_off) noexcept {
    return reinterpret_cast<void*>(static_cast<uintptr_t>(b.dptr + byte_off));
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
    return req("k_dory2_f32_to_bf16", k_f32_to_bf16_) &&
           req("k_dory2_gemv_bf16", k_gemv_bf16_) &&
           req("k_dory2_gemm_bf16_mma", k_gemm_bf16_mma_) &&
           req("k_dory2_gemv_q8_0", k_gemv_q8_0_) &&
           req("k_dory2_quant_x_q8_1", k_quant_x_q8_1_) &&
           req("k_dory2_gemv_q8_0_dp4a", k_gemv_q8_0_dp4a_) &&
           req("k_dory2_gemm_q8_0_mma", k_gemm_q8_0_mma_) &&
           req("k_dory2_fitq2_prep_x", k_fitq2_prep_x_) &&
           req("k_dory2_gemv_fitq2", k_gemv_fitq2_) &&
           req("k_dory2_gemm_fitq2_mma", k_gemm_fitq2_mma_) &&
           req("k_dory2_lm_head_exact_slice_bf16", k_lm_head_exact_slice_bf16_) &&
           req("k_dory2_rmsnorm", k_rmsnorm_) &&
           req("k_dory2_affine_mod", k_affine_mod_) &&
           req("k_dory2_adapter_scale", k_adapter_scale_) &&
           req("k_dory2_gated_residual", k_gated_residual_) &&
           req("k_dory2_add", k_add_) &&
           req("k_dory2_relu2", k_relu2_) &&
           req("k_dory2_gdp_conv1d_silu", k_gdp_conv1d_silu_) &&
           req("k_dory2_gdp_qk_norm", k_gdp_qk_norm_) &&
           req("k_dory2_gdp_scalars", k_gdp_scalars_) &&
           req("k_dory2_gdp_scan", k_gdp_scan_) &&
           req("k_dory2_gdp_gated_rmsnorm", k_gdp_gated_rmsnorm_) &&
           req("k_dory2_kv_append_fp16", k_kv_append_fp16_) &&
           req("k_dory2_gqa_attn", k_gqa_attn_) &&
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
      const size_t expect_bytes =
          static_cast<size_t>(expected_rows) * (static_cast<size_t>(expected_cols) / 32u) * 34u;
      if (tv->n_bytes != expect_bytes) {
        err = "dory2: Q8_0 byte size mismatch for: " + name;
        return false;
      }
      dst.kind = MatrixKind::Q8_0;
      if (!alloc_vram(tv->n_bytes, dst.data, err)) return false;
      weights_vram_bytes_ += dst.data.size;
      if (!rt_.copy_h2d(dst.data.dev_void_ptr(), tv->data, tv->n_bytes, err)) return false;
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
    slots_.resize(static_cast<size_t>(opts_.num_slots));
    const size_t kv_bytes_per_slot =
        static_cast<size_t>(kNumVirtualAttn) * static_cast<size_t>(opts_.max_ctx) * 1024u * 2u;
    const size_t gdp_s_bytes = static_cast<size_t>(kNumVirtualGdp) * kGdpSFloats * sizeof(float);
    const size_t gdp_c_bytes = static_cast<size_t>(kNumVirtualGdp) * kGdpConvFloats * sizeof(float);

    for (int32_t s = 0; s < opts_.num_slots; ++s) {
      auto& sl = slots_[static_cast<size_t>(s)];
      sl.pos = 0;
      if (!alloc_vram(kv_bytes_per_slot, sl.k_cache, err) ||
          !alloc_vram(kv_bytes_per_slot, sl.v_cache, err)) {
        return false;
      }
      kv_vram_bytes_ += sl.k_cache.size + sl.v_cache.size;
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
    auto alloc_s = [&](size_t bytes, catalyst_cuda::CudaDeviceBuffer& b) -> bool {
      if (!alloc_vram(bytes, b, err)) return false;
      scratch_vram_bytes_ += b.size;
      return true;
    };
    return alloc_s(C * 3072u * 4u, d_hidden_) &&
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
           alloc_s((12288u / 128u) * 128u * 128u * 4u, d_gram_blk128_);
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
    void* y = y_f32;
    uint32_t rows = mat.rows, cols = mat.cols, batch = M, cid = mat.fitq2_code_id;
    float centre = mat.fitq2_centre;
    void* gargs[] = {&tiles, &scales, &xq8, &xds, &b, &y, &rows, &cols, &batch,
                     &out_stride, &col_offset, &cid, &centre, &add_mode};
    if (M >= 2u) {
      return rt_.launch_raw(*k_gemm_fitq2_mma_, (rows + 63u) / 64u, (M + 63u) / 64u, 1u,
                            128u, 1u, 1u, gargs, err);
    }
    return rt_.launch_raw(*k_gemv_fitq2_, rows >> 4u, batch, 1u, 256u, 1u, 1u, gargs, err);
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
      void* w = w_bf16;
      void* x = const_cast<void*>(x_f32);
      void* b = const_cast<void*>(bias_f32);
      void* y = y_f32;
      uint32_t batch = M;
      void* args[] = {&w, &x, &b, &y, &rows, &cols, &batch, &out_stride, &col_offset, &add_mode};
      return rt_.launch_raw(*k_gemv_bf16_, (rows + 7u) / 8u, batch, 1u, 128u, 1u, 1u, args, err);
    }
    // Convert X_f32 -> (X_hi_bf16, X_lo_bf16) (~15-bit precision) and run Tensor Core MMA GEMM.
    void* xb_hi = d_bf16_x_.dev_void_ptr();
    void* xb_lo = d_bf16_x_lo_.dev_void_ptr();
    if (!skip_prep_x) {
      uint32_t n_el = M * cols;
      void* x = const_cast<void*>(x_f32);
      void* cargs[] = {&x, &xb_hi, &xb_lo, &n_el};
      if (!rt_.launch_raw(*k_f32_to_bf16_, (n_el + 255u) / 256u, 1u, 1u, 256u, 1u, 1u, cargs, err)) {
        return false;
      }
    }
    void* w = w_bf16;
    void* b = const_cast<void*>(bias_f32);
    void* y = y_f32;
    void* margs[] = {&w, &xb_hi, &xb_lo, &b, &y, &M, &rows, &cols, &out_stride, &col_offset, &add_mode};
    return rt_.launch_raw(*k_gemm_bf16_mma_, (rows + 63u) / 64u, (M + 63u) / 64u, 1u,
                          256u, 1u, 1u, margs, err);
  }

  // Unified Linear Dispatch: BF16 (GEMV / MMA), Q8_0 (Q8_1 prep + dp4a / sm_80 MMA), or FTQ2 (GEMV / sm_80 MMA),
  // plus optional Zero-Kernel-Rebuild DNA Helix rank-r BF16 residual strand.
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
      uint32_t cols = mat.cols;
      if (!skip_prep_x) {
        void* x = const_cast<void*>(x_f32);
        void* qargs[] = {&x, &xq, &xd, &M, &cols};
        if (!rt_.launch_raw(*k_quant_x_q8_1_, (cols + 1023u) / 1024u, M, 1u,
                            256u, 1u, 1u, qargs, err)) {
          return false;
        }
      }
      void* w = mat.data.dev_void_ptr();
      void* b = const_cast<void*>(bias_f32);
      void* y = y_f32;
      uint32_t rows = mat.rows, batch = M;
      void* args[] = {&w, &xq, &xd, &b, &y, &rows, &cols, &batch, &out_stride, &col_offset, &add_mode};
      if (M >= 8u) {
        if (!rt_.launch_raw(*k_gemm_q8_0_mma_, (rows + 63u) / 64u, (M + 63u) / 64u, 1u,
                            128u, 1u, 1u, args, err)) {
          return false;
        }
      } else {
        if (!rt_.launch_raw(*k_gemv_q8_0_dp4a_, (rows + 7u) / 8u, batch, 1u,
                            128u, 1u, 1u, args, err)) {
          return false;
        }
      }
    } else {
      // Native FTQ2: prep_x (optional SUH Hadamard-128 + Q8) -> MMA GEMM (M>=2) or GEMV (M==1).
      if (!skip_prep_x) {
        void* x = const_cast<void*>(x_f32);
        void* suh = mat.fitq2_has_suh ? mat.suh.dev_void_ptr() : nullptr;
        void* xq8 = d_fitq2_xq8_.dev_void_ptr();
        void* xds = d_fitq2_xds_.dev_void_ptr();
        uint32_t cols = mat.cols;
        void* pargs[] = {&x, &suh, &xq8, &xds, &M, &cols, &cols};
        const uint32_t gx = (cols + 1023u) / 1024u;
        if (!rt_.launch_raw(*k_fitq2_prep_x_, gx, M, 1u, 256u, 1u, 1u, pargs, err)) return false;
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
      int32_t layer_idx,
      int32_t depth,
      int32_t cond_slot_idx,
      uint32_t T,
      uint32_t pos,
      void* d_x_io,
      std::map<std::string, HessianSpace>* hessians,
      double hessian_weight,
      std::string& err) {
    const auto& lw = layers_[static_cast<size_t>(layer_idx)];
    const uint32_t D = 3072u;
    const float eps = static_cast<float>(cfg_.rms_norm_eps);

    // 1. Pre-norm: d_normed_ = RMSNorm(d_x_io, lw.norm_w)
    {
      void* xp = d_x_io;
      void* wp = lw.norm_w.dev_void_ptr();
      void* yp = d_normed_.dev_void_ptr();
      uint32_t d = D;
      float e = eps;
      void* args[] = {&xp, &wp, &yp, &T, &d, &e};
      if (!rt_.launch_raw(*k_rmsnorm_, T, 1u, 1u, 256u, 1u, 1u, args, err)) return false;
    }

    // 2. Optional loop conditioning on normed input -> mixer_in
    void* mixer_in = d_normed_.dev_void_ptr();
    void* gate_ptr = nullptr;
    if (lw.conditioned) {
      const size_t off_d = static_cast<size_t>(cond_slot_idx) * D * sizeof(float);
      const size_t off_r = static_cast<size_t>(cond_slot_idx) * 256u * sizeof(float);
      void* gamma_p = ptr_off(lw.cond_gamma, off_d);
      void* beta_p = ptr_off(lw.cond_beta, off_d);
      gate_ptr = ptr_off(lw.cond_gate, off_d);
      void* ag_p = ptr_off(lw.cond_adapter_gate, off_r);

      // d_x_hat_ = (1 + gamma) * normed + beta
      {
        void* np = d_normed_.dev_void_ptr();
        void* op = d_x_hat_.dev_void_ptr();
        uint32_t d = D;
        void* args[] = {&np, &gamma_p, &beta_p, &op, &T, &d};
        if (!rt_.launch_raw(*k_affine_mod_, (T * D + 255u) / 256u, 1u, 1u, 256u, 1u, 1u, args, err)) {
          return false;
        }
      }
      if (hessians) {
        const std::string key = "model.layers." + std::to_string(layer_idx) + ".cond_in";
        if (!record_hessian(*hessians, key, d_x_hat_.dev_void_ptr(), T, D, err, hessian_weight)) {
          return false;
        }
      }
      // d_adapter_ = adapter_gate * (down_proj @ d_x_hat_)
      if (!launch_linear(lw.cond_down_proj, d_x_hat_.dev_void_ptr(), nullptr,
                         d_adapter_.dev_void_ptr(), T, 0u, 0u, 0u, err)) {
        return false;
      }
      {
        void* ap = d_adapter_.dev_void_ptr();
        uint32_t rank = 256u;
        void* args[] = {&ap, &ag_p, &T, &rank};
        if (!rt_.launch_raw(*k_adapter_scale_, (T * rank + 255u) / 256u, 1u, 1u, 256u, 1u, 1u, args, err)) {
          return false;
        }
      }
      if (hessians) {
        const std::string key = "model.layers." + std::to_string(layer_idx) + ".cond_mid";
        if (!record_hessian(*hessians, key, d_adapter_.dev_void_ptr(), T, 256u, err, hessian_weight)) {
          return false;
        }
      }
      // d_x_hat_ += up_proj @ d_adapter_
      if (!launch_linear(lw.cond_up_proj, d_adapter_.dev_void_ptr(), nullptr,
                         d_x_hat_.dev_void_ptr(), T, 0u, 0u, /*add_mode=*/1u, err)) {
        return false;
      }
      mixer_in = d_x_hat_.dev_void_ptr();
    }

    if (hessians) {
      const std::string key = "model.layers." + std::to_string(layer_idx) + ".in_x";
      if (!record_hessian(*hessians, key, mixer_in, T, D, err, hessian_weight)) return false;
    }

    // Shared input prep reuse helper across sibling projections consuming `mixer_in`
    // (FITQ2 SUH Hadamard-128, Q8_1 quant, and BF16 2-term split).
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
      // Helix uses d_bf16_x_ for M >= 2, invalidating cached BF16 input conversion.
      if (mat.helix_rank > 0u && T >= 2u) prepped_bf16 = false;
      return true;
    };

    // 3. Dispatch mixer (GDP / FullAttn / MLP) -> d_mixer_out_
    if (lw.kind == LayerKind::Gdp) {
      // Projections directly into d_conv_raw_ [T, 11264]: [v(0..9216) | k(9216..10752) | q(10752..11264)]
      if (!launch_shared_in(lw.v_proj, d_conv_raw_.dev_void_ptr(), 11264u, 0u) ||
          !launch_shared_in(lw.k_proj, d_conv_raw_.dev_void_ptr(), 11264u, 9216u) ||
          !launch_shared_in(lw.q_proj, d_conv_raw_.dev_void_ptr(), 11264u, 10752u) ||
          !launch_shared_in(lw.z_proj, d_z_buf_.dev_void_ptr(), 0u, 0u) ||
          !launch_shared_in(lw.a_proj, d_a_raw_.dev_void_ptr(), 0u, 0u) ||
          !launch_shared_in(lw.b_proj, d_b_raw_.dev_void_ptr(), 0u, 0u)) {
        return false;
      }

      const int32_t vgdp = virtual_gdp_slot(layer_idx, depth);
      void* s_ptr = ptr_off(sl.gdp_s, static_cast<size_t>(vgdp) * kGdpSFloats * sizeof(float));
      void* c_ptr = ptr_off(sl.gdp_conv, static_cast<size_t>(vgdp) * kGdpConvFloats * sizeof(float));

      // Causal conv1d + SiLU + conv state update
      {
        void* raw_p = d_conv_raw_.dev_void_ptr();
        void* cw_p = lw.conv_w.dev_void_ptr();
        void* out_p = d_conv_out_.dev_void_ptr();
        uint32_t ch = 11264u;
        void* args[] = {&raw_p, &cw_p, &c_ptr, &out_p, &T, &ch};
        if (!rt_.launch_raw(*k_gdp_conv1d_silu_, (ch + 255u) / 256u, 1u, 1u, 256u, 1u, 1u, args, err)) {
          return false;
        }
      }
      // L2-norm q and k
      {
        void* co_p = d_conv_out_.dev_void_ptr();
        void* qn_p = d_q_norm_.dev_void_ptr();
        void* kn_p = d_k_norm_.dev_void_ptr();
        uint32_t ch = 11264u, koff = 9216u, qoff = 10752u;
        void* args[] = {&co_p, &qn_p, &kn_p, &T, &ch, &koff, &qoff};
        if (!rt_.launch_raw(*k_gdp_qk_norm_, 32u, T, 1u, 64u, 1u, 1u, args, err)) return false;
      }
      // Decay & beta scalars
      {
        void* ap = d_a_raw_.dev_void_ptr();
        void* bp = d_b_raw_.dev_void_ptr();
        void* alp = lw.a_log.dev_void_ptr();
        void* dtp = lw.dt_bias.dev_void_ptr();
        void* decp = d_decay_.dev_void_ptr();
        void* betp = d_beta_.dev_void_ptr();
        void* args[] = {&ap, &bp, &alp, &dtp, &decp, &betp, &T};
        if (!rt_.launch_raw(*k_gdp_scalars_, (T * 288u + 255u) / 256u, 1u, 1u, 256u, 1u, 1u, args, err)) {
          return false;
        }
      }
      // 3-Householder GDP scan
      {
        void* qn_p = d_q_norm_.dev_void_ptr();
        void* kn_p = d_k_norm_.dev_void_ptr();
        void* vc_p = d_conv_out_.dev_void_ptr();
        void* dec_p = d_decay_.dev_void_ptr();
        void* bet_p = d_beta_.dev_void_ptr();
        void* ro_p = d_readout_.dev_void_ptr();
        uint32_t vstride = 11264u;
        void* args[] = {&qn_p, &kn_p, &vc_p, &dec_p, &bet_p, &s_ptr, &ro_p, &T, &vstride};
        if (!rt_.launch_raw(*k_gdp_scan_, 96u, 1u, 1u, 128u, 1u, 1u, args, err)) return false;
      }
      // Per-key-head group gated RMSNorm -> d_attn_out_ (reuse 3072 buffer)
      {
        void* ro_p = d_readout_.dev_void_ptr();
        void* zp = d_z_buf_.dev_void_ptr();
        void* nw = lw.gdp_norm_w.dev_void_ptr();
        void* op = d_attn_out_.dev_void_ptr();
        float e = eps;
        void* args[] = {&ro_p, &zp, &nw, &op, &T, &e};
        if (!rt_.launch_raw(*k_gdp_gated_rmsnorm_, 8u, T, 1u, 256u, 1u, 1u, args, err)) {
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
      if (!launch_shared_in(lw.q_proj, d_q_attn_.dev_void_ptr(), 0u, 0u) ||
          !launch_shared_in(lw.k_proj, d_k_attn_.dev_void_ptr(), 0u, 0u) ||
          !launch_shared_in(lw.v_proj, d_v_attn_.dev_void_ptr(), 0u, 0u)) {
        return false;
      }
      const int32_t vattn = virtual_attn_slot(layer_idx, depth);
      const size_t layer_kv_bytes = static_cast<size_t>(opts_.max_ctx) * 1024u * 2u;
      void* kc = ptr_off(sl.k_cache, static_cast<size_t>(vattn) * layer_kv_bytes);
      void* vc = ptr_off(sl.v_cache, static_cast<size_t>(vattn) * layer_kv_bytes);

      // Append K, V to FP16 KV cache
      {
        void* ki = d_k_attn_.dev_void_ptr();
        void* vi = d_v_attn_.dev_void_ptr();
        uint32_t kvd = 1024u;
        void* args[] = {&ki, &vi, &kc, &vc, &T, &pos, &kvd};
        if (!rt_.launch_raw(*k_kv_append_fp16_, (T * kvd + 255u) / 256u, 1u, 1u, 256u, 1u, 1u, args, err)) {
          return false;
        }
      }
      // Causal NoPE GQA 24Q:8KV
      {
        void* qp = d_q_attn_.dev_void_ptr();
        void* op = d_attn_out_.dev_void_ptr();
        void* args[] = {&qp, &kc, &vc, &op, &T, &pos};
        if (!rt_.launch_raw(*k_gqa_attn_, 24u, T, 1u, 128u, 1u, 1u, args, err)) return false;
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
      // ReLU^2 MLP
      if (!launch_linear(lw.up_proj, mixer_in, nullptr, d_mlp_buf_.dev_void_ptr(), T, 0u, 0u, 0u, err)) {
        return false;
      }
      {
        void* mp = d_mlp_buf_.dev_void_ptr();
        uint32_t n = T * 12288u;
        void* args[] = {&mp, &n};
        if (!rt_.launch_raw(*k_relu2_, (n + 255u) / 256u, 1u, 1u, 256u, 1u, 1u, args, err)) {
          return false;
        }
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

    // 4. Residual add (unconditioned: x += mixer_out; conditioned: x += (1 + gate) * mixer_out)
    if (lw.conditioned) {
      void* xp = d_x_io;
      void* yp = d_mixer_out_.dev_void_ptr();
      uint32_t d = D;
      void* args[] = {&xp, &yp, &gate_ptr, &xp, &T, &d};
      return rt_.launch_raw(*k_gated_residual_, (T * D + 255u) / 256u, 1u, 1u, 256u, 1u, 1u, args, err);
    } else {
      void* ap = d_x_io;
      void* bp = d_mixer_out_.dev_void_ptr();
      uint32_t n = T * D;
      void* args[] = {&ap, &bp, &ap, &n};
      return rt_.launch_raw(*k_add_, (n + 255u) / 256u, 1u, 1u, 256u, 1u, 1u, args, err);
    }
  }

  [[nodiscard]] bool run_chunk_gpu(
      SlotState& sl,
      int32_t chunk,
      int32_t pos,
      int32_t loops,
      std::map<std::string, HessianSpace>* hessians,
      bool linear_depth_weighting,
      std::string& err) {
    uint32_t T = static_cast<uint32_t>(chunk);
    uint32_t u_pos = static_cast<uint32_t>(pos);
    const uint32_t D = 3072u;
    const float eps = static_cast<float>(cfg_.rms_norm_eps);

    // 1. Input block (layers 0..13) on d_hidden_
    for (int32_t l = 0; l < 14; ++l) {
      if (!run_layer_gpu(sl, l, 0, 0, T, u_pos, d_hidden_.dev_void_ptr(), hessians, 1.0, err)) {
        return false;
      }
    }

    // Save h_in = d_hidden_, state = h_in
    const size_t chunk_bytes = static_cast<size_t>(T) * D * sizeof(float);
    if (!rt_.copy_d2d_async(d_h_in_.dev_void_ptr(), d_hidden_.dev_void_ptr(), chunk_bytes, err) ||
        !rt_.copy_d2d_async(d_state_.dev_void_ptr(), d_hidden_.dev_void_ptr(), chunk_bytes, err)) {
      return false;
    }

    // 2. Recurrent block (layers 14..37) looped `loops` times (depth = 0..loops-1)
    for (int32_t depth = 0; depth < loops; ++depth) {
      const int32_t cidx = cond_state_index(loops, depth);
      const size_t seam_off = static_cast<size_t>(cidx) * D * sizeof(float);
      const double depth_w = linear_depth_weighting ? static_cast<double>(depth + 1) : 1.0;

      // Seam entry -> d_loop_input_ and d_hidden_ (cur)
      {
        void* st = d_state_.dev_void_ptr();
        void* hi = d_h_in_.dev_void_ptr();
        void* en = seam_entry_norm_.dev_void_ptr();
        void* eg = ptr_off(seam_entry_gamma_, seam_off);
        void* eb = ptr_off(seam_entry_beta_, seam_off);
        void* im = ptr_off(seam_input_mix_, seam_off);
        void* li = d_loop_input_.dev_void_ptr();
        void* cur = d_hidden_.dev_void_ptr();
        uint32_t d = D, ud = static_cast<uint32_t>(depth);
        float e = eps;
        void* args[] = {&st, &hi, &en, &eg, &eb, &im, &li, &cur, &T, &d, &ud, &e};
        if (!rt_.launch_raw(*k_seam_entry_, T, 1u, 1u, 256u, 1u, 1u, args, err)) return false;
      }

      for (int32_t l = 14; l < 38; ++l) {
        if (!run_layer_gpu(sl, l, depth, cidx, T, u_pos, d_hidden_.dev_void_ptr(),
                           hessians, depth_w, err)) {
          return false;
        }
      }

      if (hessians) {
        if (!record_hessian(*hessians, "state_update.in_x", d_loop_input_.dev_void_ptr(),
                            T, D, err, depth_w)) {
          return false;
        }
      }
      // State update projection: d_mixer_out_ = state_update.proj(d_loop_input_)
      if (!launch_linear(state_update_proj_w_, d_loop_input_.dev_void_ptr(),
                         state_update_proj_b_.dev_void_ptr(), d_mixer_out_.dev_void_ptr(),
                         T, 0u, 0u, 0u, err)) {
        return false;
      }

      // Adaptive-delta state update + exit gate -> updates d_state_ in place
      {
        void* st = d_state_.dev_void_ptr();
        void* cur = d_hidden_.dev_void_ptr();
        void* upd = d_mixer_out_.dev_void_ptr();
        void* alpha = state_update_base_alpha_.dev_void_ptr();
        void* ex = ptr_off(seam_exit_gate_, seam_off);
        uint32_t d = D, ud = static_cast<uint32_t>(depth);
        void* args[] = {&st, &cur, &upd, &alpha, &ex, &T, &d, &ud};
        if (!rt_.launch_raw(*k_state_update_exit_, (T * D + 255u) / 256u, 1u, 1u, 256u, 1u, 1u, args, err)) {
          return false;
        }
      }
    }

    // 3. Output block (layers 38..51) conditioned on (tau=1, kappa=loops/4) -> state index `loops - 1`
    if (!rt_.copy_d2d_async(d_hidden_.dev_void_ptr(), d_state_.dev_void_ptr(), chunk_bytes, err)) {
      return false;
    }
    const int32_t out_cidx = loops - 1;
    for (int32_t l = 38; l < 52; ++l) {
      if (!run_layer_gpu(sl, l, 0, out_cidx, T, u_pos, d_hidden_.dev_void_ptr(), hessians, 1.0, err)) {
        return false;
      }
    }

    // 4. Final RMSNorm (norm_f) in-place on d_hidden_
    {
      void* xp = d_hidden_.dev_void_ptr();
      void* wp = norm_f_.dev_void_ptr();
      uint32_t d = D;
      float e = eps;
      void* args[] = {&xp, &wp, &xp, &T, &d, &e};
      return rt_.launch_raw(*k_rmsnorm_, T, 1u, 1u, 256u, 1u, 1u, args, err);
    }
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

  catalyst_cuda::CudaRuntime rt_;
  catalyst_cuda::CudaModule mod_;

  // Kernel handles
  const catalyst_cuda::CudaKernelInfo* k_f32_to_bf16_ = nullptr;
  const catalyst_cuda::CudaKernelInfo* k_gemv_bf16_ = nullptr;
  const catalyst_cuda::CudaKernelInfo* k_gemm_bf16_mma_ = nullptr;
  const catalyst_cuda::CudaKernelInfo* k_gemv_q8_0_ = nullptr;
  const catalyst_cuda::CudaKernelInfo* k_quant_x_q8_1_ = nullptr;
  const catalyst_cuda::CudaKernelInfo* k_gemv_q8_0_dp4a_ = nullptr;
  const catalyst_cuda::CudaKernelInfo* k_gemm_q8_0_mma_ = nullptr;
  const catalyst_cuda::CudaKernelInfo* k_fitq2_prep_x_ = nullptr;
  const catalyst_cuda::CudaKernelInfo* k_gemv_fitq2_ = nullptr;
  const catalyst_cuda::CudaKernelInfo* k_gemm_fitq2_mma_ = nullptr;
  const catalyst_cuda::CudaKernelInfo* k_lm_head_exact_slice_bf16_ = nullptr;
  const catalyst_cuda::CudaKernelInfo* k_rmsnorm_ = nullptr;
  const catalyst_cuda::CudaKernelInfo* k_affine_mod_ = nullptr;
  const catalyst_cuda::CudaKernelInfo* k_adapter_scale_ = nullptr;
  const catalyst_cuda::CudaKernelInfo* k_gated_residual_ = nullptr;
  const catalyst_cuda::CudaKernelInfo* k_add_ = nullptr;
  const catalyst_cuda::CudaKernelInfo* k_relu2_ = nullptr;
  const catalyst_cuda::CudaKernelInfo* k_gdp_conv1d_silu_ = nullptr;
  const catalyst_cuda::CudaKernelInfo* k_gdp_qk_norm_ = nullptr;
  const catalyst_cuda::CudaKernelInfo* k_gdp_scalars_ = nullptr;
  const catalyst_cuda::CudaKernelInfo* k_gdp_scan_ = nullptr;
  const catalyst_cuda::CudaKernelInfo* k_gdp_gated_rmsnorm_ = nullptr;
  const catalyst_cuda::CudaKernelInfo* k_kv_append_fp16_ = nullptr;
  const catalyst_cuda::CudaKernelInfo* k_gqa_attn_ = nullptr;
  const catalyst_cuda::CudaKernelInfo* k_seam_entry_ = nullptr;
  const catalyst_cuda::CudaKernelInfo* k_state_update_exit_ = nullptr;
  const catalyst_cuda::CudaKernelInfo* k_argmax_ = nullptr;
  const catalyst_cuda::CudaKernelInfo* k_gram_diag_ = nullptr;
  const catalyst_cuda::CudaKernelInfo* k_gram_blk128_ = nullptr;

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

  // Per-slot state
  std::vector<SlotState> slots_;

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

  size_t vram_allocated_bytes_ = 0;
  size_t weights_vram_bytes_ = 0;
  size_t kv_vram_bytes_ = 0;
  size_t gdp_vram_bytes_ = 0;
  size_t scratch_vram_bytes_ = 0;
  size_t free_vram_at_init_ = 0;
  size_t free_vram_after_load_ = 0;
};

}  // namespace kps::keel::dory2
