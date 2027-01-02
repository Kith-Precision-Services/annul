// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// KPS Keel — Dory 2.0 (NVIDIA Nemotron-Labs) native architecture contract.
//
// First honest native increment for the Tetractys Dory 2.0 track. This
// header owns ONLY what can be proven from the pinned official artifacts
// without a runtime: the config geometry, the 14/24/14 layer partition,
// the exact tensor-name manifest, and the shape table. It deliberately
// distinguishes:
//   * shape_verified   — the shape follows from config.json alone;
//   * layout_verified  — the element ordering follows from the paper /
//                        the GDP family, not merely from the shape.
// Tensor shapes that depend on a convention the pinned artifacts do not
// state (GDP beta/a/b projection out-dims, loop-conditioning head out-dims,
// the sinusoidal phi convention) are reported as PENDING, never guessed.
// They must be settled by reading the shard headers once the shards land
// (see validate_index / expected_shape callers).
//
// Pinned upstream: nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16 @
// d6a003a0790b0bf3b9b03a3b3f9e452b4b50d5be. The staged config, index and
// tokenizer live under ~/models/dory2.0-4b-bf16/nvidia-d6a003a. The stock
// checkpoint is TEXT-ONLY: no vision/audio tensors exist in its manifest.
// Multimodal and Engram additions are separate, later, gated paths and
// must never be baked into this manifest.
//
// No PyTorch, no llama.cpp/vLLM, no GPU. Header-only, host C++20.

#pragma once

#include <cstdint>
#include <map>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace kps::keel::dory2 {

inline constexpr std::string_view kPinnedRevision =
    "d6a003a0790b0bf3b9b03a3b3f9e452b4b50d5be";
inline constexpr std::string_view kPinnedRepo =
    "nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16";
inline constexpr std::int64_t kPinnedTotalSizeBytes = 8232405632ll;
inline constexpr std::string_view kShard1 = "model-00001-of-00002.safetensors";
inline constexpr std::string_view kShard2 = "model-00002-of-00002.safetensors";

// The config.json geometry, verbatim. Filled by a loader from the staged
// config; the defaults below are the pinned values, so a default-constructed
// config is exactly the stock Dory 2.0-4B-BF16 geometry.
struct Config {
  std::string model_type = "dory2";
  std::string architecture = "Dory2ForCausalLM";
  std::int32_t vocab_size = 131072;
  std::int32_t hidden_size = 3072;
  bool tie_word_embeddings = false;
  double rms_norm_eps = 1e-5;
  std::int32_t max_position_embeddings = 262144;
  std::int32_t bos_token_id = 1;
  std::int32_t eos_token_id = 11;
  std::int32_t pad_token_id = 11;
  std::int32_t num_hidden_layers = 52;
  std::int32_t num_attention_heads = 24;
  std::int32_t num_key_value_heads = 8;
  std::int32_t head_dim = 128;
  std::int32_t intermediate_size = 12288;
  std::string hidden_act = "relu2";  // ReLU-squared MLP.
  // GDP (Gated DeltaProduct) geometry.
  std::int32_t linear_num_value_heads = 96;
  std::int32_t linear_value_head_dim = 32;
  std::int32_t linear_num_key_heads = 8;
  std::int32_t linear_key_head_dim = 64;
  std::int32_t linear_conv_kernel_dim = 4;
  std::int32_t linear_num_householder = 3;
  std::string dtype = "bfloat16";
  // ELR partition and loop budget.
  std::int32_t n_input_layers = 14;
  std::int32_t n_recurrent_layers = 24;
  std::int32_t n_output_layers = 14;
  std::int32_t n_recurrent_loops = 4;  // max budget K; per-request k in 1..4
  std::int32_t loop_conditioning_hidden_size = 256;
  std::int32_t loop_conditioning_max_loops = 4;
  std::int32_t loop_adapter_rank = 256;
  bool loop_input_mixing = true;
  std::vector<std::string> layer_types;  // "linear_attention" | "full_attention" | "mlp"
};

// Soft-token embedding span for multimodal sequence forward / prefill.
struct Dory2MediaSpan {
  std::uint32_t soft_start{0};          // token index in the passed sequence [0..tokens.size())
  std::uint32_t soft_len{0};            // number of consecutive soft tokens
  const float* embeddings{nullptr};     // [soft_len * 3072] F32 row-major
};

// Optional hidden-state capture request for zero-token closed-form Ridge TTT:
//   - capture_last_hidden: copies post-norm_f pre-lm_head hidden state h_51 ([3072], 12 KiB)
//     at the final token of the forward call with zero extra forward pass.
//   - capture_l37_mean: mean-pools post-K recurrent exit hidden state s_K (L37, [3072]) over
//     [l37_pool_start, l37_pool_end) (or all tokens in the call when start >= end).
struct DoryHiddenCaptureOptions {
  bool capture_last_hidden = false;
  bool capture_l37_mean = false;
  std::size_t l37_pool_start = 0u;
  std::size_t l37_pool_end = 0u;
};

// Loop & option-logit telemetry returned by Dory 2.0 forward_sequence_with_telemetry.
#ifndef KPS_KEEL_DORY2_TELEMETRY_TYPE_DEFINED
#define KPS_KEEL_DORY2_TELEMETRY_TYPE_DEFINED
struct DoryTelemetryResult {
  bool valid = false;
  std::int32_t loops = 4;
  double loop_delta_norm = 0.0;  // ||s_K - s_{K-1}||_2 / ||s_{K-1}||_2 at pos n-1
  double cos_s3_s4 = 1.0;        // cos(s_{K-1}, s_K) at pos n-1
  std::vector<std::int32_t> option_token_ids;
  std::vector<float> z4_options;
  bool has_z3_full = false;
  std::vector<float> z3_full_options;
  std::vector<float> h_final;          // [3072] post-norm_f h_51 (annul#307 return_hidden)
  std::vector<float> last_hidden;      // [3072] post-norm_f h_51 when capture_last_hidden
  std::vector<float> l37_mean_hidden;  // [3072] mean-pooled post-K L37 exit when capture_l37_mean
};
#endif

#ifndef KPS_KEEL_DORY2_BATCH_TYPES_DEFINED
#define KPS_KEEL_DORY2_BATCH_TYPES_DEFINED
struct BatchTokenItem {
  std::int32_t slot = 0;
  std::int32_t token = 0;
  std::span<const std::int32_t> option_token_ids{};
  bool compute_z3_full = false;
  bool return_hidden = false;
};

struct BatchPromptItem {
  std::int32_t slot = 0;
  std::span<const std::int32_t> tokens{};
  std::span<const Dory2MediaSpan> media_spans{};
  std::span<const std::int32_t> option_token_ids{};
  bool compute_z3_full = false;
  bool return_hidden = false;
  bool capture_l37_mean = false;
  std::size_t l37_pool_start = 0u;
  std::size_t l37_pool_end = 0u;
};
#endif

// GDP derived dimensions. group_size = value heads sharing one key head.
[[nodiscard]] inline int32_t gdp_group_size(const Config& c) noexcept {
  return c.linear_num_value_heads / c.linear_num_key_heads;
}
// Stock convolution channels: [v updates | k updates | q].
// The ORDER is a family convention (layout_pending), the COUNT is config.
[[nodiscard]] inline int32_t gdp_conv_channels(const Config& c) noexcept {
  const int32_t q = c.linear_num_key_heads * c.linear_key_head_dim;
  const int32_t k = c.linear_num_householder * c.linear_num_key_heads * c.linear_key_head_dim;
  const int32_t v =
      c.linear_num_householder * c.linear_num_value_heads * c.linear_value_head_dim;
  return q + k + v;
}
[[nodiscard]] inline int32_t gdp_q_dim(const Config& c) noexcept {
  return c.linear_num_key_heads * c.linear_key_head_dim;
}
[[nodiscard]] inline int32_t gdp_k_dim(const Config& c) noexcept {
  return c.linear_num_householder * c.linear_num_key_heads * c.linear_key_head_dim;
}
[[nodiscard]] inline int32_t gdp_v_dim(const Config& c) noexcept {
  return c.linear_num_householder * c.linear_num_value_heads * c.linear_value_head_dim;
}
[[nodiscard]] inline int32_t gdp_gate_dim(const Config& c) noexcept {
  return c.linear_num_value_heads * c.linear_value_head_dim;
}
// Recurrent state per GDP layer: [value_heads][key_dim][value_dim]
// floats (one S per value head; settled from the pinned shard headers).
[[nodiscard]] inline std::size_t gdp_state_floats(const Config& c) noexcept {
  return static_cast<std::size_t>(c.linear_num_value_heads) * c.linear_key_head_dim *
         c.linear_value_head_dim;
}

// ---------------------------------------------------------------------------
// Layer partition
// ---------------------------------------------------------------------------
enum class Section : std::uint8_t { Input = 0, Recurrent = 1, Output = 2 };

[[nodiscard]] inline Section section_of(const Config& c, std::int32_t layer) noexcept {
  if (layer < c.n_input_layers) return Section::Input;
  if (layer < c.n_input_layers + c.n_recurrent_layers) return Section::Recurrent;
  return Section::Output;
}

// True iff the layer carries loop_conditioning.* tensors. In the pinned
// index that is exactly layers 14..51 (recurrent + output); input layers
// are unconditioned (paper Sec. 3.3).
[[nodiscard]] inline bool is_conditioned_layer(const Config& c, std::int32_t layer) noexcept {
  return layer >= c.n_input_layers;
}

// Validates the partition against the layer_types vector. Fails (with a
// reason) on any mismatch; never repairs silently.
[[nodiscard]] inline bool validate_partition(const Config& c, std::string& err) {
  if (c.n_input_layers + c.n_recurrent_layers + c.n_output_layers != c.num_hidden_layers) {
    err = "partition 14/24/14 does not sum to num_hidden_layers";
    return false;
  }
  if (static_cast<std::int32_t>(c.layer_types.size()) != c.num_hidden_layers) {
    err = "layer_types length != num_hidden_layers";
    return false;
  }
  std::int32_t gdp = 0, attn = 0, mlp = 0;
  for (const auto& t : c.layer_types) {
    if (t == "linear_attention") ++gdp;
    else if (t == "full_attention") ++attn;
    else if (t == "mlp") ++mlp;
    else { err = "unknown layer_type: " + t; return false; }
  }
  if (gdp != 23 || attn != 6 || mlp != 23) {
    err = "layer-type counts are not 23 GDP / 6 attention / 23 MLP";
    return false;
  }
  if (c.n_recurrent_loops != c.loop_conditioning_max_loops) {
    err = "n_recurrent_loops != loop_conditioning_max_loops";
    return false;
  }
  if (c.linear_num_value_heads % c.linear_num_key_heads != 0) {
    err = "value heads not divisible by key heads (group_size)";
    return false;
  }
  return true;
}

// ---------------------------------------------------------------------------
// Exact tensor-name manifest (774 names for the pinned config)
// ---------------------------------------------------------------------------
[[nodiscard]] inline std::vector<std::string> gdp_layer_names(std::int32_t layer) {
  const std::string p = "model.layers." + std::to_string(layer) + ".mixer.";
  return {p + "A_log",       p + "a_proj.weight", p + "b_proj.weight",
          p + "conv1d.weight", p + "dt_bias",     p + "k_proj.weight",
          p + "norm.weight",  p + "out_proj.weight", p + "q_proj.weight",
          p + "v_proj.weight", p + "z_proj.weight"};
}
[[nodiscard]] inline std::vector<std::string> attention_layer_names(std::int32_t layer) {
  const std::string p = "model.layers." + std::to_string(layer) + ".mixer.";
  return {p + "k_proj.weight", p + "o_proj.weight", p + "q_proj.weight", p + "v_proj.weight"};
}
[[nodiscard]] inline std::vector<std::string> mlp_layer_names(std::int32_t layer) {
  const std::string p = "model.layers." + std::to_string(layer) + ".mixer.";
  return {p + "down_proj.weight", p + "up_proj.weight"};
}
// Per-layer loop conditioning (recurrent + output layers only).
[[nodiscard]] inline std::vector<std::string> loop_conditioning_names(std::int32_t layer) {
  const std::string p = "model.layers." + std::to_string(layer) + ".loop_conditioning.";
  return {p + "adapter_gate.bias",   p + "adapter_gate.weight",
          p + "beta_head.bias",      p + "beta_head.weight",
          p + "down_proj.weight",    p + "gamma_head.bias",
          p + "gamma_head.weight",   p + "gate_head.bias",
          p + "gate_head.weight",    p + "up_proj.weight"};
}
[[nodiscard]] inline std::vector<std::string> top_level_names() {
  return {"lm_head.weight",            "model.embed_tokens.weight",
          "model.loop_conditioner.mlp.0.bias", "model.loop_conditioner.mlp.0.weight",
          "model.loop_conditioner.mlp.2.bias", "model.loop_conditioner.mlp.2.weight",
          "model.loop_seam.entry_beta.bias",   "model.loop_seam.entry_beta.weight",
          "model.loop_seam.entry_gamma.bias",  "model.loop_seam.entry_gamma.weight",
          "model.loop_seam.entry_norm.weight", "model.loop_seam.exit_gate.bias",
          "model.loop_seam.exit_gate.weight",  "model.loop_seam.input_mix.bias",
          "model.loop_seam.input_mix.weight",  "model.norm_f.weight",
          "model.state_update.base_alpha_raw", "model.state_update.proj.bias",
          "model.state_update.proj.weight"};
}

// The full expected manifest for a config whose layer_types are known.
// Returns an empty vector and sets err on invalid input.
[[nodiscard]] inline std::vector<std::string> expected_tensor_names(const Config& c,
                                                                    std::string& err) {
  if (!validate_partition(c, err)) return {};
  std::vector<std::string> names = top_level_names();
  for (std::int32_t layer = 0; layer < c.num_hidden_layers; ++layer) {
    const std::string& t = c.layer_types[static_cast<std::size_t>(layer)];
    std::vector<std::string> layer_names;
    if (t == "linear_attention") layer_names = gdp_layer_names(layer);
    else if (t == "full_attention") layer_names = attention_layer_names(layer);
    else layer_names = mlp_layer_names(layer);
    layer_names.push_back("model.layers." + std::to_string(layer) + ".norm.weight");
    if (is_conditioned_layer(c, layer)) {
      auto cond = loop_conditioning_names(layer);
      layer_names.insert(layer_names.end(), cond.begin(), cond.end());
    }
    names.insert(names.end(), layer_names.begin(), layer_names.end());
  }
  return names;
}

// ---------------------------------------------------------------------------
// Shape table
// ---------------------------------------------------------------------------
struct ShapeExpectation {
  std::vector<std::int64_t> shape;  // empty => pending (see pending_reason)
  bool shape_verified = false;      // follows from config.json alone
  bool layout_verified = false;     // element ordering is stated upstream
  std::string pending_reason;
};

// Parses "model.layers.<n>.mixer.<suffix>" style names. Returns the suffix
// and layer index, or nullopt.
[[nodiscard]] inline std::optional<std::pair<std::int32_t, std::string>> parse_layer_suffix(
    std::string_view name) {
  const std::string_view prefix = "model.layers.";
  if (!name.starts_with(prefix)) return std::nullopt;
  const std::size_t dot = name.find('.', prefix.size());
  if (dot == std::string_view::npos) return std::nullopt;
  std::int32_t layer = 0;
  for (std::size_t i = prefix.size(); i < dot; ++i) {
    if (name[i] < '0' || name[i] > '9') return std::nullopt;
    layer = layer * 10 + (name[i] - '0');
  }
  return std::make_pair(layer, std::string(name.substr(dot + 1)));
}

// Shape for one tensor name. Unknown names yield a pending expectation
// with an explicit reason — callers must treat that as a manifest bug,
// not as freedom to guess.
[[nodiscard]] inline ShapeExpectation expected_shape(std::string_view name, const Config& c) {
  const std::int64_t d = c.hidden_size;
  const std::int64_t v = c.vocab_size;
  const auto pending = [](std::string_view why) {
    ShapeExpectation e;
    e.pending_reason = std::string(why);
    return e;
  };
  if (name == "model.embed_tokens.weight")
    return {{v, d}, true, true, ""};
  if (name == "lm_head.weight") return {{v, d}, true, true, ""};
  if (name == "model.norm_f.weight") return {{d}, true, true, ""};
  if (name == "model.state_update.proj.weight") return {{d, d}, true, true, ""};
  if (name == "model.state_update.proj.bias") return {{d}, true, true, ""};
  if (name == "model.state_update.base_alpha_raw") return {{d}, true, true, ""};
  if (name == "model.loop_seam.entry_norm.weight") return {{d}, true, true, ""};
  // GDP projection out-dims depend on the beta/decay head convention,
  // which the pinned artifacts do not state. Settle from shard headers.
  if (auto parsed = parse_layer_suffix(name)) {
    const std::string& suffix = parsed->second;
    const std::int32_t layer = parsed->first;
    if (layer < 0 || layer >= c.num_hidden_layers) return pending("layer index out of range");
    if (suffix == "norm.weight") return {{d}, true, true, ""};
    if (suffix == "mixer.down_proj.weight") return {{d, c.intermediate_size}, true, true, ""};
    if (suffix == "mixer.up_proj.weight") return {{c.intermediate_size, d}, true, true, ""};
    // Attention-projection shapes apply only when the layer type is
    // known and is full_attention; an empty layer_types vector (a
    // default Config) must never be indexed.
    const bool is_full_attn =
        layer < static_cast<std::int32_t>(c.layer_types.size()) &&
        c.layer_types[static_cast<std::size_t>(layer)] == "full_attention";
    if (suffix == "mixer.q_proj.weight" && is_full_attn)
      return {{c.num_attention_heads * c.head_dim, d}, true, true, ""};
    if (suffix == "mixer.k_proj.weight" && is_full_attn)
      return {{c.num_key_value_heads * c.head_dim, d}, true, true, ""};
    if (suffix == "mixer.v_proj.weight" && is_full_attn)
      return {{c.num_key_value_heads * c.head_dim, d}, true, true, ""};
    // o_proj consumes the full attention output (24 heads x 128).
    if (suffix == "mixer.o_proj.weight")
      return {{d, c.num_attention_heads * c.head_dim}, true, true, ""};
    if (suffix == "mixer.A_log") return {{c.linear_num_value_heads}, true, true, ""};
    if (suffix == "mixer.dt_bias") return {{c.linear_num_value_heads}, true, true, ""};
    if (suffix == "mixer.norm.weight")
      return {{c.linear_num_value_heads * c.linear_value_head_dim}, true, true, ""};
    if (suffix == "mixer.conv1d.weight")
      return {{gdp_conv_channels(c), 1, c.linear_conv_kernel_dim}, true, false,
              "stock convolution channel order is [v updates | k updates | q]"};
    // GDP projection shapes, settled from the pinned shard headers:
    // q [8*64], k [3*8*64], v [3*96*32], z [96*32], a [96], b [3*96],
    // out [3072, 3072].
    if (suffix == "mixer.q_proj.weight") return {{c.linear_num_key_heads * c.linear_key_head_dim, d}, true, true, ""};
    if (suffix == "mixer.k_proj.weight")
      return {{c.linear_num_householder * c.linear_num_key_heads * c.linear_key_head_dim, d}, true, true, ""};
    if (suffix == "mixer.v_proj.weight")
      return {{c.linear_num_householder * c.linear_num_value_heads * c.linear_value_head_dim, d}, true, true, ""};
    if (suffix == "mixer.z_proj.weight" || suffix == "mixer.out_proj.weight")
      return {{c.linear_num_value_heads * c.linear_value_head_dim, d}, true, true, ""};
    if (suffix == "mixer.a_proj.weight") return {{c.linear_num_value_heads, d}, true, true, ""};
    if (suffix == "mixer.b_proj.weight")
      return {{c.linear_num_householder * c.linear_num_value_heads, d}, true, true, ""};
    // Loop-conditioning heads, settled from the pinned shard headers:
    // down [256, d], up [d, 256], beta/gamma/gate [d, 256] + bias [d],
    // adapter_gate [256, 256] + bias [256].
    if (suffix == "loop_conditioning.down_proj.weight")
      return {{c.loop_adapter_rank, d}, true, true, ""};
    if (suffix == "loop_conditioning.up_proj.weight")
      return {{d, c.loop_adapter_rank}, true, true, ""};
    if (suffix == "loop_conditioning.adapter_gate.weight")
      return {{c.loop_adapter_rank, c.loop_adapter_rank}, true, true, ""};
    if (suffix == "loop_conditioning.adapter_gate.bias")
      return {{c.loop_adapter_rank}, true, true, ""};
    if (suffix == "loop_conditioning.beta_head.weight" || suffix == "loop_conditioning.gamma_head.weight" ||
        suffix == "loop_conditioning.gate_head.weight")
      return {{d, c.loop_adapter_rank}, true, true, ""};
    if (suffix == "loop_conditioning.beta_head.bias" || suffix == "loop_conditioning.gamma_head.bias" ||
        suffix == "loop_conditioning.gate_head.bias")
      return {{d}, true, true, ""};
    return pending("unrecognized tensor name");
    return pending("unrecognized tensor name");
  }
  // loop_conditioner / loop_seam heads, settled from the pinned shard
  // headers: mlp.0 [256, 512] (phi_dim 256), mlp.2 [256, 256], seam
  // heads [3072, 256] + bias [3072].
  if (name == "model.loop_conditioner.mlp.0.weight")
    return {{c.loop_conditioning_hidden_size, 2 * c.loop_conditioning_hidden_size}, true, true, ""};
  if (name == "model.loop_conditioner.mlp.0.bias" || name == "model.loop_conditioner.mlp.2.bias")
    return {{c.loop_conditioning_hidden_size}, true, true, ""};
  if (name == "model.loop_conditioner.mlp.2.weight")
    return {{c.loop_conditioning_hidden_size, c.loop_conditioning_hidden_size}, true, true, ""};
  if (name == "model.loop_seam.entry_beta.weight" || name == "model.loop_seam.entry_gamma.weight" ||
      name == "model.loop_seam.exit_gate.weight" || name == "model.loop_seam.input_mix.weight")
    return {{d, c.loop_conditioning_hidden_size}, true, true, ""};
  if (name == "model.loop_seam.entry_beta.bias" || name == "model.loop_seam.entry_gamma.bias" ||
      name == "model.loop_seam.exit_gate.bias" || name == "model.loop_seam.input_mix.bias")
    return {{d}, true, true, ""};
  return pending("unrecognized tensor name");
}

// ---------------------------------------------------------------------------
// Index validation (model.safetensors.index.json)
// ---------------------------------------------------------------------------
// weight_map: tensor name -> shard filename. total_size: metadata total.
// Exact name-set equality, shard whitelist, and pinned total. Anything
// extra, missing, or on an unknown shard fails loudly.
[[nodiscard]] inline bool validate_index(const Config& c,
                                         const std::map<std::string, std::string>& weight_map,
                                         std::int64_t total_size, std::string& err) {
  std::string gen_err;
  const std::vector<std::string> expected = expected_tensor_names(c, gen_err);
  if (expected.empty()) { err = "manifest generation failed: " + gen_err; return false; }
  if (weight_map.size() != expected.size()) {
    err = "index has " + std::to_string(weight_map.size()) + " tensors, expected " +
          std::to_string(expected.size());
    return false;
  }
  for (const auto& name : expected) {
    const auto it = weight_map.find(name);
    if (it == weight_map.end()) { err = "index is missing tensor: " + name; return false; }
    if (it->second != kShard1 && it->second != kShard2) {
      err = "tensor " + name + " is on unexpected shard: " + it->second;
      return false;
    }
  }
  if (total_size != kPinnedTotalSizeBytes) {
    err = "index metadata total_size " + std::to_string(total_size) + " != pinned " +
          std::to_string(kPinnedTotalSizeBytes);
    return false;
  }
  return true;
}

}  // namespace kps::keel::dory2
