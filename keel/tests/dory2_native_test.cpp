// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// Native Dory 2.0 bring-up tests: exact checkpoint/graph manifest
// validation against the pinned staged artifacts, the Dory-geometry GDP
// state step against a hand-computed oracle, and the ELR loop controller
// invariants (budget 1..4, shared recurrent block, saved h_in,
// adaptive-delta, exit-gate graft invariant, budget-dependent
// conditioning). No GPU, no PyTorch, no stock logits are claimed here.
//
// Run: dory2_native_test [dir]   (dir defaults to $DORY2_DIR, then
// ~/models/dory2.0-4b-bf16/nvidia-d6a003a). When the staged artifacts
// are absent, manifest tests against them are skipped with a notice and
// the synthetic manifest tests still run.

#include "kps/keel/dory2_arch.hpp"
#include "kps/keel/dory2_gdp.hpp"
#include "kps/keel/dory2_loop.hpp"
#include "kps/keel/dory2_house_gate.hpp"
#include "kps/keel/dory2_shard.hpp"
#include "kps/keel/dory2_stock_gdp.hpp"
#include "kps/keel/dory2_stock_block.hpp"
#include "kps/keel/dory2_stock_conditioned.hpp"
#include "kps/keel/dory2_stock_sequence.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

namespace {
using namespace kps::keel::dory2;

int failures = 0;
void check(bool ok, const char* label) {
  if (!ok) {
    std::cerr << "FAIL: " << label << '\n';
    ++failures;
  }
}
void near(float actual, float expected, float tol, const char* label) {
  if (std::fabs(actual - expected) > tol) {
    std::cerr << "FAIL: " << label << " actual=" << actual << " expected=" << expected << '\n';
    ++failures;
  }
}

// ---------------------------------------------------------------------------
// Minimal JSON parser (test-only; the shipped headers take parsed values)
// ---------------------------------------------------------------------------
struct Json {
  enum class Type { Null, Bool, Num, Str, Arr, Obj } type = Type::Null;
  bool b = false;
  double num = 0.0;
  std::string str;
  std::vector<Json> arr;
  std::map<std::string, Json> obj;
};
struct JsonParser {
  const char* p;
  explicit JsonParser(const std::string& s) : p(s.data()) {}
  void ws() { while (*p == ' ' || *p == '\n' || *p == '\r' || *p == '\t') ++p; }
  Json value() {
    ws();
    Json j;
    switch (*p) {
      case '{':
        j.type = Json::Type::Obj; ++p;
        ws();
        if (*p == '}') { ++p; return j; }
        for (;;) {
          ws();  // after a comma the next key follows whitespace
          std::string key = str();
          ws(); ++p;  // ':'
          j.obj[key] = value();
          ws();
          if (*p == ',') { ++p; continue; }
          ++p;  // '}'
          return j;
        }
      case '[':
        j.type = Json::Type::Arr; ++p; ws();
        if (*p == ']') { ++p; return j; }
        for (;;) {
          j.arr.push_back(value());
          ws();
          if (*p == ',') { ++p; continue; }
          ++p;
          return j;
        }
      case '"': j.type = Json::Type::Str; j.str = str(); return j;
      case 't': p += 4; j.type = Json::Type::Bool; j.b = true; return j;
      case 'f': p += 5; j.type = Json::Type::Bool; j.b = false; return j;
      case 'n': p += 4; return j;
      default: {
        char* end = nullptr;
        j.num = std::strtod(p, &end);
        p = end;
        j.type = Json::Type::Num;
        return j;
      }
    }
  }
  std::string str() {
    ++p;  // opening quote
    std::string out;
    while (*p && *p != '"') {
      if (*p == '\\') { ++p; out += *p; }
      else out += *p;
      ++p;
    }
    ++p;
    return out;
  }
};
bool read_file(const std::string& path, std::string& out) {
  std::ifstream in(path, std::ios::binary);
  if (!in) return false;
  std::ostringstream ss;
  ss << in.rdbuf();
  out = ss.str();
  return true;
}
const Json* find(const Json& j, const char* key) {
  auto it = j.obj.find(key);
  return it == j.obj.end() ? nullptr : &it->second;
}
std::int32_t get_int(const Json& j, const char* key, std::int32_t fallback) {
  const Json* v = find(j, key);
  return v && v->type == Json::Type::Num ? static_cast<std::int32_t>(v->num) : fallback;
}
Config config_from_json(const Json& j) {
  Config c;
  c.vocab_size = get_int(j, "vocab_size", c.vocab_size);
  c.hidden_size = get_int(j, "hidden_size", c.hidden_size);
  c.num_hidden_layers = get_int(j, "num_hidden_layers", c.num_hidden_layers);
  c.num_attention_heads = get_int(j, "num_attention_heads", c.num_attention_heads);
  c.num_key_value_heads = get_int(j, "num_key_value_heads", c.num_key_value_heads);
  c.head_dim = get_int(j, "head_dim", c.head_dim);
  c.intermediate_size = get_int(j, "intermediate_size", c.intermediate_size);
  c.linear_num_value_heads = get_int(j, "linear_num_value_heads", c.linear_num_value_heads);
  c.linear_value_head_dim = get_int(j, "linear_value_head_dim", c.linear_value_head_dim);
  c.linear_num_key_heads = get_int(j, "linear_num_key_heads", c.linear_num_key_heads);
  c.linear_key_head_dim = get_int(j, "linear_key_head_dim", c.linear_key_head_dim);
  c.linear_conv_kernel_dim = get_int(j, "linear_conv_kernel_dim", c.linear_conv_kernel_dim);
  c.linear_num_householder = get_int(j, "linear_num_householder", c.linear_num_householder);
  c.n_input_layers = get_int(j, "n_input_layers", c.n_input_layers);
  c.n_recurrent_layers = get_int(j, "n_recurrent_layers", c.n_recurrent_layers);
  c.n_output_layers = get_int(j, "n_output_layers", c.n_output_layers);
  c.n_recurrent_loops = get_int(j, "n_recurrent_loops", c.n_recurrent_loops);
  c.loop_conditioning_hidden_size = get_int(j, "loop_conditioning_hidden_size", c.loop_conditioning_hidden_size);
  c.loop_conditioning_max_loops = get_int(j, "loop_conditioning_max_loops", c.loop_conditioning_max_loops);
  c.loop_adapter_rank = get_int(j, "loop_adapter_rank", c.loop_adapter_rank);
  if (const Json* lt = find(j, "layer_types")) {
    for (const auto& e : lt->arr) c.layer_types.push_back(e.str);
  }
  return c;
}

// ---------------------------------------------------------------------------
// Manifest tests
// ---------------------------------------------------------------------------
void test_synthetic_manifest() {
  Config c;  // pinned defaults
  c.layer_types = {
      "linear_attention", "mlp", "linear_attention", "mlp", "linear_attention",
      "full_attention", "mlp", "linear_attention", "mlp", "linear_attention",
      "mlp", "linear_attention", "full_attention", "mlp", "linear_attention",
      "mlp", "linear_attention", "mlp", "linear_attention", "full_attention",
      "mlp", "linear_attention", "mlp", "linear_attention", "mlp",
      "linear_attention", "full_attention", "mlp", "linear_attention", "mlp",
      "linear_attention", "mlp", "linear_attention", "full_attention", "mlp",
      "linear_attention", "mlp", "linear_attention", "mlp", "linear_attention",
      "mlp", "linear_attention", "full_attention", "mlp", "linear_attention",
      "mlp", "linear_attention", "mlp", "linear_attention", "mlp",
      "linear_attention", "mlp"};
  std::string err;
  check(validate_partition(c, err), "partition validates");
  const auto names = expected_tensor_names(c, err);
  check(names.size() == 774, "expected manifest has 774 names");
  std::map<std::string, std::string> wm;
  for (const auto& n : names) wm[n] = kShard1;
  check(validate_index(c, wm, kPinnedTotalSizeBytes, err), "synthetic index validates");
  // Negative cases.
  auto bad = wm;
  bad.erase("model.layers.0.mixer.A_log");
  check(!validate_index(c, bad, kPinnedTotalSizeBytes, err), "missing tensor rejected");
  check(!validate_index(c, wm, 42, err), "wrong total_size rejected");
  bad = wm;
  bad["model.norm_f.weight"] = "model-99999-of-99999.safetensors";
  check(!validate_index(c, bad, kPinnedTotalSizeBytes, err), "unknown shard rejected");
  // Conditioned-layer boundary: input layers carry no loop_conditioning.
  check(!is_conditioned_layer(c, 13) && is_conditioned_layer(c, 14) && is_conditioned_layer(c, 51),
        "conditioning starts at layer 14");
  check(section_of(c, 13) == Section::Input && section_of(c, 14) == Section::Recurrent &&
            section_of(c, 37) == Section::Recurrent && section_of(c, 38) == Section::Output,
        "section boundaries 14/24/14");
  // Shape table honesty.
  const auto emb = expected_shape("model.embed_tokens.weight", c);
  check(emb.shape_verified && emb.shape.size() == 2 && emb.shape[0] == 131072 && emb.shape[1] == 3072,
        "embedding shape verified from config");
  // Shape table, settled from the pinned shard headers.
  const auto gdp_q = expected_shape("model.layers.14.mixer.q_proj.weight", c);
  check(gdp_q.shape_verified && gdp_q.shape.size() == 2 && gdp_q.shape[0] == 512 && gdp_q.shape[1] == 3072,
        "GDP q_proj shape [512, 3072] settled");
  const auto gdp_b = expected_shape("model.layers.14.mixer.b_proj.weight", c);
  check(gdp_b.shape_verified && gdp_b.shape[0] == 288, "GDP b_proj shape [288, 3072] (3 x 96 value heads)");
  const auto gdp_a = expected_shape("model.layers.14.mixer.A_log", c);
  check(gdp_a.shape_verified && gdp_a.shape[0] == 96, "A_log is per value head [96]");
  const auto conv = expected_shape("model.layers.0.mixer.conv1d.weight", c);
  check(conv.shape_verified && !conv.layout_verified && conv.shape.size() == 3 && conv.shape[0] == 11264 &&
            conv.shape[1] == 1 && conv.shape[2] == 4,
        "conv1d shape [11264, 1, 4] settled, channel layout pending");
  const auto cond = expected_shape("model.layers.14.loop_conditioning.beta_head.weight", c);
  check(cond.shape_verified && cond.shape[0] == 3072 && cond.shape[1] == 256, "loop head shape [3072, 256]");
  const auto mlp_up = expected_shape("model.layers.1.mixer.up_proj.weight", c);
  check(mlp_up.shape_verified && mlp_up.shape[0] == 12288 && mlp_up.shape[1] == 3072, "MLP up shape");
  check(gdp_conv_channels(c) == 11264 && gdp_state_floats(c) == 196608 && gdp_group_size(c) == 12,
        "GDP derived dimensions 11264 / 196608 / 12");
}

void test_staged_artifacts(const std::string& dir) {
  std::string raw, idx_raw;
  if (!read_file(dir + "/config.json", raw) || !read_file(dir + "/model.safetensors.index.json", idx_raw)) {
    std::cout << "SKIP staged manifest test: artifacts not found under " << dir << '\n';
    return;
  }
  Config c = config_from_json(JsonParser(raw).value());
  std::string err;
  check(validate_partition(c, err), "staged config partition");
  const Json idx = JsonParser(idx_raw).value();
  std::map<std::string, std::string> wm;
  if (const Json* map = find(idx, "weight_map")) {
    for (const auto& [k, v] : map->obj) wm[k] = v.str;
  }
  const Json* meta = find(idx, "metadata");
  const std::int64_t total = meta && find(*meta, "total_size")
                                 ? static_cast<std::int64_t>(find(*meta, "total_size")->num)
                                 : -1;
  check(validate_index(c, wm, total, err), "staged index validates against manifest");
  if (!err.empty() && false) std::cerr << err << '\n';
}

// ---------------------------------------------------------------------------
// GDP hand oracle
// Geometry: 1 key head, key_dim 2, 2 value heads, value_dim 2, H=1, K=4.
// Current-tap convolution is identity before SiLU. Both value heads
// share one key head. Unequal values distinguish grouped RMSNorm from
// independently normalizing each value head.
// ---------------------------------------------------------------------------
void test_gdp_oracle() {
  GdpGeometry g{1, 2, 2, 2, 1, 4};
  const std::vector<float> conv_w = [] {
    std::vector<float> w(8 * 4, 0.0f);
    for (std::int32_t ch = 0; ch < 8; ++ch) w[static_cast<std::size_t>(ch) * 4 + 3] = 1.0f;
    return w;
  }();
  GdpState state = GdpState::zero(g);
  GdpStepInput in;
  std::vector<float> qv = {2.0f, 0.0f};
  std::vector<float> kv = {2.0f, 0.0f};
  std::vector<float> vv = {1.0f, 0.0f, 2.0f, 0.0f};
  std::vector<float> decayv = {-30.0f, -30.0f};
  std::vector<float> betav = {0.0f, 0.0f};
  std::vector<float> gatev = {20.0f, 20.0f, 20.0f, 20.0f};
  std::vector<float> a_logv = {0.0f, 0.0f};
  std::vector<float> dtv = {0.0f, 0.0f};
  std::vector<float> normwv = {1.0f, 1.0f, 1.0f, 1.0f};
  in.q = qv;
  in.k = kv;
  in.v = vv;
  in.decay = decayv;
  in.beta = betav;
  in.gate = gatev;
  in.conv_w = conv_w;
  in.a_log = a_logv;
  in.dt_bias = dtv;
  in.norm_w = normwv;
  std::vector<float> out(4);
  std::string err;
  check(gdp_step_single_token(g, state, in, out, err), "GDP oracle step runs");
  const float v0 = 1.0f / (1.0f + std::exp(-1.0f));
  const float v1 = 2.0f / (1.0f + std::exp(-2.0f));
  const float group_rms = std::sqrt((v0 * v0 + v1 * v1) / 4.0f);
  near(out[0], v0 / group_rms, 1e-4f, "GDP head0 uses the shared key-group norm");
  near(out[1], 0.0f, 1e-6f, "GDP head0 dim1 is zero");
  near(out[2], v1 / group_rms, 1e-4f, "GDP head1 uses the shared key-group norm");
  near(out[3], 0.0f, 1e-6f, "GDP head1 dim1 is zero");
  near(state.s[0], 0.5f * v0, 1e-5f, "GDP head0 owns its state");
  near(state.s[4], 0.5f * v1, 1e-5f, "GDP head1 owns its state");
  check(state.conv.size() == 3 * 8, "conv history size 3 taps x 8 channels");
  near(state.conv[2 * 8], 1.0f, 0.0f, "stock conv history starts with V");
  near(state.conv[2 * 8 + 6], 2.0f, 0.0f, "stock conv history ends with Q");
  near(state.conv[0], 0.0f, 0.0f, "conv history oldest tap still zero");
  // Shape rejection: wrong beta size fails without touching state.
  GdpStepInput bad = in;
  std::vector<float> bad_beta = {0.0f};
  bad.beta = bad_beta;
  const auto before = state;
  check(!gdp_step_single_token(g, state, bad, out, err), "GDP bad beta size rejected");
  check(state.s == before.s && state.conv == before.conv, "GDP state untouched on failure");
  // Dory geometry sizes.
  const GdpGeometry stock = kDory2GdpGeometry;
  GdpState stock_state = GdpState::zero(stock);
  check(stock_state.s.size() == 196608 && stock_state.conv.size() == 3 * 11264,
        "Dory GDP state sizes 196608 / 33792");
}

// ---------------------------------------------------------------------------
// Loop controller
// ---------------------------------------------------------------------------
LoopConditioner identity_phi_conditioner() {
  LoopConditioner cond;
  cond.activation = LoopConditionerActivation::Relu;
  cond.phi = [](double x) { return std::vector<float>{static_cast<float>(x)}; };
  // c = tau only (first: weight [1,0] over [phi(tau), phi(kappa)])
  cond.first.weight = {1.0f, 0.0f};
  cond.first.bias = {0.0f};
  cond.second.weight = {1.0f};
  cond.second.bias = {0.0f};
  return cond;
}
void test_loop_conditioning() {
  std::string err;
  const auto cond = identity_phi_conditioner();
  const auto c11 = loop_conditioning_vector(1, 1, 4, cond, err);
  const auto c14 = loop_conditioning_vector(1, 4, 4, cond, err);
  check(c11.size() == 1 && c14.size() == 1, "conditioning vector shape");
  near(c11[0], 1.0f, 1e-6f, "budget 1: tau = 1");
  near(c14[0], 0.25f, 1e-6f, "budget 4 loop 1: tau = 0.25 (prefix != budget 1)");
  const auto cout = output_conditioning_vector(2, 4, cond, err);
  near(cout[0], 1.0f, 1e-6f, "output block conditioning tau = 1");
  check(!valid_loop_budget(0) && !valid_loop_budget(5) && valid_loop_budget(1) && valid_loop_budget(4),
        "loop budgets are exactly 1..4");
}

void test_elr_loop_invariants() {
  // d = 2. Input block: identity (counts calls). Recurrent: identity on z.
  // State update: proj zero => sigmoid(0) * softplus(0) = 0.5 * ln2.
  // Exit gate zero => loops >= 2 leave the state unchanged (graft invariant).
  int input_calls = 0, recurrent_calls = 0, output_calls = 0;
  InputBlockFn input_block = [&](std::span<const float> e) {
    ++input_calls;
    return std::vector<float>(e.begin(), e.end());
  };
  RecurrentBlockFn recurrent_block = [&](std::span<const float> z, const std::vector<float>&) {
    ++recurrent_calls;
    return std::vector<float>(z.begin(), z.end());
  };
  OutputBlockFn output_block = [&](std::span<const float> s, const std::vector<float>&) {
    ++output_calls;
    return std::vector<float>(s.begin(), s.end());
  };
  LoopSeam seam;
  seam.entry_norm = {1.0f, 1.0f};
  seam.entry_beta = LinearHead{{0.0f, 0.0f}, {0.0f, 0.0f}};
  seam.entry_gamma = LinearHead{{0.0f, 0.0f}, {0.0f, 0.0f}};
  seam.input_mix = LinearHead{{0.0f, 0.0f}, {0.0f, 0.0f}};
  seam.exit_gate = LinearHead{{0.0f, 0.0f}, {0.0f, 0.0f}};
  StateUpdate upd;
  upd.proj = LinearHead{std::vector<float>(4, 0.0f), {0.0f, 0.0f}};
  upd.base_alpha_raw = {0.0f, 0.0f};
  const auto cond = identity_phi_conditioner();
  const std::vector<float> emb = {3.0f, 5.0f};
  LoopRunResult result;
  std::string err;
  check(run_elr_loops(emb, 4, 4, input_block, recurrent_block, output_block, cond, seam, upd, 1e-5f,
                      result, err),
        "ELR k=4 run succeeds");
  check(input_calls == 1 && recurrent_calls == 4 && output_calls == 1,
        "ownership: input once, shared recurrent 4x, output once");
  check(result.h_in == emb, "saved h_in is the input block result");
  check(result.loop_states.size() == 4, "one state per loop");
  // Loop 1: s1 = h_in + (0.5*ln2) * (2*h_in - h_in) = (1 + 0.5*ln2) * h_in.
  const float step = 1.0f + 0.5f * std::log(2.0f);
  near(result.loop_states[0][0], step * 3.0f, 1e-5f, "loop 1 adaptive-delta step");
  near(result.loop_states[0][1], step * 5.0f, 1e-5f, "loop 1 adaptive-delta step dim1");
  // Graft invariant: zero exit gate => loops 2..4 leave the state exactly.
  check(result.loop_states[1] == result.loop_states[0] && result.loop_states[2] == result.loop_states[0] &&
            result.loop_states[3] == result.loop_states[0],
        "zero exit gate: later loops leave state unchanged");
  // Budget 1: same first-loop conditioning as k=1 run, different from k=4.
  input_calls = recurrent_calls = output_calls = 0;
  LoopRunResult r1;
  check(run_elr_loops(emb, 1, 4, input_block, recurrent_block, output_block, cond, seam, upd, 1e-5f, r1, err),
        "ELR k=1 run succeeds");
  check(recurrent_calls == 1 && r1.conditioning[0] != result.conditioning[0],
        "budget-1 conditioning differs from budget-4 loop-1 conditioning");
  check(!run_elr_loops(emb, 5, 4, input_block, recurrent_block, output_block, cond, seam, upd, 1e-5f, r1, err),
        "budget 5 rejected");
  // Entry: loop 1 returns s_tilde unchanged (z1 = 2*h_in).
  const std::vector<float> st = {6.0f, 10.0f};
  const auto z1 = loop_entry(1, st, emb, {1.0f}, seam, 1e-5f, err);
  check(z1 == st, "loop 1 entry is the unmodulated s_tilde");
}

void test_layer_modulation_identity() {
  LoopLayerModulation mod;
  mod.gamma_head = LinearHead{{0.0f, 0.0f}, {0.0f, 0.0f}};
  mod.beta_head = LinearHead{{0.0f, 0.0f}, {0.0f, 0.0f}};
  mod.gate_head = LinearHead{{0.0f, 0.0f}, {0.0f, 0.0f}};
  mod.adapter_gate = LinearHead{{0.0f}, {0.0f}};
  mod.down_proj = {0.0f, 0.0f};
  mod.up_proj = {0.0f, 0.0f};
  const std::vector<float> x = {3.0f, 4.0f};
  const std::vector<float> normed = {1.5f, 2.0f};  // pre-computed normed input
  ModulatedLayerResult out;
  std::string err;
  check(apply_loop_layer_modulation(x, normed, {0.5f}, mod, [](std::span<const float> v) {
          return std::vector<float>(v.begin(), v.end());
        }, out, err),
        "zero-head modulation runs");
  near(out.x_hat[0], 1.5f, 1e-6f, "zero heads: x_hat = normed input");
  near(out.output[0], 3.0f + 1.5f, 1e-6f, "zero heads: output = x + f(x_hat)");
}

// ---------------------------------------------------------------------------
// Stock-weighted proof: layer 0 GDP from the pinned shard, input = BOS
// embedding row. Expected values come from an independent pure-Python
// float64 oracle over the same BF16 weights (stdlib only, no torch).
// ---------------------------------------------------------------------------
void test_stock_gdp_layer(const std::string& dir) {
  if (dir.empty()) return;
  const std::string shard = dir + "/model-00001-of-00002.safetensors";
  std::ifstream probe(shard, std::ios::binary);
  if (!probe) {
    std::cout << "SKIP stock GDP test: shard not present at " << shard << '\n';
    return;
  }
  std::string err;
  const auto load = [&](const char* name, ShardTensor& t) {
    const bool ok = load_bf16_tensor(shard, name, t, err);
    check(ok, name);
    return ok;
  };
  ShardTensor emb, q, k, v, z, a, b, out_w, conv, a_log, dt, mixer_norm, layer_norm;
  if (!load("model.embed_tokens.weight", emb) || !load("model.layers.0.mixer.q_proj.weight", q) ||
      !load("model.layers.0.mixer.k_proj.weight", k) || !load("model.layers.0.mixer.v_proj.weight", v) ||
      !load("model.layers.0.mixer.z_proj.weight", z) || !load("model.layers.0.mixer.a_proj.weight", a) ||
      !load("model.layers.0.mixer.b_proj.weight", b) ||
      !load("model.layers.0.mixer.out_proj.weight", out_w) ||
      !load("model.layers.0.mixer.conv1d.weight", conv) || !load("model.layers.0.mixer.A_log", a_log) ||
      !load("model.layers.0.mixer.dt_bias", dt) || !load("model.layers.0.mixer.norm.weight", mixer_norm) ||
      !load("model.layers.0.norm.weight", layer_norm))
    return;
  // Shard shapes must match the settled shape table.
  const Config cfg;
  auto shape_ok = [&](const char* name, const ShardTensor& t) {
    const auto exp = expected_shape(name, cfg);
    check(exp.shape_verified && exp.shape == t.shape, name);
  };
  shape_ok("model.embed_tokens.weight", emb);
  shape_ok("model.layers.0.mixer.q_proj.weight", q);
  shape_ok("model.layers.0.mixer.b_proj.weight", b);
  shape_ok("model.layers.0.mixer.conv1d.weight", conv);
  ShardTensor missing;
  check(!load_bf16_tensor(shard, "model.layers.0.mixer.nope", missing, err), "missing tensor rejected");
  // Run the stock layer on the BOS embedding row.
  std::vector<float> x(emb.values.begin() + 3072, emb.values.begin() + 2 * 3072);
  StockGdpLayer layer;
  layer.q_proj = q.values;
  layer.k_proj = k.values;
  layer.v_proj = v.values;
  layer.z_proj = z.values;
  layer.a_proj = a.values;
  layer.b_proj = b.values;
  layer.out_proj = out_w.values;
  layer.conv_w = conv.values;
  layer.a_log = a_log.values;
  layer.dt_bias = dt.values;
  layer.norm_w = mixer_norm.values;
  layer.layer_norm_w = layer_norm.values;
  GdpState state = GdpState::zero(kDory2GdpGeometry);
  std::vector<float> out(3072);
  check(stock_gdp_layer_forward(x, layer, state, out, 1e-5f, err), "stock GDP layer forward runs");
  const float expected_first_16[16] = {4.149225284e-03f, 3.959822335e-02f, -1.150292035e-02f, 4.350119180e-02f, -7.132404821e-04f, 4.476004218e-02f, 5.242471882e-03f, -2.059785452e-02f, 4.199758683e-02f, 1.343445006e-02f, 1.565381817e-02f, -1.849897129e-02f, 1.256707429e-02f, 3.648955064e-03f, 2.449647928e-02f, -3.767734995e-02f};
  for (std::int32_t i = 0; i < 16; ++i)
    near(out[static_cast<std::size_t>(i)], expected_first_16[i], 2e-4f, "stock GDP layer output matches oracle");
  double sum = 0.0;
  float mx = 0.0f;
  for (float v : out) {
    sum += v;
    mx = std::max(mx, std::fabs(v));
  }
  near(static_cast<float>(sum), 7.069731487e-01f, 1e-3f, "stock GDP layer output sum matches oracle");
  near(mx, 5.421191878e-01f, 1e-4f, "stock GDP layer output max_abs matches oracle");
}

// ---------------------------------------------------------------------------
// House budget gate: decides before recurrence, isolated from state.
// ---------------------------------------------------------------------------
void test_house_gate() {
  std::string err;
  BudgetRequest explicit_req;
  explicit_req.explicit_k = 4;
  const auto d_explicit = fixed_budget_gate(explicit_req, 2, 4, err);
  check(d_explicit.has_value() && d_explicit->k == 4 && d_explicit->from_explicit,
        "explicit budget wins");
  BudgetRequest plain;
  const auto d_default = fixed_budget_gate(plain, 2, 4, err);
  check(d_default.has_value() && d_default->k == 2 && !d_default->from_explicit, "default budget 2");
  BudgetRequest bad;
  bad.explicit_k = 5;
  check(!fixed_budget_gate(bad, 2, 4, err).has_value(), "explicit budget 5 rejected, not clamped");
  check(!fixed_budget_gate(plain, 0, 4, err).has_value(), "invalid default budget rejected");
  // Gate runs first; recurrent block sees conditioning derived from the
  // gated budget (tau = 1/4 for loop 1 of 4, not tau = 1).
  const auto cond = identity_phi_conditioner();
  LoopSeam seam;
  seam.entry_norm = {1.0f, 1.0f};
  seam.entry_beta = LinearHead{{0.0f, 0.0f}, {0.0f, 0.0f}};
  seam.entry_gamma = LinearHead{{0.0f, 0.0f}, {0.0f, 0.0f}};
  seam.input_mix = LinearHead{{0.0f, 0.0f}, {0.0f, 0.0f}};
  seam.exit_gate = LinearHead{{0.0f, 0.0f}, {0.0f, 0.0f}};
  StateUpdate upd;
  upd.proj = LinearHead{std::vector<float>(4, 0.0f), {0.0f, 0.0f}};
  upd.base_alpha_raw = {0.0f, 0.0f};
  int recurrent_calls = 0;
  float first_conditioning = -1.0f;
  InputBlockFn input_block = [](std::span<const float> e) {
    return std::vector<float>(e.begin(), e.end());
  };
  RecurrentBlockFn recurrent_block = [&](std::span<const float> z, const std::vector<float>& c) {
    if (recurrent_calls == 0) first_conditioning = c.empty() ? -1.0f : c[0];
    ++recurrent_calls;
    return std::vector<float>(z.begin(), z.end());
  };
  OutputBlockFn output_block = [](std::span<const float> s, const std::vector<float>&) {
    return std::vector<float>(s.begin(), s.end());
  };
  BudgetGateFn gate = [](const BudgetRequest& r) {
    std::string gate_err;
    return fixed_budget_gate(r, 2, 4, gate_err);
  };
  LoopRunResult result;
  BudgetDecision decision;
  const std::vector<float> emb = {3.0f, 5.0f};
  check(run_elr_loops_with_gate(emb, explicit_req, gate, 4, input_block, recurrent_block, output_block, cond,
                                seam, upd, 1e-5f, result, decision, err),
        "gated run succeeds");
  check(decision.k == 4 && recurrent_calls == 4, "gate chose 4 before conditioning");
  near(first_conditioning, 0.25f, 1e-6f, "first loop conditioning uses gated budget tau=1/4");
}

// ---------------------------------------------------------------------------
// Stock input block 0..13 on one real token (BOS embedding row),
// checked at every layer boundary against the independent FP64 oracle.
// ---------------------------------------------------------------------------
void test_stock_input_block(const std::string& dir) {
  if (dir.empty()) return;
  const std::string shard = dir + "/model-00001-of-00002.safetensors";
  std::ifstream probe(shard, std::ios::binary);
  if (!probe) {
    std::cout << "SKIP stock input block test: shard not present at " << shard << '\n';
    return;
  }
  StockTensorLoader load = [&](const std::string& name, ShardTensor& t, std::string& err) {
    return load_bf16_tensor(shard, name, t, err);
  };
  ShardTensor emb;
  std::string err;
  if (!load("model.embed_tokens.weight", emb, err)) return;
  std::vector<float> x(emb.values.begin() + 3072, emb.values.begin() + 2 * 3072);
  std::vector<float> out(3072);
  std::vector<std::vector<float>> boundary;
  // Layer schedule comes from the parsed pinned config, never hardcoded.
  std::string cfg_raw;
  check(read_file(dir + "/config.json", cfg_raw), "pinned config readable");
  const Config pinned_cfg = config_from_json(JsonParser(cfg_raw).value());
  std::string cfg_err;
  check(validate_partition(pinned_cfg, cfg_err), "parsed config partition validates");
  check(stock_input_block_forward(x, load, pinned_cfg.layer_types, nullptr, nullptr, out, &boundary, 1e-5f, err),
        "stock input block 0..13 runs on one token");
  check(boundary.size() == 14, "one boundary state per input-block layer");
  // Oracle boundary values (independent FP64 reference, same weights).
  // Per layer: first 4 hidden values, sum, max_abs.
  struct Bound {
    float first4[4];
    float sum;
    float max_abs;
  };
  static const Bound kExpected[14] = {
      {{4.149225284e-03f, 3.959822335e-02f, -1.150292035e-02f, 4.350119180e-02f}, 7.069731487e-01f, 5.421191878e-01f},
      {{5.066226579e-03f, 7.706239358e-02f, 2.205677401e-02f, 9.491946926e-02f}, 4.642576568e-01f, 2.755410997e-01f},
      {{1.426122379e-02f, 1.033207130e-01f, 1.935392158e-02f, 1.460548687e-01f}, -7.428227173e-02f, 4.076917007e-01f},
      {{3.717943635e-02f, 5.513436792e-02f, -8.093833075e-05f, 2.655815030e-01f}, -1.723916058e+00f, 6.026977776e-01f},
      {{-4.787669227e-03f, 8.114674369e-02f, 1.325749683e-02f, 3.238003641e-01f}, -1.013980712e+00f, 6.078011428e-01f},
      {{1.266476856e-02f, 9.164688855e-02f, 2.603210109e-02f, 3.289366411e-01f}, -1.836884265e+00f, 1.009797707e+00f},
      {{-5.412960221e-02f, 2.013112906e-01f, 5.387302650e-02f, 4.848368450e-01f}, -3.184688903e+00f, 7.216068290e-01f},
      {{-4.222911261e-03f, 2.518427952e-01f, 3.843753083e-02f, 4.135292176e-01f}, -2.794212699e+00f, 3.243433132e+00f},
      {{-8.388480782e-04f, 2.604505281e-01f, 2.619857135e-02f, 4.496188279e-01f}, 2.028812314e+00f, 2.675720456e+00f},
      {{-9.989816399e-02f, 2.270914096e-01f, -3.231766491e-01f, 2.356509163e-01f}, 1.126069492e+01f, 2.460787633e+00f},
      {{-1.194445085e-01f, 3.281227144e-01f, -4.708260253e-01f, -4.997820914e-01f}, 1.975625090e+02f, 5.183619658e+02f},
      {{-1.170276007e-01f, 3.068265406e-01f, -4.864989094e-01f, -5.145617152e-01f}, 1.963267913e+02f, 5.184281110e+02f},
      {{-1.118825162e-01f, 3.216319830e-01f, -4.414015286e-01f, -5.232383263e-01f}, 1.966080459e+02f, 5.185423258e+02f},
      {{-2.030069782e-01f, 2.810386870e-01f, -4.255565945e-01f, -5.350778717e-01f}, 2.003319162e+02f, 5.185865473e+02f}};
  if (boundary.size() == 14) {
    for (std::int32_t layer = 0; layer < 14; ++layer) {
      for (std::int32_t i = 0; i < 4; ++i)
        near(boundary[static_cast<std::size_t>(layer)][static_cast<std::size_t>(i)],
             kExpected[layer].first4[i], 5e-3f, "input-block boundary first4 matches FP64 oracle");
      double sum = 0.0;
      float mx = 0.0f;
      for (float v : boundary[static_cast<std::size_t>(layer)]) {
        sum += v;
        mx = std::max(mx, std::fabs(v));
      }
      near(static_cast<float>(sum), kExpected[layer].sum,
           std::max(0.05f, 0.005f * std::fabs(kExpected[layer].sum)),
           "input-block boundary sum matches FP64 oracle");
      near(mx, kExpected[layer].max_abs, std::max(0.005f, 0.01f * kExpected[layer].max_abs),
           "input-block boundary max_abs matches FP64 oracle");
    }
    check(std::isfinite(boundary.back()[0]) && std::isfinite(boundary.back()[3071]),
          "final hidden state finite");
  }
}

// Synthetic ownership units: MLP ReLU^2 and attention GQA grouping.
void test_stock_block_units() {
  std::string err;
  // MLP: up row 0 = 1 for input 0 only; down row 0 = 1 for act 0 only;
  // norm weight 1. x = [1, 0, ...]: RMSNorm(1,0,...) = sqrt(3072)*1...
  // Use x with one nonzero dim: RMSNorm gives x * sqrt(3072) at dim 0.
  std::vector<float> x(3072, 0.0f);
  x[0] = 1.0f;
  std::vector<float> up_w(12288 * 3072, 0.0f);
  up_w[0] = 1.0f;  // act[0] = (sqrt(3072))^2 = 3072
  std::vector<float> down_w(3072 * 12288, 0.0f);
  down_w[0] = 1.0f;  // out[0] = x[0] + 3072
  std::vector<float> norm_w(3072, 1.0f);
  std::vector<float> out(3072);
  check(stock_mlp_layer_forward(x, up_w, down_w, norm_w, out, 1e-5f, err), "MLP unit runs");
  const float xn0 = 1.0f / std::sqrt(1.0f / 3072.0f + 1e-5f);
  near(out[0], 1.0f + xn0 * xn0, 1e-4f, "MLP ReLU^2: act = xn^2");
  near(out[1], 0.0f, 1e-6f, "MLP residual only at dim 1");
  // Attention: v row for KV head 2, dim 0 = 1 for input 0; o row 0
  // picks attn dim 0. Query head 6 must read KV head 2 (6/3).
  std::vector<float> q_w(3072 * 3072, 0.0f), k_w(1024 * 3072, 0.0f), v_w(1024 * 3072, 0.0f),
      o_w(3072 * 3072, 0.0f);
  v_w[2 * 128 * 3072 + 0] = 1.0f;  // KV head 2, dim 0 <- input dim 0
  o_w[0] = 1.0f;                   // out dim 0 <- attn dim 0
  std::vector<float> aout(3072);
  check(stock_attention_layer_forward(x, q_w, k_w, v_w, o_w, norm_w, aout, 1e-5f, err),
        "attention unit runs");
  // attn dim 0 is query head 0 -> KV head 0, not head 2: out[0] = x[0].
  near(aout[0], 1.0f, 1e-6f, "attention: query head 0 reads KV head 0");
  // And a head-6 readout: o row 0 <- attn dim 6*128 (head 6 -> KV head 2).
  std::vector<float> o_w2(3072 * 3072, 0.0f);
  o_w2[6 * 128] = 1.0f;
  std::vector<float> aout2(3072);
  check(stock_attention_layer_forward(x, q_w, k_w, v_w, o_w2, norm_w, aout2, 1e-5f, err),
        "attention head-6 unit runs");
  near(aout2[0], 1.0f + xn0, 1e-4f, "attention: query head 6 reads KV head 2");
}

// First fetch error is preserved: a missing mixer tensor must surface
// its own name, not the generic dimension error.
void test_conditioned_error_preservation(const std::string& dir) {
  if (dir.empty()) return;
  const std::string shard1 = dir + "/model-00001-of-00002.safetensors";
  const std::string shard2 = dir + "/model-00002-of-00002.safetensors";
  std::ifstream probe(shard1, std::ios::binary);
  if (!probe) return;
  StockTensorLoader load = [&](const std::string& name, ShardTensor& t, std::string& e) {
    if (name == "model.layers.14.mixer.v_proj.weight") {
      e = "tensor not found in shard: " + name;
      return false;
    }
    return load_bf16_tensor(shard1, name, t, e) || load_bf16_tensor(shard2, name, t, e);
  };
  std::vector<float> x(3072, 0.1f);
  std::vector<float> c(256, 0.0f);
  GdpState state = GdpState::zero(kDory2GdpGeometry);
  std::vector<float> out(3072);
  std::string err;
  check(!stock_conditioned_layer_forward(x, "linear_attention", 14, load, c, state, nullptr, out, 1e-5f, err),
        "conditioned layer rejects missing mixer tensor");
  check(err.find("model.layers.14.mixer.v_proj.weight") != std::string::npos,
        "first fetch error names the missing tensor");
  check(err.find("wrong dimension") == std::string::npos, "generic mixer-size error not substituted");
}


// ---------------------------------------------------------------------------
// K=1 stock loop conditioning: the native conditioning vector must
// match the banked pinned conditioner oracle for all 10 (budget, step)
// pairs, and the full K=1 forward (input block -> recurrent -> output
// -> norm_f) must match the independent FP64 oracle at each boundary.
// ---------------------------------------------------------------------------
void test_stock_k1_conditioning(const std::string& dir) {
  if (dir.empty()) return;
  const std::string shard1 = dir + "/model-00001-of-00002.safetensors";
  const std::string shard2 = dir + "/model-00002-of-00002.safetensors";
  std::ifstream probe(shard2, std::ios::binary);
  if (!probe) {
    std::cout << "SKIP K=1 conditioning test: shard 2 not present\n";
    return;
  }
  std::string err;
  auto load_any = [&](const std::string& name, ShardTensor& t, std::string& e) {
    return load_bf16_tensor(shard1, name, t, e) || load_bf16_tensor(shard2, name, t, e);
  };
  // Conditioning vector vs banked oracle (FP64 reference, all 10 rows).
  ShardTensor mlp0w, mlp0b, mlp2w, mlp2b;
  if (!load_any("model.loop_conditioner.mlp.0.weight", mlp0w, err) ||
      !load_any("model.loop_conditioner.mlp.0.bias", mlp0b, err) ||
      !load_any("model.loop_conditioner.mlp.2.weight", mlp2w, err) ||
      !load_any("model.loop_conditioner.mlp.2.bias", mlp2b, err))
    return;
  struct Row {
    double progress, budget;
    float first4[4];
  };
  static const Row kRows[10] = {
      {1.0, 0.25, {-0.00454060f, 0.00900754f, -0.00544631f, -0.01374539f}},
      {0.5, 0.5, {0.01874254f, -0.02172513f, -0.00316574f, 0.01548598f}},
      {1.0, 0.5, {0.00030571f, 0.01060927f, -0.00346427f, -0.03051626f}},
      {1.0 / 3.0, 0.75, {0.00742275f, 0.00277224f, -0.01272723f, -0.00578584f}},
      {2.0 / 3.0, 0.75, {-0.01629133f, -0.02242990f, 0.00630873f, 0.01047190f}},
      {1.0, 0.75, {0.00393477f, 0.00853710f, -0.00355520f, -0.02548058f}},
      {0.25, 1.0, {0.00460860f, 0.00566195f, -0.00611216f, -0.00932178f}},
      {0.5, 1.0, {-0.00808706f, 0.03252569f, -0.01911231f, 0.00139846f}},
      {0.75, 1.0, {0.03616189f, -0.02560363f, 0.01812799f, -0.01514779f}},
      {1.0, 1.0, {0.00419102f, 0.00598590f, -0.00127136f, -0.02388293f}}};
  for (const auto& row : kRows) {
    const auto c = stock_conditioning_vector(row.progress, row.budget, mlp0w.values, mlp0b.values,
                                             mlp2w.values, mlp2b.values, err);
    check(c.size() == 256, "conditioning vector is 256 wide");
    for (std::int32_t i = 0; i < 4; ++i)
      near(c[static_cast<std::size_t>(i)], row.first4[i], 2e-5f, "conditioning vector matches banked oracle");
  }
  // Full K=1 forward on the BOS embedding row.
  ShardTensor emb;
  if (!load_any("model.embed_tokens.weight", emb, err)) return;
  std::vector<float> x(emb.values.begin() + 3072, emb.values.begin() + 2 * 3072);
  StockTensorLoader load = [&](const std::string& name, ShardTensor& t, std::string& e) {
    return load_any(name, t, e);
  };
  std::vector<float> h_in(3072);
  std::string cfg_raw;
  check(read_file(dir + "/config.json", cfg_raw), "pinned config readable (K=1)");
  const Config pinned_cfg = config_from_json(JsonParser(cfg_raw).value());
  check(stock_input_block_forward(x, load, pinned_cfg.layer_types, nullptr, nullptr, h_in, nullptr, 1e-5f, err),
        "K=1: input block runs");
  const auto c = stock_conditioning_vector(1.0, 0.25, mlp0w.values, mlp0b.values, mlp2w.values, mlp2b.values, err);
  check(c.size() == 256, "K=1 conditioning vector");
  std::vector<float> rec_out(3072);
  check(stock_recurrent_k1(h_in, load, pinned_cfg.layer_types, nullptr, nullptr, c, rec_out, 1e-5f, err),
        "K=1: recurrent block runs");
  near(rec_out[0], -2.030069782e-01f, 5e-3f, "K=1 recurrent boundary matches FP64 oracle");
  near(rec_out[1], 2.810386870e-01f, 5e-3f, "K=1 recurrent boundary dim1");
  near(rec_out[3], 1.883277908e+00f, 5e-3f, "K=1 recurrent boundary dim3");
  double rec_sum = 0.0;
  float rec_max = 0.0f;
  for (float v : rec_out) { rec_sum += v; rec_max = std::max(rec_max, std::fabs(v)); }
  near(static_cast<float>(rec_sum), 2.905834289e+03f, 0.2f, "K=1 recurrent boundary sum");
  near(rec_max, 2.434296590e+03f, 0.05f, "K=1 recurrent boundary max_abs");
  std::vector<float> final_out(3072);
  check(stock_output_k1(rec_out, load, pinned_cfg.layer_types, nullptr, nullptr, c, final_out, 1e-5f, err),
        "K=1: output block runs");
  near(final_out[0], -7.231028141e-01f, 5e-3f, "K=1 final norm_f matches FP64 oracle");
  near(final_out[1], 1.987223416e+00f, 5e-3f, "K=1 final norm_f dim1");
  near(final_out[2], 6.279079609e-01f, 5e-3f, "K=1 final norm_f dim2");
  double fin_sum = 0.0;
  float fin_max = 0.0f;
  for (float v : final_out) { fin_sum += v; fin_max = std::max(fin_max, std::fabs(v)); }
  near(static_cast<float>(fin_sum), 7.439888461e+01f, 0.2f, "K=1 final sum matches FP64 oracle");
  near(fin_max, 1.750660264e+02f, 0.1f, "K=1 final max_abs matches FP64 oracle");
}

// ---------------------------------------------------------------------------
// Causal multi-token K=1: tokens [1, 11] with persistent GDP/conv state
// and KV history. Token 1 must match the independent FP64 oracle, and
// prefill must equal token-incremental with an exported cache.
// ---------------------------------------------------------------------------
void test_stock_k1_two_token(const std::string& dir) {
  if (dir.empty()) return;
  const std::string shard1 = dir + "/model-00001-of-00002.safetensors";
  const std::string shard2 = dir + "/model-00002-of-00002.safetensors";
  std::ifstream probe(shard2, std::ios::binary);
  if (!probe) return;
  std::string err;
  auto load_any = [&](const std::string& name, ShardTensor& t, std::string& e) {
    return load_bf16_tensor(shard1, name, t, e) || load_bf16_tensor(shard2, name, t, e);
  };
  StockTensorLoader load = [&](const std::string& name, ShardTensor& t, std::string& e) {
    return load_any(name, t, e);
  };
  ShardTensor emb, mlp0w, mlp0b, mlp2w, mlp2b;
  if (!load_any("model.embed_tokens.weight", emb, err) ||
      !load_any("model.loop_conditioner.mlp.0.weight", mlp0w, err) ||
      !load_any("model.loop_conditioner.mlp.0.bias", mlp0b, err) ||
      !load_any("model.loop_conditioner.mlp.2.weight", mlp2w, err) ||
      !load_any("model.loop_conditioner.mlp.2.bias", mlp2b, err))
    return;
  std::string cfg_raw;
  check(read_file(dir + "/config.json", cfg_raw), "pinned config readable (two-token)");
  const Config pinned_cfg = config_from_json(JsonParser(cfg_raw).value());
  const auto c = stock_conditioning_vector(1.0, 0.25, mlp0w.values, mlp0b.values, mlp2w.values, mlp2b.values, err);
  std::vector<std::vector<float>> embeddings;
  for (std::int32_t tok : {1, 11}) {
    embeddings.emplace_back(emb.values.begin() + static_cast<std::size_t>(tok) * 3072,
                           emb.values.begin() + static_cast<std::size_t>(tok + 1) * 3072);
  }
  // Prefill: both tokens through one sequence call.
  Dory2SequenceCache cache;
  std::vector<std::vector<float>> per_token;
  std::vector<float> prefill_out(3072);
  check(stock_k1_sequence_forward(embeddings, load, pinned_cfg.layer_types, c, cache, &per_token, prefill_out,
                                  1e-5f, err),
        "two-token prefill runs");
  check(per_token.size() == 2 && cache.tokens == 2, "two tokens processed");
  // Token 1 (position 1) against the independent FP64 oracle.
  near(per_token[1][0], 1.942780648e+00f, 5e-3f, "token 1 final matches FP64 oracle");
  near(per_token[1][1], 5.477764531e-01f, 5e-3f, "token 1 final dim1");
  near(per_token[1][2], -6.096276408e-01f, 5e-3f, "token 1 final dim2");
  near(per_token[1][3], 1.826469551e+00f, 5e-3f, "token 1 final dim3");
  double t1_sum = 0.0;
  float t1_max = 0.0f;
  for (float v : per_token[1]) { t1_sum += v; t1_max = std::max(t1_max, std::fabs(v)); }
  near(static_cast<float>(t1_sum), 1.815373000e+01f, 0.2f, "token 1 final sum matches FP64 oracle");
  near(t1_max, 2.877310279e+01f, 0.1f, "token 1 final max_abs matches FP64 oracle");
  // Cache export shape: every GDP layer and attention layer populated.
  check(cache.gdp_states.size() == 23, "GDP state exported for all 23 GDP layers");
  check(cache.attn_caches.size() == 6, "KV cache exported for all 6 attention layers");
  check(cache.attn_caches.at(5).tokens() == 2, "attention cache holds two tokens");
  // Incremental: token 0 alone, export cache, then token 1 from it.
  Dory2SequenceCache inc_cache;
  std::vector<float> inc0(3072);
  check(stock_k1_token_forward(embeddings[0], load, pinned_cfg.layer_types, c, inc_cache, inc0, 1e-5f, err),
        "incremental token 0 runs");
  Dory2SequenceCache exported = inc_cache;  // the adapter seam export
  std::vector<float> inc1(3072);
  check(stock_k1_token_forward(embeddings[1], load, pinned_cfg.layer_types, c, exported, inc1, 1e-5f, err),
        "incremental token 1 from exported cache runs");
  for (std::int32_t i = 0; i < 3072; ++i)
    near(inc1[static_cast<std::size_t>(i)], per_token[1][static_cast<std::size_t>(i)], 1e-5f,
         "incremental == prefill for token 1");
}

// ---------------------------------------------------------------------------
// Four-token causal K=1 fixture with actual tokens [1, 11, 2, 3]
// (<s>, <|im_end|>, </s>, [INST]). Weights are decoded once and reused
// across tokens; timings are measured and printed.
// ---------------------------------------------------------------------------
void test_stock_k1_four_token(const std::string& dir) {
  if (dir.empty()) return;
  const std::string shard1 = dir + "/model-00001-of-00002.safetensors";
  const std::string shard2 = dir + "/model-00002-of-00002.safetensors";
  std::ifstream probe(shard2, std::ios::binary);
  if (!probe) return;
  std::string err;
  Dory2WeightCache weights(shard1, shard2);
  StockTensorLoader load = weights.loader();
  ShardTensor emb, mlp0w, mlp0b, mlp2w, mlp2b, lm_head;
  if (!weights.get("model.embed_tokens.weight", emb, err) ||
      !weights.get("model.loop_conditioner.mlp.0.weight", mlp0w, err) ||
      !weights.get("model.loop_conditioner.mlp.0.bias", mlp0b, err) ||
      !weights.get("model.loop_conditioner.mlp.2.weight", mlp2w, err) ||
      !weights.get("model.loop_conditioner.mlp.2.bias", mlp2b, err) ||
      !weights.get("lm_head.weight", lm_head, err))
    return;
  std::string cfg_raw;
  check(read_file(dir + "/config.json", cfg_raw), "pinned config readable (four-token)");
  const Config pinned_cfg = config_from_json(JsonParser(cfg_raw).value());
  const auto c = stock_conditioning_vector(1.0, 0.25, mlp0w.values, mlp0b.values, mlp2w.values, mlp2b.values, err);
  std::vector<std::vector<float>> embeddings;
  for (std::int32_t tok : {1, 11, 2, 3}) {
    embeddings.emplace_back(emb.values.begin() + static_cast<std::size_t>(tok) * 3072,
                           emb.values.begin() + static_cast<std::size_t>(tok + 1) * 3072);
  }
  struct Expected {
    float first4[4];
    float sum;
    float max_abs;
    float logits8[8];
    std::int32_t argmax;
  };
  static const Expected kExpected[4] = {
      {{-7.231028141e-01f, 1.987223416e+00f, 6.279079609e-01f, -7.941573891e-01f}, 7.439888461e+01f, 1.750660264e+02f,
       {3.336527072e+00f, 6.000799740e+00f, 6.120517516e+00f, 3.787505088e+00f, 3.732075009e+00f, 3.228775413e+00f, 2.153891719e+00f, 2.163980008e+00f}, 1784},
      {{1.942780648e+00f, 5.477764531e-01f, -6.096276408e-01f, 1.826469551e+00f}, 1.815373000e+01f, 2.877310279e+01f,
       {-4.134051711e+00f, 3.179822118e-01f, 3.153948329e+00f, -3.120330992e+00f, -5.820419135e-01f, -3.807304570e+00f, -2.636630250e+00f, -3.590822589e+00f}, 1010},
      {{2.234582819e+00f, 7.743025416e-01f, 1.892252012e-01f, 1.523803791e+00f}, 1.100832390e+02f, 3.817897034e+01f,
       {-4.527751242e+00f, 1.791002273e+00f, 2.964998438e+00f, 2.086395458e+00f, -7.550673581e-01f, 6.359561748e-01f, -5.167336675e+00f, -2.755602613e+00f}, 11},
      {{1.584474433e+00f, -1.328230381e+00f, -9.906818283e-01f, 2.554640077e+00f}, -5.387203145e+01f, 5.811256274e+01f,
       {2.124553810e+00f, -5.623418894e-01f, 6.643189269e+00f, 4.282331082e+00f, 5.975116763e+00f, 1.485985252e-01f, 9.366968280e-01f, 1.201369123e-01f}, 11}};
  Dory2SequenceCache cache;
  std::vector<std::vector<float>> per_token;
  std::vector<float> last(3072);
  const auto t0 = std::chrono::steady_clock::now();
  check(stock_k1_sequence_forward(embeddings, load, pinned_cfg.layer_types, c, cache, &per_token, last, 1e-5f,
                                  err),
        "four-token K=1 sequence runs");
  const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  std::cout << "four-token K=1: " << seconds << " s total, " << seconds / 4.0 << " s/token (CPU, weights cached)\n";
  check(per_token.size() == 4 && cache.tokens == 4, "four tokens processed");
  for (std::int32_t t = 0; t < 4; ++t) {
    for (std::int32_t i = 0; i < 4; ++i)
      near(per_token[static_cast<std::size_t>(t)][static_cast<std::size_t>(i)], kExpected[t].first4[i], 5e-3f,
           "four-token final hidden matches FP64 oracle");
    double sum = 0.0;
    float mx = 0.0f;
    for (float v : per_token[static_cast<std::size_t>(t)]) { sum += v; mx = std::max(mx, std::fabs(v)); }
    near(static_cast<float>(sum), kExpected[t].sum, 0.2f, "four-token final sum matches FP64 oracle");
    near(mx, kExpected[t].max_abs, 0.1f, "four-token final max_abs matches FP64 oracle");
    const auto logits = stock_lm_head_logits(per_token[static_cast<std::size_t>(t)], lm_head.values);
    check(logits.size() == 131072, "LM head logits are vocab-sized");
    for (std::int32_t i = 0; i < 8; ++i)
      near(logits[static_cast<std::size_t>(i)], kExpected[t].logits8[i], 5e-3f, "LM-head logits match FP64 oracle");
    check(lm_head_argmax(logits) == kExpected[t].argmax, "greedy next token matches FP64 oracle");
  }
}
}  // namespace

int main(int argc, char** argv) {
  std::string dir;
  if (argc > 1) dir = argv[1];
  else if (const char* e = std::getenv("DORY2_DIR")) dir = e;
  else if (const char* home = std::getenv("HOME")) dir = std::string(home) + "/models/dory2.0-4b-bf16/nvidia-d6a003a";
  test_synthetic_manifest();
  if (!dir.empty()) test_staged_artifacts(dir);
  test_gdp_oracle();
  test_loop_conditioning();
  test_elr_loop_invariants();
  test_layer_modulation_identity();
  test_stock_gdp_layer(dir);
  test_house_gate();
  test_stock_input_block(dir);
  test_stock_block_units();
  test_stock_k1_conditioning(dir);
  test_stock_k1_two_token(dir);
  test_stock_k1_four_token(dir);
  test_conditioned_error_preservation(dir);
  if (failures) {
    std::cerr << failures << " failure(s)\n";
    return 1;
  }
  std::cout << "dory2_native_test: all checks passed\n";
  return 0;
}
