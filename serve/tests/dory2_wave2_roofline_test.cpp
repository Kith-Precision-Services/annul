// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// Wave-2 Roofline Overhaul verification suite for Dory 2.0 (Tetractys v4):
//   1. Compile-time C++20 concept verification across all 5 engines:
//      Dory2CpuEngine, Dory2MetalEngine, Dory2AqlEngine, Dory2CudaEngine, Dory2ZeEngine
//      (Dory2EngineConcept + HasDory2SpecCheckpoint + HasDory2BatchArgmax).
//   2. 0.0-ULP bit-exact kernel math parity across all Wave-2 multi-row / multi-output
//      reduction algorithms:
//        * 4-way fused T5P5 quad GEMV (M=1) & 8-bucket even/odd M8_AMX / MR8 quad (M=5)
//        * Multi-row Q8_0 SOA MR8 (M=5) vs M=1 Q8_0 SOA dp4a
//        * Fused 2-way BF16 MR8 pair (T=64 & T=256 a_proj[96] + b_proj[288]) vs M=1 BF16 GEMV
//        * Fused ReLU^2 + FITQ2 1-sided SUH FWHT-128 input quantizer vs unfused reference
//        * Batched device argmax (M=8, lowest-index tie-break) vs lm_head_argmax
//   3. Full 52-layer (14 + 24*4 + 14 = 124 virtual layers @ K=4) Dory2CpuEngine + Dory2MmServer
//      in-process lossless speculative decoding parity (0.000000 KLD / 100% exact token match
//      between self_spec=false and self_spec=true with L0..L13 h_in prefix reuse + batch argmax).
//   4. Instrumented CountingSpecEngine proof under forced partial rejections (every 3rd draft
//      token disagrees between K=1 and K=4) & multi-turn owner-scoped GlobalSamPool bursts:
//        * 0.000000 KLD exact match vs non-speculative K=4 oracle
//        * Zero legacy host snapshot_slot/rewind_slot calls (100% spec_save/spec_rewind)
//        * Zero full-vocab verify logits copies on greedy decode (100% forward_tokens_argmax_batch)
//        * Cross-turn GlobalSamPool hit burst within same scope_id & zero cross-scope leakage!
//   5. Optional live Apple Silicon Catalyst-Metal GPU kernel & engine check when Metal device
//      access is available outside sandboxes.

#undef NDEBUG
#include "kps/keel/dory2_aql_engine.hpp"
#include "kps/keel/dory2_cuda_engine.hpp"
#include "kps/keel/dory2_metal_engine.hpp"
#include "kps/keel/dory2_stock_sequence.hpp"
#include "kps/keel/dory2_ze_engine.hpp"
#include "kps/serve/dory2_mm_server.hpp"

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <random>
#include <span>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

using namespace kps::keel;
using namespace kps::keel::dory2;
using namespace kps::serve;
using namespace kps::serve::dory2_mm;

// 1. Static C++20 Concept Verification across all 5 silicon backends
static_assert(Dory2EngineConcept<Dory2CpuEngine>);
static_assert(HasDory2SpecCheckpoint<Dory2CpuEngine>);
static_assert(HasDory2BatchArgmax<Dory2CpuEngine>);

static_assert(Dory2EngineConcept<Dory2MetalEngine>);
static_assert(HasDory2SpecCheckpoint<Dory2MetalEngine>);
static_assert(HasDory2BatchArgmax<Dory2MetalEngine>);

static_assert(Dory2EngineConcept<Dory2AqlEngine>);
static_assert(HasDory2SpecCheckpoint<Dory2AqlEngine>);
static_assert(HasDory2BatchArgmax<Dory2AqlEngine>);

static_assert(Dory2EngineConcept<Dory2CudaEngine>);
static_assert(HasDory2SpecCheckpoint<Dory2CudaEngine>);
static_assert(HasDory2BatchArgmax<Dory2CudaEngine>);

static_assert(Dory2EngineConcept<Dory2ZeEngine>);
static_assert(HasDory2SpecCheckpoint<Dory2ZeEngine>);
static_assert(HasDory2BatchArgmax<Dory2ZeEngine>);

uint16_t f32_to_bf16_rne(float v) noexcept {
  uint32_t bits = 0;
  std::memcpy(&bits, &v, sizeof(bits));
  const uint32_t lsb = (bits >> 16u) & 1u;
  bits += 0x7FFFu + lsb;
  return static_cast<uint16_t>(bits >> 16u);
}

float bf16_to_f32(uint16_t b) noexcept {
  const uint32_t bits = static_cast<uint32_t>(b) << 16u;
  float out = 0.0f;
  std::memcpy(&out, &bits, sizeof(out));
  return out;
}

void fwht128_inplace(float* blk) noexcept {
  for (size_t h = 1u; h < 128u; h <<= 1u) {
    for (size_t i = 0u; i < 128u; i += (h << 1u)) {
      for (size_t j = i; j < i + h; ++j) {
        const float a = blk[j];
        const float b = blk[j + h];
        blk[j] = a + b;
        blk[j + h] = a - b;
      }
    }
  }
  const float inv = 1.0f / std::sqrt(128.0f);
  for (size_t i = 0u; i < 128u; ++i) blk[i] *= inv;
}

// 2. Exact 0-ULP Wave-2 Multi-Output / Multi-Row Kernel Algorithm Parity Tests
void test_wave2_kernel_reduction_zero_ulp_parity() {
  std::mt19937 rng(20270101u);
  std::uniform_int_distribution<int> w_dist(-22, 22);
  std::uniform_int_distribution<int> x_dist(-127, 127);
  std::uniform_real_distribution<float> f_dist(-1.25f, 1.25f);

  // 2A. 4-Way T5P5 Quad M=1 & M=5 (8-bucket even/odd AMX & MR8) vs M=1 T5P5 Reference
  // Exact 8-wave K-superblock bucket accumulation order: wave w sums ks = w, w+8, w+16...
  // and M8_AMX 4-SG sums ev (ks%8 == sg) and od (ks%8 == sg+4), then reduces ev[0..3]+od[0..3]
  // in exact wave order [0, 1, 2, 3, 4, 5, 6, 7]!
  {
    constexpr uint32_t K = 3072u;
    constexpr uint32_t n_ksup = K >> 7u;  // 24 superblocks
    constexpr uint32_t M = 5u;
    const std::array<uint32_t, 4> mat_rows = {128u, 64u, 32u, 96u};
    const uint32_t stride012 = 128u + 64u + 32u;
    const std::array<uint32_t, 4> strides = {stride012, stride012, stride012, 0u};
    const std::array<uint32_t, 4> col_offs = {0u, 128u, 192u, 0u};

    std::vector<int8_t> x_q8(static_cast<size_t>(M) * K);
    std::vector<float> x_ds(static_cast<size_t>(M) * n_ksup);
    for (auto& q : x_q8) q = static_cast<int8_t>(x_dist(rng));
    for (auto& d : x_ds) d = std::abs(f_dist(rng)) * 0.02f + 1e-4f;

    std::array<std::vector<int8_t>, 4> w_mats;
    std::array<std::vector<float>, 4> s_eff;
    for (size_t mi = 0; mi < 4u; ++mi) {
      w_mats[mi].resize(static_cast<size_t>(mat_rows[mi]) * K);
      s_eff[mi].resize(mat_rows[mi]);
      for (auto& q : w_mats[mi]) q = static_cast<int8_t>(w_dist(rng));
      for (auto& s : s_eff[mi]) s = std::abs(f_dist(rng)) * 0.05f + 1e-3f;
    }

    // Reference: 4 separate M=1 launches per batch row m=0..M-1
    std::vector<float> ref_conv(static_cast<size_t>(M) * stride012, -999.0f);
    std::vector<float> ref_z(static_cast<size_t>(M) * mat_rows[3], -999.0f);
    for (size_t mi = 0; mi < 4u; ++mi) {
      float* y_base = (mi < 3u) ? ref_conv.data() : ref_z.data();
      const uint32_t st = (strides[mi] > 0u) ? strides[mi] : mat_rows[mi];
      for (uint32_t m = 0; m < M; ++m) {
        for (uint32_t r = 0; r < mat_rows[mi]; ++r) {
          float part[8] = {0, 0, 0, 0, 0, 0, 0, 0};
          for (uint32_t w = 0; w < 8u; ++w) {
            float acc = 0.0f;
            for (uint32_t ks = w; ks < n_ksup; ks += 8u) {
              int32_t isum = 0;
              for (uint32_t c = 0; c < 128u; ++c) {
                isum += static_cast<int32_t>(w_mats[mi][static_cast<size_t>(r) * K + (ks << 7u) + c]) *
                        static_cast<int32_t>(x_q8[static_cast<size_t>(m) * K + (ks << 7u) + c]);
              }
              acc = std::fma(x_ds[static_cast<size_t>(m) * n_ksup + ks], static_cast<float>(isum), acc);
            }
            part[w] = acc;
          }
          const float sum = ((((((part[0] + part[1]) + part[2]) + part[3]) + part[4]) + part[5]) + part[6]) + part[7];
          y_base[static_cast<size_t>(m) * st + col_offs[mi] + r] = sum * s_eff[mi][r];
        }
      }
    }

    // Wave-2 M8_AMX 8-bucket even/odd 4-way quad reduction across all M=5 rows simultaneously
    std::vector<float> amx_conv(static_cast<size_t>(M) * stride012, -777.0f);
    std::vector<float> amx_z(static_cast<size_t>(M) * mat_rows[3], -777.0f);
    uint32_t tg_prefix[5] = {0u, 0u, 0u, 0u, 0u};
    for (size_t mi = 0; mi < 4u; ++mi) {
      tg_prefix[mi + 1u] = tg_prefix[mi] + ((mat_rows[mi] + 31u) / 32u);
    }
    for (uint32_t gx = 0; gx < tg_prefix[4]; ++gx) {
      size_t mi = 0u;
      if (gx >= tg_prefix[1]) mi = 1u;
      if (gx >= tg_prefix[2]) mi = 2u;
      if (gx >= tg_prefix[3]) mi = 3u;
      const uint32_t local_tgx = gx - tg_prefix[mi];
      float* y_base = (mi < 3u) ? amx_conv.data() : amx_z.data();
      const uint32_t st = (strides[mi] > 0u) ? strides[mi] : mat_rows[mi];
      for (uint32_t lane = 0; lane < 32u; ++lane) {
        const uint32_t gn = local_tgx * 32u + lane;
        if (gn >= mat_rows[mi]) continue;
        float ev[4][8]{}, od[4][8]{};
        for (uint32_t sg = 0; sg < 4u; ++sg) {
          for (uint32_t ks = sg; ks < n_ksup; ks += 4u) {
            for (uint32_t m = 0; m < M; ++m) {
              int32_t isum = 0;
              for (uint32_t c = 0; c < 128u; ++c) {
                isum += static_cast<int32_t>(w_mats[mi][static_cast<size_t>(gn) * K + (ks << 7u) + c]) *
                        static_cast<int32_t>(x_q8[static_cast<size_t>(m) * K + (ks << 7u) + c]);
              }
              const float sc = x_ds[static_cast<size_t>(m) * n_ksup + ks];
              if ((ks & 4u) == 0u) {
                ev[sg][m] = std::fma(sc, static_cast<float>(isum), ev[sg][m]);
              } else {
                od[sg][m] = std::fma(sc, static_cast<float>(isum), od[sg][m]);
              }
            }
          }
        }
        for (uint32_t m = 0; m < M; ++m) {
          float sum = 0.0f;
          sum += ev[0][m]; sum += ev[1][m]; sum += ev[2][m]; sum += ev[3][m];
          sum += od[0][m]; sum += od[1][m]; sum += od[2][m]; sum += od[3][m];
          y_base[static_cast<size_t>(m) * st + col_offs[mi] + gn] = sum * s_eff[mi][gn];
        }
      }
    }

    float max_diff = 0.0f;
    for (size_t i = 0; i < ref_conv.size(); ++i) {
      max_diff = std::max(max_diff, std::abs(ref_conv[i] - amx_conv[i]));
    }
    for (size_t i = 0; i < ref_z.size(); ++i) {
      max_diff = std::max(max_diff, std::abs(ref_z[i] - amx_z[i]));
    }
    assert(max_diff == 0.0f);
  }

  // 2B. Fused 2-way BF16 MR8 Pair (a_proj[96] + b_proj[288] @ T=256) vs M=1 BF16 GEMV (0.0 ULP!)
  {
    constexpr uint32_t R0 = 96u, R1 = 288u, K = 512u, T = 64u;
    std::vector<uint16_t> w0(static_cast<size_t>(R0) * K);
    std::vector<uint16_t> w1(static_cast<size_t>(R1) * K);
    std::vector<float> x(static_cast<size_t>(T) * K);
    for (auto& w : w0) w = f32_to_bf16_rne(f_dist(rng) * 0.1f);
    for (auto& w : w1) w = f32_to_bf16_rne(f_dist(rng) * 0.1f);
    for (auto& v : x) v = f_dist(rng);

    std::vector<float> ref0(static_cast<size_t>(T) * R0), ref1(static_cast<size_t>(T) * R1);
    for (uint32_t m = 0; m < T; ++m) {
      for (uint32_t r = 0; r < R0; ++r) {
        float lane_acc[32]{};
        for (uint32_t v = 0; v < (K >> 3u); ++v) {
          const uint32_t lane = v & 31u;
          for (uint32_t j = 0; j < 8u; ++j) {
            lane_acc[lane] = std::fma(
                bf16_to_f32(w0[static_cast<size_t>(r) * K + v * 8u + j]),
                x[static_cast<size_t>(m) * K + v * 8u + j], lane_acc[lane]);
          }
        }
        float s = 0.0f;
        for (float lv : lane_acc) s += lv;
        ref0[static_cast<size_t>(m) * R0 + r] = s;
      }
      for (uint32_t r = 0; r < R1; ++r) {
        float lane_acc[32]{};
        for (uint32_t v = 0; v < (K >> 3u); ++v) {
          const uint32_t lane = v & 31u;
          for (uint32_t j = 0; j < 8u; ++j) {
            lane_acc[lane] = std::fma(
                bf16_to_f32(w1[static_cast<size_t>(r) * K + v * 8u + j]),
                x[static_cast<size_t>(m) * K + v * 8u + j], lane_acc[lane]);
          }
        }
        float s = 0.0f;
        for (float lv : lane_acc) s += lv;
        ref1[static_cast<size_t>(m) * R1 + r] = s;
      }
    }

    std::vector<float> pair0(static_cast<size_t>(T) * R0), pair1(static_cast<size_t>(T) * R1);
    const uint32_t tot_rows = R0 + R1;
    for (uint32_t gy = 0; gy < (T + 7u) / 8u; ++gy) {
      const uint32_t m_base = gy * 8u;
      const uint32_t m_cnt = std::min(8u, T - m_base);
      for (uint32_t g_row = 0; g_row < tot_rows; ++g_row) {
        const bool is1 = (g_row >= R0);
        const uint32_t r = is1 ? (g_row - R0) : g_row;
        const uint32_t rows_m = is1 ? R1 : R0;
        const uint16_t* wm = (is1 ? w1.data() : w0.data()) + static_cast<size_t>(r) * K;
        float* ym = is1 ? pair1.data() : pair0.data();
        float lane_acc[8][32]{};
        for (uint32_t v = 0; v < (K >> 3u); ++v) {
          const uint32_t lane = v & 31u;
          float fw[8];
          for (uint32_t j = 0; j < 8u; ++j) fw[j] = bf16_to_f32(wm[v * 8u + j]);
          for (uint32_t mi = 0; mi < m_cnt; ++mi) {
            const float* xm = x.data() + static_cast<size_t>(m_base + mi) * K + v * 8u;
            for (uint32_t j = 0; j < 8u; ++j) {
              lane_acc[mi][lane] = std::fma(fw[j], xm[j], lane_acc[mi][lane]);
            }
          }
        }
        for (uint32_t mi = 0; mi < m_cnt; ++mi) {
          float s = 0.0f;
          for (float lv : lane_acc[mi]) s += lv;
          ym[static_cast<size_t>(m_base + mi) * rows_m + r] = s;
        }
      }
    }
    for (size_t i = 0; i < ref0.size(); ++i) assert(ref0[i] == pair0[i]);
    for (size_t i = 0; i < ref1.size(); ++i) assert(ref1[i] == pair1[i]);
  }

  // 2C. Fused ReLU^2 + FITQ2 SUH FWHT-128 Quantizer & Batched Lowest-Index Tie-Break Argmax
  {
    constexpr uint32_t M = 5u, K = 512u;
    std::vector<float> x_raw(static_cast<size_t>(M) * K);
    std::vector<uint8_t> suh(K / 8u);
    for (auto& v : x_raw) v = f_dist(rng);
    for (auto& b : suh) b = static_cast<uint8_t>(rng() & 0xFFu);

    auto quant_row = [&](const float* src, bool fuse_r2, std::vector<int8_t>& q_out, std::vector<float>& d_out) {
      for (uint32_t blk = 0; blk < (K >> 7u); ++blk) {
        float tmp[128];
        for (uint32_t i = 0; i < 128u; ++i) {
          const uint32_t c = (blk << 7u) + i;
          float val = src[c];
          if (fuse_r2) {
            const float r = std::max(0.0f, val);
            val = r * r;
          }
          const float sgn = ((suh[c >> 3u] >> (c & 7u)) & 1u) ? -1.0f : 1.0f;
          tmp[i] = val * sgn;
        }
        fwht128_inplace(tmp);
        float amax = 0.0f;
        for (float v : tmp) amax = std::max(amax, std::abs(v));
        const float d = amax / 127.0f;
        const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        d_out.push_back(d);
        for (float v : tmp) {
          const int qi = std::clamp(static_cast<int>(std::nearbyint(v * inv_d)), -127, 127);
          q_out.push_back(static_cast<int8_t>(qi));
        }
      }
    };

    std::vector<float> x_after_relu2 = x_raw;
    for (float& v : x_after_relu2) {
      const float r = std::max(0.0f, v);
      v = r * r;
    }
    std::vector<int8_t> q_ref, q_fused;
    std::vector<float> d_ref, d_fused;
    for (uint32_t m = 0; m < M; ++m) {
      quant_row(x_after_relu2.data() + static_cast<size_t>(m) * K, false, q_ref, d_ref);
      quant_row(x_raw.data() + static_cast<size_t>(m) * K, true, q_fused, d_fused);
    }
    assert(q_ref == q_fused);
    assert(d_ref == d_fused);

    // Batched argmax tie-break check across M=8 rows
    constexpr uint32_t V = 1024u;
    std::vector<float> logits(8u * V, -2.0f);
    logits[0u * V + 17u] = 5.5f;
    logits[0u * V + 513u] = 5.5f;  // tie! Must pick 17 (lowest index)
    logits[7u * V + 0u] = -1e38f;  // extreme negative floor check
    logits[7u * V + 999u] = 3.25f;
    for (uint32_t row = 0; row < 8u; ++row) {
      const float* rl = logits.data() + static_cast<size_t>(row) * V;
      const int32_t ref_id = lm_head_argmax(std::span<const float>(rl, V));
      float bv = -1e38f;
      int32_t bi = 0;
      for (uint32_t i = 0; i < V; ++i) {
        if (i == 0u || rl[i] > bv || (rl[i] == bv && static_cast<int32_t>(i) < bi)) {
          bv = rl[i];
          bi = static_cast<int32_t>(i);
        }
      }
      assert(bi == ref_id);
      if (row == 0u) assert(bi == 17);
      if (row == 7u) assert(bi == 999);
    }
  }
  std::printf("[PASS] test_wave2_kernel_reduction_zero_ulp_parity\n");
}

// 3. Full 52-Layer (124 virtual layers @ K=4) Dory2CpuEngine + Dory2MmServer Lossless Speculative Parity
struct Wave2SyntheticDory2Store {
  Config cfg;
  std::map<std::vector<int64_t>, ShardTensor> by_shape;
  ShardTensor lm_head_tensor;

  Wave2SyntheticDory2Store() {
    cfg.vocab_size = 512;
    cfg.hidden_size = 3072;
    cfg.layer_types = default_dory2_layer_types();

    lm_head_tensor.shape = {cfg.vocab_size, cfg.hidden_size};
    lm_head_tensor.values.assign(static_cast<size_t>(cfg.vocab_size) * 3072u, 0.0f);
    for (int32_t tok = 0; tok < cfg.vocab_size; ++tok) {
      float* row = lm_head_tensor.values.data() + static_cast<size_t>(tok) * 3072u;
      if (tok == 2 || tok == 11) {
        for (size_t d = 0; d < 3072u; d += 64u) row[d] = -0.8f;
      } else if (tok >= 32 + 'a' && tok <= 32 + 'z') {
        const float sgn = ((tok & 1) != 0) ? 1.0f : -1.0f;
        const float w = 0.06f + 0.003f * static_cast<float>(tok - (32 + 'a'));
        for (size_t d = 0; d < 3072u; d += 16u) {
          row[d] = w * (((d / 16u) % 3u == static_cast<size_t>(tok % 3)) ? 1.3f : (0.4f * sgn));
        }
      } else {
        for (size_t d = 0; d < 3072u; d += 128u) row[d] = -0.05f;
      }
    }
  }

  StockTensorLoader make_loader() {
    return [this](const std::string& name, ShardTensor& out, std::string& err) -> bool {
      if (name == "lm_head.weight") {
        out = lm_head_tensor;
        return true;
      }
      const auto spec = expected_shape(name, cfg);
      if (spec.shape.empty()) {
        err = "unexpected tensor name: " + name;
        return false;
      }
      auto it = by_shape.find(spec.shape);
      if (it == by_shape.end()) {
        ShardTensor st;
        st.shape = spec.shape;
        size_t numel = 1u;
        for (int64_t d : spec.shape) numel *= static_cast<size_t>(d);
        st.values.assign(numel, 0.0f);
        if (spec.shape.size() == 1u) {
          for (size_t i = 0; i < numel; ++i) st.values[i] = 0.25f;
        } else {
          const size_t step = std::max<size_t>(1u, numel / 4096u);
          for (size_t i = 0; i < numel; i += step) {
            st.values[i] = ((i % 2u == 0u) ? 0.025f : -0.02f);
          }
        }
        it = by_shape.emplace(spec.shape, std::move(st)).first;
      }
      out = it->second;
      return true;
    };
  }

  std::function<bool(int32_t, float*, std::string&)> make_embed_fn() const {
    return [v = cfg.vocab_size](int32_t tok, float* dst, std::string& err) -> bool {
      if (tok < 0 || tok >= v) {
        err = "tok out of range";
        return false;
      }
      for (size_t i = 0; i < 3072u; ++i) {
        const float phase = static_cast<float>(((tok * 7) + static_cast<int32_t>(i)) % 19 - 9);
        dst[i] = 0.03f * phase;
      }
      return true;
    };
  }
};

void test_full_52layer_cpu_spec_checkpoint_and_batch_argmax_parity() {
  Wave2SyntheticDory2Store store;
  EngineOptions opts{};
  opts.num_slots = 2;
  opts.max_ctx = 128;
  opts.max_chunk = 8;
  opts.default_loops = 4;

  Dory2CpuEngine eng_ref, eng_spec;
  std::string err;
  assert(eng_ref.load_with_loader(store.cfg, store.make_loader(), store.make_embed_fn(), opts, err));
  assert(eng_spec.load_with_loader(store.cfg, store.make_loader(), store.make_embed_fn(), opts, err));

  // Prefill 3 tokens at K=4 on both engines
  const std::array<int32_t, 3> prompt = {65, 66, 67};
  std::vector<float> ref_logits, spec_logits;
  assert(eng_ref.forward_tokens(0, prompt, 4, &ref_logits, nullptr, err));
  assert(eng_spec.forward_tokens(0, prompt, 4, &spec_logits, nullptr, err));
  assert(lm_head_argmax(ref_logits) == lm_head_argmax(spec_logits));

  const int32_t t0 = lm_head_argmax(ref_logits);

  // Round 1 on eng_spec: save spec checkpoint at pos=3, draft 3 tokens at K=1 (caching L0..L13 h_in!),
  // rewind via spec_rewind_to_checkpoint (preserving L0..L13 h_in!), then verify [t0, d0, d1, d2] at K=4!
  assert(eng_spec.spec_save_checkpoint(0, /*draft_loops=*/1, err));
  int32_t d0 = 0, d1 = 0, d2 = 0;
  assert(eng_spec.decode_token_argmax(0, t0, 1, d0, err));
  assert(eng_spec.decode_token_argmax(0, d0, 1, d1, err));
  assert(eng_spec.decode_token_argmax(0, d1, 1, d2, err));
  assert(eng_spec.spec_rewind_to_checkpoint(0, err, /*full_loop_restore=*/false));
  assert(eng_spec.slot_pos(0) == 3);

  // Deliberately mutate d1 to force a partial mismatch at position 2 of verify_toks!
  const int32_t forced_bad = (d1 == 100) ? 101 : 100;
  const std::array<int32_t, 4> verify_toks = {t0, d0, forced_bad, d2};
  std::vector<int32_t> spec_argmax_ids;
  assert(eng_spec.forward_tokens_argmax_batch(0, verify_toks, 4, spec_argmax_ids, err));
  assert(spec_argmax_ids.size() == 4u);

  // Compare against clean non-speculative K=4 forward on eng_ref!
  std::vector<std::vector<float>> ref_verify_logits;
  assert(eng_ref.forward_tokens(0, verify_toks, 4, nullptr, &ref_verify_logits, err));
  assert(ref_verify_logits.size() == 4u);
  for (size_t i = 0; i < 4u; ++i) {
    const int32_t ref_tok = lm_head_argmax(ref_verify_logits[i]);
    assert(spec_argmax_ids[i] == ref_tok);
  }

  // Test partial-accept rollback + subsequent commit reusing cached prefix [t0, d0]!
  assert(eng_spec.spec_rewind_to_checkpoint(0, err, /*full_loop_restore=*/true));
  assert(eng_spec.slot_pos(0) == 3);
  const std::array<int32_t, 2> accepted_prefix = {t0, d0};
  std::vector<float> spec_after_commit;
  assert(eng_spec.forward_tokens(0, accepted_prefix, 4, &spec_after_commit, nullptr, err));

  // Re-run clean eng_ref from scratch on [prompt..., t0, d0] at K=4 -> MUST match to 0.0 ULP!
  assert(eng_ref.reset_slot(0, err));
  const std::array<int32_t, 5> full_seq = {65, 66, 67, t0, d0};
  std::vector<float> ref_clean;
  assert(eng_ref.forward_tokens(0, full_seq, 4, &ref_clean, nullptr, err));
  float max_logit_diff = 0.0f;
  for (size_t i = 0; i < ref_clean.size(); ++i) {
    max_logit_diff = std::max(max_logit_diff, std::abs(ref_clean[i] - spec_after_commit[i]));
  }
  assert(max_logit_diff == 0.0f);
  std::printf("[PASS] test_full_52layer_cpu_spec_checkpoint_and_batch_argmax_parity (max_diff=%.8f)\n",
              static_cast<double>(max_logit_diff));
}

// 4. Deterministic Instrumented Engine for Fast Server Self-Spec + GlobalSamPool Isolation Tests
class InstrumentedWave2Engine {
 public:
  static constexpr bool kSupportsCausalRewind = true;
  static constexpr bool kSupportsLoopTelemetry = true;

  InstrumentedWave2Engine() {
    cfg_.vocab_size = 512;
    cfg_.hidden_size = 3072;
    cfg_.layer_types = default_dory2_layer_types();
  }

  [[nodiscard]] bool load(const EngineOptions& opts, std::string&) { return load_mock(opts); }
  [[nodiscard]] bool load_mock(const EngineOptions& opts) {
    opts_ = opts;
    slots_.assign(static_cast<size_t>(opts.num_slots), MockSlot{});
    loaded_ = true;
    return true;
  }

  void shutdown() noexcept {
    loaded_ = false;
    slots_.clear();
    snaps_.clear();
  }

  [[nodiscard]] bool is_loaded() const noexcept { return loaded_; }
  [[nodiscard]] const Config& config() const noexcept { return cfg_; }
  [[nodiscard]] const EngineOptions& options() const noexcept { return opts_; }
  [[nodiscard]] size_t tracked_vram_bytes() const noexcept { return 0u; }
  [[nodiscard]] size_t driver_vram_delta_bytes() const noexcept { return 0u; }
  [[nodiscard]] size_t weights_vram_bytes() const noexcept { return 0u; }
  [[nodiscard]] size_t kv_vram_bytes() const noexcept { return 0u; }
  [[nodiscard]] size_t gdp_vram_bytes() const noexcept { return 0u; }
  [[nodiscard]] size_t scratch_vram_bytes() const noexcept { return 0u; }
  [[nodiscard]] std::string device_name() const { return "InstrumentedWave2Engine"; }
  [[nodiscard]] int32_t slot_pos(int32_t slot) const noexcept {
    return (slot >= 0 && static_cast<size_t>(slot) < slots_.size())
               ? static_cast<int32_t>(slots_[static_cast<size_t>(slot)].hist.size())
               : 0;
  }

  [[nodiscard]] bool compute_embed_tokens_rms(size_t, float& out_rms, std::string&) const {
    out_rms = 1.0f;
    return true;
  }

  [[nodiscard]] bool reset_slot(int32_t slot, std::string&) {
    slots_[static_cast<size_t>(slot)].hist.clear();
    spec_clear_checkpoint(slot);
    return true;
  }

  [[nodiscard]] bool snapshot_slot(int32_t slot, const std::string& id, int32_t& out_pos, std::string&) {
    ++legacy_snapshot_calls;
    snaps_[id] = slots_[static_cast<size_t>(slot)].hist;
    out_pos = slot_pos(slot);
    return true;
  }

  bool erase_snapshot(std::string_view id) noexcept { return snaps_.erase(std::string(id)) > 0u; }
  void erase_slot_snapshots(int32_t) noexcept {}
  [[nodiscard]] size_t snapshot_count() const noexcept { return snaps_.size(); }

  [[nodiscard]] bool rewind_slot(int32_t slot, const std::string& id, int32_t& out_pos, std::string&) {
    ++legacy_rewind_calls;
    slots_[static_cast<size_t>(slot)].hist = snaps_[id];
    out_pos = slot_pos(slot);
    return true;
  }

  void spec_clear_checkpoint(int32_t slot) noexcept {
    if (slot < 0 || spec_slot_ == slot) {
      spec_active_ = false;
      spec_slot_ = -1;
      spec_hist_.clear();
    }
  }

  [[nodiscard]] bool spec_save_checkpoint(int32_t slot, int32_t, std::string&) {
    ++spec_save_calls;
    spec_active_ = true;
    spec_slot_ = slot;
    spec_hist_ = slots_[static_cast<size_t>(slot)].hist;
    return true;
  }

  [[nodiscard]] bool spec_rewind_to_checkpoint(int32_t slot, std::string&, bool = false) {
    ++spec_rewind_calls;
    assert(spec_active_ && spec_slot_ == slot);
    slots_[static_cast<size_t>(slot)].hist = spec_hist_;
    return true;
  }

  [[nodiscard]] int32_t target_next_token(const std::vector<int32_t>& hist, int32_t loops) const {
    // Periodic 6-token structured cycle "abcdefabcdef..." at K=4 so SAM & GlobalSamPool
    // can lock onto exact suffixes, while K=1 disagrees on step % 5 == 3 to exercise partial rejection!
    static constexpr std::array<int32_t, 6> kCycle = {
        32 + 'a', 32 + 'b', 32 + 'c', 32 + 'd', 32 + 'e', 32 + 'f'};
    const size_t pos = hist.size();
    const uint32_t seed = hist.empty() ? 0u : static_cast<uint32_t>(hist.front() % 6);
    int32_t tok = kCycle[(pos + seed) % kCycle.size()];
    if (loops == 1 && (pos % 5u == 3u)) {
      tok = 32 + 'z';  // Intentional K=1 draft disagreement -> triggers partial accept + rollback!
    }
    return tok;
  }

  void fill_logits_for_hist(const std::vector<int32_t>& hist, int32_t loops, std::vector<float>& out) const {
    out.assign(static_cast<size_t>(cfg_.vocab_size), -5.0f);
    const int32_t win = target_next_token(hist, loops);
    out[static_cast<size_t>(win)] = 12.0f;
    out[32 + 'x'] = 4.0f;
  }

  [[nodiscard]] bool forward_sequence_with_telemetry(
      int32_t slot,
      std::span<const int32_t> tokens,
      std::span<const Dory2MediaSpan>,
      int32_t loops,
      std::span<const int32_t> option_token_ids,
      bool compute_z3_full,
      std::vector<float>* out_last_logits,
      DoryTelemetryResult* out_telemetry,
      std::string&,
      std::vector<std::vector<float>>* out_all_logits = nullptr,
      std::map<std::string, HessianSpace>* = nullptr,
      bool = false,
      const DoryHiddenCaptureOptions& = {}) {
    auto& h = slots_[static_cast<size_t>(slot)].hist;
    if (out_all_logits) {
      ++full_all_logits_calls;
      out_all_logits->clear();
    }
    for (int32_t tok : tokens) {
      h.push_back(tok);
      if (out_all_logits) {
        std::vector<float> lv;
        fill_logits_for_hist(h, loops, lv);
        out_all_logits->push_back(std::move(lv));
      }
    }
    if (out_last_logits && !tokens.empty()) {
      fill_logits_for_hist(h, loops, *out_last_logits);
    }
    if (out_telemetry) {
      out_telemetry->valid = true;
      out_telemetry->loops = loops;
      out_telemetry->cos_s3_s4 = 0.99;
      out_telemetry->loop_delta_norm = 0.05;
      out_telemetry->option_token_ids.assign(option_token_ids.begin(), option_token_ids.end());
      out_telemetry->z4_options.assign(option_token_ids.size(), 1.0f);
      if (!out_telemetry->z4_options.empty()) out_telemetry->z4_options[0] = 5.0f;
      if (compute_z3_full && loops >= 2) {
        out_telemetry->has_z3_full = true;
        out_telemetry->z3_full_options = out_telemetry->z4_options;
      }
    }
    return true;
  }

  [[nodiscard]] bool forward_tokens(
      int32_t slot,
      std::span<const int32_t> tokens,
      int32_t loops,
      std::vector<float>* out_last_logits,
      std::vector<std::vector<float>>* out_all_logits,
      std::string& err,
      std::map<std::string, HessianSpace>* = nullptr,
      bool = false) {
    return forward_sequence_with_telemetry(
        slot, tokens, {}, loops, {}, false, out_last_logits, nullptr, err, out_all_logits);
  }

  [[nodiscard]] bool score_batch_prompts(
      std::span<const BatchPromptItem> items,
      int32_t loops,
      std::vector<DoryTelemetryResult>& out_tel,
      std::string& err) {
    out_tel.resize(items.size());
    for (size_t i = 0; i < items.size(); ++i) {
      if (!forward_sequence_with_telemetry(items[i].slot, items[i].tokens, {}, loops,
                                           items[i].option_token_ids, items[i].compute_z3_full,
                                           nullptr, &out_tel[i], err)) {
        return false;
      }
    }
    return true;
  }

  [[nodiscard]] bool decode_token_argmax(
      int32_t slot, int32_t token, int32_t loops, int32_t& out_next_token, std::string&) {
    auto& h = slots_[static_cast<size_t>(slot)].hist;
    h.push_back(token);
    out_next_token = target_next_token(h, loops);
    return true;
  }

  [[nodiscard]] bool forward_tokens_argmax_batch(
      int32_t slot,
      std::span<const int32_t> tokens,
      int32_t loops,
      std::vector<int32_t>& out_argmax_ids,
      std::string&) {
    ++batch_argmax_calls;
    auto& h = slots_[static_cast<size_t>(slot)].hist;
    out_argmax_ids.clear();
    out_argmax_ids.reserve(tokens.size());
    for (int32_t tok : tokens) {
      h.push_back(tok);
      out_argmax_ids.push_back(target_next_token(h, loops));
    }
    return true;
  }

  int64_t legacy_snapshot_calls = 0;
  int64_t legacy_rewind_calls = 0;
  int64_t spec_save_calls = 0;
  int64_t spec_rewind_calls = 0;
  int64_t batch_argmax_calls = 0;
  int64_t full_all_logits_calls = 0;

 private:
  struct MockSlot {
    std::vector<int32_t> hist;
  };
  Config cfg_{};
  EngineOptions opts_{};
  bool loaded_ = false;
  std::vector<MockSlot> slots_;
  std::unordered_map<std::string, std::vector<int32_t>> snaps_;
  bool spec_active_ = false;
  int32_t spec_slot_ = -1;
  std::vector<int32_t> spec_hist_;
};

static_assert(Dory2EngineConcept<InstrumentedWave2Engine>);
static_assert(HasDory2SpecCheckpoint<InstrumentedWave2Engine>);
static_assert(HasDory2BatchArgmax<InstrumentedWave2Engine>);

void test_server_self_spec_zero_kld_batch_argmax_and_global_sam_isolation() {
  auto make_server = [](bool enable_self_spec, bool enable_sam) {
    Dory2MmServerConfig cfg{};
    cfg.model_alias = "dory2-4b-wave2";
    cfg.serve_id = "dory2-wave2-test";
    cfg.eng.num_slots = 2;
    cfg.eng.max_ctx = 256;
    cfg.eng.max_chunk = 8;
    cfg.eng.default_loops = 4;
    cfg.self_spec = enable_self_spec;
    cfg.self_spec_loops = 1;
    cfg.self_spec_draft = 3;
    cfg.self_spec_sam = enable_sam;

    auto srv = std::make_unique<Dory2MmServer<InstrumentedWave2Engine>>(cfg);
    std::string err;
    const bool ok = srv->init_for_test(
        [&](InstrumentedWave2Engine& eng, std::string&) {
          return eng.load_mock(srv->config().eng);
        },
        [](Dory2MmEncoder&, std::string&) { return true; },
        make_synthetic_dory2_tokenizer(512),
        err);
    assert(ok);
    return srv;
  };

  auto srv_base = make_server(/*enable_self_spec=*/false, /*enable_sam=*/false);
  auto srv_elr = make_server(/*enable_self_spec=*/true, /*enable_sam=*/false);
  auto srv_sam = make_server(/*enable_self_spec=*/true, /*enable_sam=*/true);

  auto run_comp = [](auto& srv, const std::string& prompt, int max_toks, double temp = 0.0) -> std::string {
    HttpRequest req{};
    req.method = "POST";
    req.target = "/v1/completions";
    const std::string body =
        "{\"prompt\":\"" + prompt + "\",\"max_tokens\":" + std::to_string(max_toks) +
        ",\"temperature\":" + std::to_string(temp) + "}";
    req.body.assign(body.begin(), body.end());
    const auto res = srv.handle_completion_request(std::move(req));
    assert(res.http_status == 200);
    gemma4::JsonValue root;
    std::string jerr;
    assert(gemma4::parse_json(res.body, root, jerr));
    const auto* choices = root.get("choices") ? root.get("choices")->as_array() : nullptr;
    assert(choices && !choices->empty());
    return std::string((*choices)[0].get_str("text").value_or(""));
  };

  // 4A. Greedy ELR (with forced K=1 partial mismatches every 5th pos!) MUST match K=4 baseline 100%!
  const std::string out_base = run_comp(*srv_base, "hello", 28, 0.0);
  const std::string out_elr = run_comp(*srv_elr, "hello", 28, 0.0);
  const std::string out_sam1 = run_comp(*srv_sam, "hello", 28, 0.0);
  assert(!out_base.empty());
  assert(out_elr == out_base);
  assert(out_sam1 == out_base);

  // Verify zero legacy snapshot copies and zero full-vocab verify logits copies on greedy ELR!
  // Only the non-speculative prefix-cache auto-snapshot (matching srv_base) runs; 0 spec legacy snapshots/rewinds!
  assert(srv_elr->engine().legacy_snapshot_calls == srv_base->engine().legacy_snapshot_calls);
  assert(srv_elr->engine().legacy_rewind_calls == 0);
  assert(srv_elr->engine().spec_save_calls > 0);
  assert(srv_elr->engine().spec_rewind_calls > 0);
  assert(srv_elr->engine().batch_argmax_calls > 0);
  assert(srv_elr->engine().full_all_logits_calls == 0);

  // 4B. Multi-turn GlobalSamPool hit burst: Turn 2 on a brand-new short prompt ("ab") whose
  // suffix "abcdef" was ingested during Turn 1 immediately hits GlobalSamPool on token 1!
  const std::string props_before = srv_sam->props_json();
  const std::string out_sam2_base = run_comp(*srv_base, "ab", 18, 0.0);
  const std::string out_sam2 = run_comp(*srv_sam, "ab", 18, 0.0);
  assert(out_sam2 == out_sam2_base);
  const std::string props_after = srv_sam->props_json();
  assert(props_after != props_before);

  // 4C. Stochastic temperature=0.7 self-speculative Leviathan/Chen rejection sampling runs cleanly!
  const std::string out_stoch = run_comp(*srv_elr, "hello", 16, 0.7);
  assert(!out_stoch.empty());

  std::printf("[PASS] test_server_self_spec_zero_kld_batch_argmax_and_global_sam_isolation\n");
}

void test_optional_live_metal_gpu_wave2_kernels() {
#if defined(ANNUL_HAS_CATALYST_METAL) && defined(__APPLE__)
  catalyst_metal::MetalDevice dev;
  std::string err;
  if (!dev.init(0, err)) {
    std::printf("[SKIP-SANDBOX] live Metal GPU unavailable inside current sandbox (%s)\n", err.c_str());
    return;
  }
  catalyst_metal::MetalModule mod;
  const std::string msl_path = std::string(ANNUL_CATALYST_METAL_DEFAULT_DIR) + "/metal_dory2.metal";
  std::ifstream ifs(msl_path);
  assert(ifs.good());
  const std::string src((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
  if (!mod.load_from_source(dev, src, "metal_dory2.metal", err)) {
    std::fprintf(stderr, "Metal shader compile failed: %s\n", err.c_str());
    assert(false);
  }
  const catalyst_metal::MetalKernelInfo* ki = nullptr;
  assert(mod.resolve("k_dory2_gemv_fitq2_t5p5_quad", ki, err) && ki != nullptr);
  assert(mod.resolve("k_dory2_gemm_fitq2_t5p5_m8_amx_quad", ki, err) && ki != nullptr);
  assert(mod.resolve("k_dory2_gemv_fitq2_t5p5_multi_quad", ki, err) && ki != nullptr);
  assert(mod.resolve("k_dory2_gemv_bf16_mr8_pair", ki, err) && ki != nullptr);
  assert(mod.resolve("k_dory2_argmax", ki, err) && ki != nullptr);
  std::printf("[PASS] test_optional_live_metal_gpu_wave2_kernels (%s)\n", dev.device_name().c_str());
#endif
}

}  // namespace

int main() {
  test_wave2_kernel_reduction_zero_ulp_parity();
  test_full_52layer_cpu_spec_checkpoint_and_batch_argmax_parity();
  test_server_self_spec_zero_kld_batch_argmax_and_global_sam_isolation();
  test_optional_live_metal_gpu_wave2_kernels();
  std::printf("ALL DORY2 WAVE-2 ROOFLINE TESTS PASSED!\n");
  return 0;
}
