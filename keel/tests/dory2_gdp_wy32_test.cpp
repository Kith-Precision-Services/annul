// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// Standalone C++20 verification, adversarial parity, precision-ablation, and
// device-kernel threadblock execution suite for Dory 2.0 Chunkwise Compact-WY32
// 3-Householder Parallel Gated DeltaProduct (GDP) Scan.

#include <algorithm>
#include <barrier>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <random>
#include <thread>
#include <vector>

// ============================================================================
// Host Threadblock Simulator Hooks for Embedded CUDA / AMD Catalyst-AQL Kernels
// Compiles and executes the literal __global__ GPU kernels in dory2_gdp_wy32.hpp!
// ============================================================================
namespace gpu_sim {

struct Dim3 {
  uint32_t x = 0u;
  uint32_t y = 0u;
  uint32_t z = 0u;
};

inline thread_local Dim3 blockIdx{};
inline thread_local Dim3 threadIdx{};
inline std::barrier<>* g_active_barrier = nullptr;

inline void sync_threads() noexcept {
  g_active_barrier->arrive_and_wait();
}

template <typename KernelFn>
inline void launch_grid_2d(
    uint32_t grid_x,
    uint32_t grid_y,
    uint32_t block_x,
    KernelFn&& fn) {
  // Execute one threadblock at a time with block_x real OS threads synced at
  // every __syncthreads() barrier so function-local __shared__ (static) arrays
  // behave identically to GPU LDS / Shared Memory.
  for (uint32_t by = 0u; by < grid_y; ++by) {
    for (uint32_t bx = 0u; bx < grid_x; ++bx) {
      std::barrier<> bar(static_cast<std::ptrdiff_t>(block_x));
      g_active_barrier = &bar;
      std::vector<std::thread> threads;
      threads.reserve(block_x);
      for (uint32_t tx = 0u; tx < block_x; ++tx) {
        threads.emplace_back([&, bx, by, tx]() {
          blockIdx = Dim3{bx, by, 0u};
          threadIdx = Dim3{tx, 0u, 0u};
          fn();
        });
      }
      for (auto& th : threads) th.join();
      g_active_barrier = nullptr;
    }
  }
}

}  // namespace gpu_sim

using gpu_sim::blockIdx;
using gpu_sim::threadIdx;
using std::min;

#define __HIP_PLATFORM_AMD__ 1
#define __global__
#define __launch_bounds__(N)
#define __shared__ static
#define __syncthreads() ::gpu_sim::sync_threads()

#include "kps/keel/dory2_gdp_wy32.hpp"

#undef __syncthreads
#undef __shared__
#undef __launch_bounds__
#undef __global__
#undef __HIP_PLATFORM_AMD__

namespace {

using namespace kps::keel::dory2_wy32;

struct ParityMetrics {
  double cosine = 1.0;
  double max_abs = 0.0;
  double rmse = 0.0;
};

ParityMetrics compare_buffers(const float* a, const float* b, size_t n) {
  long double dot = 0.0L;
  long double na = 0.0L;
  long double nb = 0.0L;
  long double sq_err = 0.0L;
  double max_abs = 0.0;
  for (size_t i = 0; i < n; ++i) {
    const double va = static_cast<double>(a[i]);
    const double vb = static_cast<double>(b[i]);
    if (!std::isfinite(va) || !std::isfinite(vb)) {
      return ParityMetrics{0.0, 1e30, 1e30};
    }
    const double d = std::abs(va - vb);
    if (d > max_abs) max_abs = d;
    dot += static_cast<long double>(va) * static_cast<long double>(vb);
    na += static_cast<long double>(va) * static_cast<long double>(va);
    nb += static_cast<long double>(vb) * static_cast<long double>(vb);
    sq_err += static_cast<long double>(va - vb) * static_cast<long double>(va - vb);
  }
  const double denom = std::sqrt(static_cast<double>(na)) * std::sqrt(static_cast<double>(nb));
  const double cos_v = (denom > 1e-30) ? static_cast<double>(dot / denom) : 1.0;
  const double rmse = (n > 0) ? std::sqrt(static_cast<double>(sq_err / static_cast<long double>(n))) : 0.0;
  return ParityMetrics{cos_v, max_abs, rmse};
}

struct SyntheticGdpInputs {
  uint32_t T = 0u;
  uint32_t v_stride = 11264u;
  std::vector<float> q_norm;   // [T, 8, 64]
  std::vector<float> k_norm;   // [T * 3, 8, 64]
  std::vector<float> v_conv;   // [T, v_stride]
  std::vector<float> decay;    // [T, 96]
  std::vector<float> beta;     // [T * 3, 96]
  std::vector<float> s_init;   // [96, 64, 32]
};

SyntheticGdpInputs make_realistic_gdp_inputs(
    uint32_t T,
    uint32_t v_stride,
    uint64_t seed,
    bool nonzero_init_state = true) {
  std::mt19937_64 rng(seed);
  std::normal_distribution<float> norm(0.0f, 1.0f);
  std::uniform_real_distribution<float> uni_decay(0.82f, 0.998f);
  std::uniform_real_distribution<float> uni_beta(0.05f, 0.88f);

  SyntheticGdpInputs in;
  in.T = T;
  in.v_stride = v_stride;
  in.q_norm.resize(static_cast<size_t>(T) * kGdpKeyHeads * kGdpKeyDim);
  in.k_norm.resize(static_cast<size_t>(T) * kGdpUpdates * kGdpKeyHeads * kGdpKeyDim);
  in.v_conv.resize(static_cast<size_t>(T) * v_stride, 0.0f);
  in.decay.resize(static_cast<size_t>(T) * kGdpValueHeads);
  in.beta.resize(static_cast<size_t>(T) * kGdpUpdates * kGdpValueHeads);
  in.s_init.resize(static_cast<size_t>(kGdpValueHeads) * kGdpKeyDim * kGdpValueDim, 0.0f);

  // Q is L2-normalized and scaled by 1/sqrt(64) = 0.125, matching k_dory2_gdp_prep_qkv.
  for (size_t v = 0; v < static_cast<size_t>(T) * kGdpKeyHeads; ++v) {
    float ss = 0.0f;
    float* q = in.q_norm.data() + v * kGdpKeyDim;
    for (uint32_t d = 0u; d < kGdpKeyDim; ++d) {
      q[d] = norm(rng);
      ss += q[d] * q[d];
    }
    const float inv = 0.125f / std::sqrt(ss + 1e-6f);
    for (uint32_t d = 0u; d < kGdpKeyDim; ++d) q[d] *= inv;
  }

  // K is L2-normalized (unit norm), matching k_dory2_gdp_prep_qkv.
  for (size_t v = 0; v < static_cast<size_t>(T) * kGdpUpdates * kGdpKeyHeads; ++v) {
    float ss = 0.0f;
    float* k = in.k_norm.data() + v * kGdpKeyDim;
    for (uint32_t d = 0u; d < kGdpKeyDim; ++d) {
      k[d] = norm(rng);
      ss += k[d] * k[d];
    }
    const float inv = 1.0f / std::sqrt(ss + 1e-6f);
    for (uint32_t d = 0u; d < kGdpKeyDim; ++d) k[d] *= inv;
  }

  // Populate v_conv [0..9215] and non-zero sentinel noise in [9216..v_stride) to catch stride bugs.
  for (uint32_t t = 0u; t < T; ++t) {
    float* row = in.v_conv.data() + static_cast<size_t>(t) * v_stride;
    for (uint32_t c = 0u; c < 9216u; ++c) row[c] = 0.35f * norm(rng);
    for (uint32_t c = 9216u; c < v_stride; ++c) row[c] = 777.0f;
  }

  for (size_t i = 0; i < in.decay.size(); ++i) in.decay[i] = uni_decay(rng);
  for (size_t i = 0; i < in.beta.size(); ++i) in.beta[i] = uni_beta(rng);

  if (nonzero_init_state) {
    for (size_t i = 0; i < in.s_init.size(); ++i) in.s_init[i] = 0.15f * norm(rng);
  }
  return in;
}

bool check_gate(
    const char* label,
    const ParityMetrics& m_ro,
    const ParityMetrics& m_st,
    double min_cos,
    double max_abs_tol) {
  const bool ok = (m_ro.cosine >= min_cos) && (m_st.cosine >= min_cos) &&
                  (m_ro.max_abs <= max_abs_tol) && (m_st.max_abs <= max_abs_tol);
  std::printf(
      "  [%s] %-44s | readout cos=%.8f max_abs=%.3e rmse=%.3e | state cos=%.8f max_abs=%.3e\n",
      ok ? "PASS" : "FAIL",
      label,
      m_ro.cosine, m_ro.max_abs, m_ro.rmse,
      m_st.cosine, m_st.max_abs);
  return ok;
}

}  // namespace

int main() {
  std::printf("=== Dory 2.0 Chunkwise Compact-WY32 (3-Householder GDP) Verification Suite ===\n\n");
  bool all_ok = true;
  GdpWy32Scratch scratch;

  // --------------------------------------------------------------------------
  // 1. Arbitrary Non-Aligned Length & Stride Sweep vs FP32 & FP64 Serial Scan
  // --------------------------------------------------------------------------
  std::printf("[Suite 1] Arbitrary Sequence Lengths & Strides vs Exact 3-Householder Serial Scan\n");
  const uint32_t lengths[] = {1u, 2u, 3u, 7u, 15u, 31u, 32u, 33u, 63u, 64u, 65u, 127u, 512u, 2048u, 4096u};
  for (uint32_t T : lengths) {
    const uint32_t v_stride = (T % 2u == 0u) ? 11264u : 9216u;
    const auto in = make_realistic_gdp_inputs(T, v_stride, 0xD0210000ull + T, true);

    std::vector<float> s_ref64 = in.s_init;
    std::vector<float> ro_ref64(static_cast<size_t>(T) * kGdpValueHeads * kGdpValueDim, 0.0f);
    gdp_scan_serial_ref_f64(
        in.q_norm.data(), in.k_norm.data(), in.v_conv.data(),
        in.decay.data(), in.beta.data(),
        s_ref64.data(), ro_ref64.data(), T, v_stride);

    std::vector<float> s_wy = in.s_init;
    std::vector<float> ro_wy(ro_ref64.size(), 0.0f);
    GdpWy32Options opts{};
    opts.num_threads = (T >= 512u) ? 8u : 0u;
    gdp_scan_chunk_wy32_f32(
        in.q_norm.data(), in.k_norm.data(), in.v_conv.data(),
        in.decay.data(), in.beta.data(),
        s_wy.data(), ro_wy.data(), T, v_stride, scratch, opts);

    char lbl[96];
    std::snprintf(lbl, sizeof(lbl), "T=%4u (v_stride=%5u) vs FP64 serial", T, v_stride);
    const auto m_ro = compare_buffers(ro_wy.data(), ro_ref64.data(), ro_wy.size());
    const auto m_st = compare_buffers(s_wy.data(), s_ref64.data(), s_wy.size());
    all_ok = check_gate(lbl, m_ro, m_st, 0.9999999, 5.0e-5) && all_ok;
  }

  // --------------------------------------------------------------------------
  // 2. Adversarial Edge-Case Torture Suite
  // --------------------------------------------------------------------------
  std::printf("\n[Suite 2] Adversarial Numerical Edge Cases (decay==0.0 resets, beta->0.999 collinear)\n");
  {
    // 2A: Mid-chunk hard decay == 0.0f resets (tests division-free g_pair[t_hi][t_lo] table!)
    auto in = make_realistic_gdp_inputs(97u, 11264u, 0xA11CE001ull, true);
    const uint32_t zero_toks[] = {0u, 5u, 17u, 31u, 32u, 48u, 96u};
    for (uint32_t zt : zero_toks) {
      for (uint32_t vh = 0u; vh < kGdpValueHeads; vh += 2u) {
        in.decay[static_cast<size_t>(zt) * kGdpValueHeads + vh] = 0.0f;
      }
    }
    std::vector<float> s_ref = in.s_init, s_wy = in.s_init;
    std::vector<float> ro_ref(97u * 96u * 32u, 0.0f), ro_wy(97u * 96u * 32u, 0.0f);
    gdp_scan_serial_ref_f64(in.q_norm.data(), in.k_norm.data(), in.v_conv.data(),
                            in.decay.data(), in.beta.data(), s_ref.data(), ro_ref.data(), 97u, 11264u);
    gdp_scan_chunk_wy32_f32(in.q_norm.data(), in.k_norm.data(), in.v_conv.data(),
                            in.decay.data(), in.beta.data(), s_wy.data(), ro_wy.data(), 97u, 11264u, scratch);
    all_ok = check_gate("2A: Mid-chunk decay == 0.0f hard resets",
                        compare_buffers(ro_wy.data(), ro_ref.data(), ro_wy.size()),
                        compare_buffers(s_wy.data(), s_ref.data(), s_wy.size()),
                        0.9999999, 2.5e-5) && all_ok;
  }
  {
    // 2B: Collinear k_0 == k_1 == k_2 with beta = 0.999f & decay = 0.9999f (stiffest I + L!)
    auto in = make_realistic_gdp_inputs(64u, 11264u, 0xA11CE002ull, true);
    for (uint32_t t = 0u; t < 64u; ++t) {
      for (uint32_t kh = 0u; kh < kGdpKeyHeads; ++kh) {
        const float* k0 = in.k_norm.data() + ((static_cast<size_t>(t) * 3u + 0u) * 8u + kh) * 64u;
        float* k1 = in.k_norm.data() + ((static_cast<size_t>(t) * 3u + 1u) * 8u + kh) * 64u;
        float* k2 = in.k_norm.data() + ((static_cast<size_t>(t) * 3u + 2u) * 8u + kh) * 64u;
        std::memcpy(k1, k0, 64u * sizeof(float));
        std::memcpy(k2, k0, 64u * sizeof(float));
      }
    }
    std::fill(in.beta.begin(), in.beta.end(), 0.999f);
    std::fill(in.decay.begin(), in.decay.end(), 0.9999f);

    std::vector<float> s_ref = in.s_init, s_wy = in.s_init;
    std::vector<float> ro_ref(64u * 96u * 32u, 0.0f), ro_wy(64u * 96u * 32u, 0.0f);
    gdp_scan_serial_ref_f64(in.q_norm.data(), in.k_norm.data(), in.v_conv.data(),
                            in.decay.data(), in.beta.data(), s_ref.data(), ro_ref.data(), 64u, 11264u);
    gdp_scan_chunk_wy32_f32(in.q_norm.data(), in.k_norm.data(), in.v_conv.data(),
                            in.decay.data(), in.beta.data(), s_wy.data(), ro_wy.data(), 64u, 11264u, scratch);
    all_ok = check_gate("2B: Collinear k0=k1=k2 + beta=0.999 stiff WY",
                        compare_buffers(ro_wy.data(), ro_ref.data(), ro_wy.size()),
                        compare_buffers(s_wy.data(), s_ref.data(), s_wy.size()),
                        0.9999995, 8.0e-5) && all_ok;
  }
  {
    // 2C: Unit retention decay == 1.0f across 3 chunks
    auto in = make_realistic_gdp_inputs(96u, 11264u, 0xA11CE003ull, true);
    std::fill(in.decay.begin(), in.decay.end(), 1.0f);
    std::vector<float> s_ref = in.s_init, s_wy = in.s_init;
    std::vector<float> ro_ref(96u * 96u * 32u, 0.0f), ro_wy(96u * 96u * 32u, 0.0f);
    gdp_scan_serial_ref_f64(in.q_norm.data(), in.k_norm.data(), in.v_conv.data(),
                            in.decay.data(), in.beta.data(), s_ref.data(), ro_ref.data(), 96u, 11264u);
    gdp_scan_chunk_wy32_f32(in.q_norm.data(), in.k_norm.data(), in.v_conv.data(),
                            in.decay.data(), in.beta.data(), s_wy.data(), ro_wy.data(), 96u, 11264u, scratch);
    all_ok = check_gate("2C: Unit retention decay == 1.0f (3 chunks)",
                        compare_buffers(ro_wy.data(), ro_ref.data(), ro_wy.size()),
                        compare_buffers(s_wy.data(), s_ref.data(), s_wy.size()),
                        0.9999999, 5.0e-5) && all_ok;
  }

  // --------------------------------------------------------------------------
  // 3. Multi-Slot _packed Continuous-Batching Parity (vgdp = 17 across 4 slots)
  // --------------------------------------------------------------------------
  std::printf("\n[Suite 3] Multi-Slot Packed Continuous Batching (Dory2PackedSliceMeta, vgdp=17)\n");
  {
    constexpr uint32_t kNumSlots = 4u;
    constexpr uint32_t kNumVgdp = 20u;
    constexpr uint32_t kTargetVgdp = 17u;
    constexpr size_t kLayerStateFloats = static_cast<size_t>(kGdpValueHeads) * kGdpKeyDim * kGdpValueDim;

    const Dory2PackedSliceMeta slices[4] = {
        {2, 0u,   1u,   100u},   // 1-token decode slice on slot 2
        {0, 1u,   47u,  0u},     // 47-token unaligned prefill on slot 0
        {3, 48u,  32u,  512u},   // exact 32-token chunk on slot 3
        {1, 80u,  129u, 64u},    // 129-token (5 chunks) slice on slot 1
    };
    const uint32_t total_T = 209u;
    const auto in = make_realistic_gdp_inputs(total_T, 11264u, 0xB47C4001ull, false);

    std::mt19937_64 srng(0x51075107ull);
    std::normal_distribution<float> snorm(0.0f, 0.12f);
    std::vector<std::vector<float>> slots_ref(kNumSlots, std::vector<float>(kNumVgdp * kLayerStateFloats));
    for (uint32_t s = 0u; s < kNumSlots; ++s) {
      for (float& v : slots_ref[s]) v = snorm(srng);
    }
    auto slots_wy = slots_ref;

    std::vector<float> ro_ref(static_cast<size_t>(total_T) * 96u * 32u, 0.0f);
    for (const auto& sl : slices) {
      float* s_layer = slots_ref[static_cast<size_t>(sl.slot)].data() + kTargetVgdp * kLayerStateFloats;
      gdp_scan_serial_ref_f64(
          in.q_norm.data() + static_cast<size_t>(sl.tok_off) * 8u * 64u,
          in.k_norm.data() + static_cast<size_t>(sl.tok_off) * 3u * 8u * 64u,
          in.v_conv.data() + static_cast<size_t>(sl.tok_off) * 11264u,
          in.decay.data() + static_cast<size_t>(sl.tok_off) * 96u,
          in.beta.data() + static_cast<size_t>(sl.tok_off) * 3u * 96u,
          s_layer,
          ro_ref.data() + static_cast<size_t>(sl.tok_off) * 96u * 32u,
          sl.tok_len,
          11264u);
    }

    float* slot_ptrs[kNumSlots] = {
        slots_wy[0].data(), slots_wy[1].data(), slots_wy[2].data(), slots_wy[3].data()};
    std::vector<float> ro_wy(ro_ref.size(), 0.0f);
    GdpWy32Options popts{};
    popts.num_threads = 4u;
    gdp_scan_chunk_wy32_packed_f32(
        in.q_norm.data(), in.k_norm.data(), in.v_conv.data(),
        in.decay.data(), in.beta.data(),
        slot_ptrs, slices, 4u, kTargetVgdp, ro_wy.data(), 11264u, scratch, popts);

    const auto m_ro = compare_buffers(ro_wy.data(), ro_ref.data(), ro_wy.size());
    ParityMetrics worst_st{1.0, 0.0, 0.0};
    for (uint32_t s = 0u; s < kNumSlots; ++s) {
      // Check entire 20-layer slab to guarantee zero out-of-bounds corruption of neighboring vgdp layers!
      const auto ms = compare_buffers(slots_wy[s].data(), slots_ref[s].data(), slots_ref[s].size());
      worst_st.cosine = std::min(worst_st.cosine, ms.cosine);
      worst_st.max_abs = std::max(worst_st.max_abs, ms.max_abs);
      worst_st.rmse = std::max(worst_st.rmse, ms.rmse);
    }
    all_ok = check_gate("4-slot packed batch (1, 47, 32, 129) + slab guard",
                        m_ro, worst_st, 0.9999999, 5.0e-5) && all_ok;
  }

  // --------------------------------------------------------------------------
  // 4. Direct Threadblock Execution of Embedded CUDA / AMD AQL __global__ Kernels
  // --------------------------------------------------------------------------
  std::printf("\n[Suite 4] Direct 128-Thread / 32-Thread Execution of Embedded GPU __global__ Kernels\n");
  {
    const Dory2PackedSliceMeta slices[2] = {
        {0, 0u,  19u, 0u},
        {1, 19u, 45u, 32u},
    };
    const uint32_t total_T = 64u;
    const auto in = make_realistic_gdp_inputs(total_T, 11264u, 0x6000DEADull, true);

    std::vector<float> slot0_ref = in.s_init;
    std::vector<float> slot1_ref = in.s_init;
    for (float& v : slot1_ref) v *= -0.7f;
    auto slot0_gpu = slot0_ref;
    auto slot1_gpu = slot1_ref;

    std::vector<float> ro_ref(static_cast<size_t>(total_T) * 96u * 32u, 0.0f);
    gdp_scan_serial_ref_f64(
        in.q_norm.data(), in.k_norm.data(), in.v_conv.data(),
        in.decay.data(), in.beta.data(), slot0_ref.data(), ro_ref.data(), 19u, 11264u);
    gdp_scan_serial_ref_f64(
        in.q_norm.data() + 19u * 8u * 64u,
        in.k_norm.data() + 19u * 3u * 8u * 64u,
        in.v_conv.data() + 19u * 11264u,
        in.decay.data() + 19u * 96u,
        in.beta.data() + 19u * 3u * 96u,
        slot1_ref.data(),
        ro_ref.data() + 19u * 96u * 32u,
        45u, 11264u);

    std::vector<Dory2WyChunkTask> tasks;
    uint32_t slice_task_base[2] = {0u, 0u};
    for (uint32_t si = 0u; si < 2u; ++si) {
      slice_task_base[si] = static_cast<uint32_t>(tasks.size());
      const uint32_t nc = (slices[si].tok_len + 31u) / 32u;
      for (uint32_t ci = 0u; ci < nc; ++ci) {
        const uint32_t off = slices[si].tok_off + ci * 32u;
        const uint32_t clen = std::min<uint32_t>(32u, slices[si].tok_off + slices[si].tok_len - off);
        tasks.push_back(Dory2WyChunkTask{si, off, clen, 0u});
      }
    }
    const uint32_t total_chunks = static_cast<uint32_t>(tasks.size());
    scratch.ensure(total_chunks);

    // Stage 0 __global__ launch: Grid(8, total_chunks), Block(128)
    gpu_sim::launch_grid_2d(8u, total_chunks, 128u, [&]() {
      k_dory2_gdp_wy32_gram_kh8(
          in.q_norm.data(), in.k_norm.data(), tasks.data(),
          scratch.gram_kk.data(), scratch.gram_qk.data(), total_chunks);
    });

    // Stage 1 __global__ launch: Grid(96, total_chunks), Block(128)
    gpu_sim::launch_grid_2d(96u, total_chunks, 128u, [&]() {
      k_dory2_gdp_wy32_solve(
          in.k_norm.data(), in.v_conv.data(), in.decay.data(), in.beta.data(),
          scratch.gram_kk.data(), tasks.data(),
          scratch.wy_u.data(), scratch.wy_w.data(), total_chunks, 11264u);
    });

    // Stage 2 __global__ launch: Grid(96, 2), Block(32)
    uint64_t slot_u64_ptrs[2] = {
        reinterpret_cast<uint64_t>(slot0_gpu.data()),
        reinterpret_cast<uint64_t>(slot1_gpu.data()),
    };
    std::vector<float> ro_gpu(ro_ref.size(), 0.0f);
    gpu_sim::launch_grid_2d(96u, 2u, 32u, [&]() {
      k_dory2_gdp_wy32_prop_packed(
          in.q_norm.data(), in.k_norm.data(), in.decay.data(),
          scratch.gram_qk.data(), scratch.wy_u.data(), scratch.wy_w.data(),
          slot_u64_ptrs, slices, slice_task_base,
          ro_gpu.data(), total_chunks, 2u, 0u);
    });

    const auto m_ro = compare_buffers(ro_gpu.data(), ro_ref.data(), ro_gpu.size());
    const auto m_s0 = compare_buffers(slot0_gpu.data(), slot0_ref.data(), slot0_gpu.size());
    const auto m_s1 = compare_buffers(slot1_gpu.data(), slot1_ref.data(), slot1_gpu.size());
    const ParityMetrics m_st{
        std::min(m_s0.cosine, m_s1.cosine),
        std::max(m_s0.max_abs, m_s1.max_abs),
        std::max(m_s0.rmse, m_s1.rmse)};
    all_ok = check_gate("CUDA/AQL __global__ kernels (3 stages, 2 slots)",
                        m_ro, m_st, 0.9999999, 5.0e-5) && all_ok;
  }

  // --------------------------------------------------------------------------
  // 5. 32,768-Token (64 x 512 Micro-Chunked) Long-Context Precision Ablation
  // --------------------------------------------------------------------------
  std::printf("\n[Suite 5] 32,768-Token (64 x C=512 Micro-Chunks = 98,304 Reflections) Precision Ablation\n");
  {
    constexpr uint32_t kMicroChunk = 512u;
    constexpr uint32_t kNumSteps = 64u;  // 64 * 512 = 32,768 tokens!

    std::vector<float> s_f64(static_cast<size_t>(kGdpValueHeads) * 64u * 32u, 0.0f);
    std::vector<float> s_f32_serial = s_f64;
    std::vector<float> s_wy_fp32 = s_f64;
    std::vector<float> s_wy_bf16_gram = s_f64;
    std::vector<float> s_wy_bf16_rest512 = s_f64;
    std::vector<float> s_wy_bf16_both = s_f64;

    std::vector<float> ro_f64(static_cast<size_t>(kMicroChunk) * 96u * 32u, 0.0f);
    std::vector<float> ro_f32_serial(ro_f64.size(), 0.0f);
    std::vector<float> ro_wy_fp32(ro_f64.size(), 0.0f);
    std::vector<float> ro_wy_bf16_gram(ro_f64.size(), 0.0f);
    std::vector<float> ro_wy_bf16_rest512(ro_f64.size(), 0.0f);
    std::vector<float> ro_wy_bf16_both(ro_f64.size(), 0.0f);

    for (uint32_t step = 0u; step < kNumSteps; ++step) {
      const auto in = make_realistic_gdp_inputs(kMicroChunk, 9216u, 0x32768000ull + step, false);

      gdp_scan_serial_ref_f64(
          in.q_norm.data(), in.k_norm.data(), in.v_conv.data(),
          in.decay.data(), in.beta.data(), s_f64.data(), ro_f64.data(), kMicroChunk, 9216u);

      gdp_scan_serial_ref_f32(
          in.q_norm.data(), in.k_norm.data(), in.v_conv.data(),
          in.decay.data(), in.beta.data(), s_f32_serial.data(), ro_f32_serial.data(), kMicroChunk, 9216u);

      GdpWy32Options o_fp32{false, false, 8u};
      gdp_scan_chunk_wy32_f32(
          in.q_norm.data(), in.k_norm.data(), in.v_conv.data(),
          in.decay.data(), in.beta.data(), s_wy_fp32.data(), ro_wy_fp32.data(),
          kMicroChunk, 9216u, scratch, o_fp32);

      GdpWy32Options o_gram{true, false, 8u};
      gdp_scan_chunk_wy32_f32(
          in.q_norm.data(), in.k_norm.data(), in.v_conv.data(),
          in.decay.data(), in.beta.data(), s_wy_bf16_gram.data(), ro_wy_bf16_gram.data(),
          kMicroChunk, 9216u, scratch, o_gram);

      // Simulate BF16 resting state stored in VRAM between C=512 micro-chunk launches (24.61 MiB/lane!)
      GdpWy32Options o_rest512{false, false, 8u};
      gdp_scan_chunk_wy32_f32(
          in.q_norm.data(), in.k_norm.data(), in.v_conv.data(),
          in.decay.data(), in.beta.data(), s_wy_bf16_rest512.data(), ro_wy_bf16_rest512.data(),
          kMicroChunk, 9216u, scratch, o_rest512);
      for (float& v : s_wy_bf16_rest512) v = round_bf16(v);

      GdpWy32Options o_both{true, false, 8u};
      gdp_scan_chunk_wy32_f32(
          in.q_norm.data(), in.k_norm.data(), in.v_conv.data(),
          in.decay.data(), in.beta.data(), s_wy_bf16_both.data(), ro_wy_bf16_both.data(),
          kMicroChunk, 9216u, scratch, o_both);
      for (float& v : s_wy_bf16_both) v = round_bf16(v);
    }

    all_ok = check_gate("32k A: FP32 Serial Scan vs FP64 Oracle",
                        compare_buffers(ro_f32_serial.data(), ro_f64.data(), ro_f64.size()),
                        compare_buffers(s_f32_serial.data(), s_f64.data(), s_f64.size()),
                        0.9999999, 5.0e-5) && all_ok;
    all_ok = check_gate("32k B: Pure-FP32 Compact-WY32 vs FP64 Oracle",
                        compare_buffers(ro_wy_fp32.data(), ro_f64.data(), ro_f64.size()),
                        compare_buffers(s_wy_fp32.data(), s_f64.data(), s_f64.size()),
                        0.9999999, 5.0e-5) && all_ok;
    all_ok = check_gate("32k C: BF16-Gram Matrix-Tile WY32 vs FP64",
                        compare_buffers(ro_wy_bf16_gram.data(), ro_f64.data(), ro_f64.size()),
                        compare_buffers(s_wy_bf16_gram.data(), s_f64.data(), s_f64.size()),
                        0.99995, 1.5e-2) && all_ok;
    all_ok = check_gate("32k D: BF16-Resting gdp_s (per-512) vs FP64",
                        compare_buffers(ro_wy_bf16_rest512.data(), ro_f64.data(), ro_f64.size()),
                        compare_buffers(s_wy_bf16_rest512.data(), s_f64.data(), s_f64.size()),
                        0.99995, 1.5e-2) && all_ok;
    all_ok = check_gate("32k E: BF16-Gram + BF16-Resting gdp_s vs FP64",
                        compare_buffers(ro_wy_bf16_both.data(), ro_f64.data(), ro_f64.size()),
                        compare_buffers(s_wy_bf16_both.data(), s_f64.data(), s_f64.size()),
                        0.99990, 2.0e-2) && all_ok;
  }

  // --------------------------------------------------------------------------
  // 6. Throughput & Structural Parallelism Profile (C=512 & T=4096)
  // --------------------------------------------------------------------------
  std::printf("\n[Suite 6] Host Multi-Core Benchmark & Structural GPU Parallelism Profile\n");
  for (uint32_t T : {512u, 4096u}) {
    const auto in = make_realistic_gdp_inputs(T, 11264u, 0xBEEF0000ull + T, true);
    std::vector<float> s_ser = in.s_init;
    std::vector<float> s_wy = in.s_init;
    std::vector<float> ro_ser(static_cast<size_t>(T) * 96u * 32u, 0.0f);
    std::vector<float> ro_wy(ro_ser.size(), 0.0f);

    const uint32_t iters = (T == 512u) ? 20u : 5u;

    // Warmup
    gdp_scan_serial_ref_f32(
        in.q_norm.data(), in.k_norm.data(), in.v_conv.data(),
        in.decay.data(), in.beta.data(), s_ser.data(), ro_ser.data(), T, 11264u);
    GdpWy32Options bopts{false, false, 8u};
    gdp_scan_chunk_wy32_f32(
        in.q_norm.data(), in.k_norm.data(), in.v_conv.data(),
        in.decay.data(), in.beta.data(), s_wy.data(), ro_wy.data(), T, 11264u, scratch, bopts);

    const auto t0 = std::chrono::steady_clock::now();
    for (uint32_t it = 0u; it < iters; ++it) {
      gdp_scan_serial_ref_f32(
          in.q_norm.data(), in.k_norm.data(), in.v_conv.data(),
          in.decay.data(), in.beta.data(), s_ser.data(), ro_ser.data(), T, 11264u);
    }
    const auto t1 = std::chrono::steady_clock::now();
    for (uint32_t it = 0u; it < iters; ++it) {
      gdp_scan_chunk_wy32_f32(
          in.q_norm.data(), in.k_norm.data(), in.v_conv.data(),
          in.decay.data(), in.beta.data(), s_wy.data(), ro_wy.data(), T, 11264u, scratch, bopts);
    }
    const auto t2 = std::chrono::steady_clock::now();

    const double ms_ser = std::chrono::duration<double, std::milli>(t1 - t0).count() / iters;
    const double ms_wy = std::chrono::duration<double, std::milli>(t2 - t1).count() / iters;
    const uint32_t n_chunks = (T + 31u) / 32u;
    std::printf(
        "  T=%4u (%3u chunks) | serial_1T=%7.3f ms | wy32_8T=%7.3f ms | seq_depth: %5u -> %3u steps (96x) | "
        "Stage0_WGs=%4u (12x Gram reuse) | Stage1_WGs=%5u\n",
        T, n_chunks, ms_ser, ms_wy, T * 3u, n_chunks, 8u * n_chunks, 96u * n_chunks);
  }

  std::printf("\nOVERALL RESULT: %s\n", all_ok ? "ALL GATES PASSED (0 FAILURES)" : "FAILED");
  return all_ok ? 0 : 1;
}
