// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// Live Apple Silicon Catalyst-Metal GPU parity suite for Dory 2.0:
//   - Verifies Dory2MetalEngine satisfies Dory2EngineConcept & HasDory2Snapshots
//   - Compiles keel/src/metal/metal_dory2.metal on the live Metal GPU and resolves all 46 kernels
//   - Verifies exact GPU vs CPU FP32 parity (< 1e-3) across:
//       * BF16 GEMV (M=1) & simdgroup_float8x8 GEMM (M=37) + bias/add/stride
//       * Q8_0 SOA quant_x_q8_1 + GEMV (M=1) + simdgroup_float8x8 GEMM (M=41) + packed lm_head gather
//       * FITQ2 prep_x (SUH + FWHT-128) + T5P5 (code_id=5) + T3P5 (code_id=3) + T3 (code_id=2)
//         for BOTH M=1 GEMV and M=35 exact int8xint8 simdgroup_half8x8 -> float8x8 AMX GEMM
//       * RMSNorm, fused RMSNorm+affine, fused add+RMSNorm, fused gated_residual+RMSNorm+affine,
//         ELR seam_entry, state_update_exit, relu2, argmax
//       * GDP multi-token (conv1d_silu -> qk_norm -> scalars -> scan -> gated_rmsnorm)
//         AND fused M=1 B-slot (k_dory2_gdp_step_m1_fused) vs exact CPU FP32 reference
//       * NoPE GQA (24Q:8KV, hd=128): FP16 KV append, simdgroup_half8x8 FA2 prefill (T=37),
//         zero-barrier split-KV decode fast, and batched B-slot decode vs exact CPU FP32 reference

#include "kps/keel/dory2_metal_engine.hpp"
#include "kps/serve/dory2_batch_scheduler.hpp"
#include "kps/serve/dory2_mm_server.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <random>
#include <sstream>
#include <string>
#include <vector>

static_assert(kps::serve::dory2_mm::Dory2EngineConcept<kps::keel::dory2::Dory2MetalEngine>,
              "Dory2MetalEngine must satisfy Dory2EngineConcept");
static_assert(kps::serve::dory2::HasDory2Snapshots<kps::keel::dory2::Dory2MetalEngine>,
              "Dory2MetalEngine must satisfy HasDory2Snapshots");
static_assert(
    requires(kps::keel::dory2::Dory2MetalEngine& e, int32_t s, int32_t d, std::string& err) {
      { e.clone_slot_prefix(s, d, err) } -> std::convertible_to<bool>;
    },
    "Dory2MetalEngine must expose clone_slot_prefix(src_slot, dst_slot, err)");

namespace {

using namespace kps::keel::catalyst_metal;
using namespace kps::keel::dory2;

struct MetalPtr {
  uint64_t va = 0;
};

uint16_t f32_to_bf16(float f) {
  return f32_to_bf16_rne_host(f);
}

float bf16_to_f32(uint16_t b) {
  return bf16_bits_to_f32(b);
}

uint16_t f32_to_f16(float f) {
  uint32_t x = 0;
  std::memcpy(&x, &f, 4);
  const uint32_t sign = (x >> 16u) & 0x8000u;
  const int32_t exp = static_cast<int32_t>((x >> 23u) & 0xFFu) - 127 + 15;
  uint32_t mant = x & 0x7FFFFFu;
  if (exp <= 0) {
    if (exp < -10) return static_cast<uint16_t>(sign);
    mant |= 0x800000u;
    const uint32_t shift = static_cast<uint32_t>(14 - exp);
    uint32_t half_m = mant >> shift;
    if ((mant >> (shift - 1u)) & 1u) half_m += 1u;
    return static_cast<uint16_t>(sign | half_m);
  }
  if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
  uint32_t half_m = mant >> 13u;
  if (mant & 0x1000u) half_m += 1u;
  return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10u) | half_m);
}

float f16_to_f32(uint16_t h) {
  return fp16_bits_to_f32_host(h);
}

float silu_cpu(float x) {
  return x / (1.0f + std::exp(-x));
}

float sigmoid_cpu(float x) {
  return 1.0f / (1.0f + std::exp(-x));
}

float softplus_cpu(float x) {
  return (x > 20.0f) ? x : std::log(1.0f + std::exp(x));
}

double max_abs_diff(const float* a, const float* b, size_t n) {
  double mx = 0.0;
  for (size_t i = 0; i < n; ++i) {
    if (!std::isfinite(a[i]) || !std::isfinite(b[i])) return 1e30;
    mx = std::max(mx, std::abs(static_cast<double>(a[i]) - static_cast<double>(b[i])));
  }
  return mx;
}

void fwht128_cpu(float* v) {
  for (int len = 1; len < 128; len <<= 1) {
    for (int i = 0; i < 128; i += (len << 1)) {
      for (int j = 0; j < len; ++j) {
        const float a = v[i + j];
        const float b = v[i + j + len];
        v[i + j] = a + b;
        v[i + j + len] = a - b;
      }
    }
  }
  const float inv = 1.0f / std::sqrt(128.0f);
  for (int i = 0; i < 128; ++i) v[i] *= inv;
}

uint32_t ring_u32_cpu(const uint32_t* tw, uint32_t W, uint32_t total_bits, uint32_t sb) {
  const uint32_t w0 = sb >> 5u;
  const uint32_t bo = sb & 31u;
  const uint32_t w1 = (bo == 0u) ? w0 : ((w0 + 1u == W) ? 0u : (w0 + 1u));
  const uint32_t m = (bo == 0u) ? 0u : 0xFFFFFFFFu;
  (void)total_bits;
  return (tw[w0] << bo) | ((tw[w1] >> ((32u - bo) & 31u)) & m);
}

void decode_fitq2_tile_cpu(const uint32_t* tw, uint32_t cid, int8_t out_16x16[16][16]) {
  static constexpr uint32_t kSyAv[4] = {0x229C08B7u, 0x1721C301u, 0x1CBE79B1u, 0xEF93FDEDu};
  static constexpr uint32_t kSplit[4] = {0xA4B0A0D3u, 0x56A38BFBu, 0x67BC822Du, 0xED744423u};
  for (uint32_t r = 0u; r < 16u; ++r) {
    uint32_t words[4] = {0, 0, 0, 0};
    if (cid == 0u || cid == 1u || cid == 2u) {
      const uint32_t k_s = (cid == 0u) ? 8u : (cid == 1u) ? 10u : 12u;
      const uint32_t W = (cid == 0u) ? 16u : (cid == 1u) ? 20u : 24u;
      const uint32_t tot = 64u * k_s;
      for (uint32_t q = 0u; q < 4u; ++q) {
        const uint32_t eb = (r * 4u + q + 1u) * k_s;
        const uint32_t sb = (eb >= 32u) ? (eb - 32u) : (eb + (tot - 32u));
        const uint32_t st = ring_u32_cpu(tw, W, tot, sb);
        const uint32_t rv = st * kSyAv[q];
        words[q] = ((rv & 0x87878787u) * 0x11u + rv) ^ 0x80808080u;
      }
    } else {
      const uint32_t k_s = 6u;
      const uint32_t W = 12u;
      const uint32_t tot = 64u * 6u;
      uint32_t c[4];
      for (uint32_t q = 0u; q < 4u; ++q) {
        const uint32_t eb = (r * 4u + q + 1u) * k_s;
        const uint32_t sb = (eb >= 24u) ? (eb - 24u) : (eb + (tot - 24u));
        const uint32_t xc = ring_u32_cpu(tw, W, tot, sb) >> 8u;
        const uint32_t av = xc * kSplit[q];
        c[q] = (av & 0x0F0F0F0Fu) + ((av >> 4u) & 0x0F0F0F0Fu);
      }
      if (cid == 4u) {
        for (uint32_t q = 0u; q < 4u; ++q) words[q] = (c[q] + 0x71717171u) ^ 0x80808080u;
      } else if (cid == 3u) {
        const uint32_t fw = tw[12u + r];
        for (uint32_t q = 0u; q < 4u; ++q) {
          const uint32_t fq = ((fw >> (q * 2u)) & 0x03030303u) << 2u;
          words[q] = ((c[q] + fq) + 0x6B6B6B6Bu) ^ 0x80808080u;
        }
      } else {
        const uint32_t fw0 = tw[12u + r * 2u + 0u];
        const uint32_t fw1 = tw[12u + r * 2u + 1u];
        const uint32_t f[4] = {
            (fw0 & 0x0F0F0F0Fu) << 2u,
            ((fw0 >> 4u) & 0x0F0F0F0Fu) << 2u,
            (fw1 & 0x0F0F0F0Fu) << 2u,
            ((fw1 >> 4u) & 0x0F0F0F0Fu) << 2u,
        };
        for (uint32_t q = 0u; q < 4u; ++q) {
          words[q] = ((c[q] + f[q]) + 0x53535353u) ^ 0x80808080u;
        }
      }
    }
    for (uint32_t q = 0u; q < 4u; ++q) {
      for (uint32_t b = 0u; b < 4u; ++b) {
        out_16x16[r][q * 4u + b] = static_cast<int8_t>((words[q] >> (b * 8u)) & 0xFFu);
      }
    }
  }
}

struct TestCtx {
  MetalDevice dev;
  MetalModule mod;
  std::vector<MetalUmaAlloc> allocs;

  ~TestCtx() {
    for (auto& a : allocs) dev.free_shared(a);
    mod.unload();
    dev.shutdown();
  }

  MetalUmaAlloc alloc(size_t bytes) {
    MetalUmaAlloc a{};
    std::string err;
    if (!dev.alloc_shared(std::max<size_t>(bytes, 256u), a, err)) {
      std::cerr << "alloc failed: " << err << "\n";
      std::exit(1);
    }
    std::memset(a.host_ptr, 0, a.size);
    allocs.push_back(a);
    return a;
  }

  const MetalKernelInfo* kern(const char* name) {
    const MetalKernelInfo* k = nullptr;
    std::string err;
    if (!mod.resolve(name, k, err)) {
      std::cerr << "missing kernel " << name << ": " << err << "\n";
      std::exit(1);
    }
    return k;
  }
};

#define CHECK_TOL(label, err_val, tol)                                                       \
  do {                                                                                       \
    std::printf("  [%-40s] max_abs=%.3e (tol=%.1e) %s\n", (label), (err_val), (tol),        \
                ((err_val) <= (tol)) ? "PASS" : "FAIL");                                     \
    if ((err_val) > (tol)) {                                                                 \
      std::cerr << "FAILED: " << (label) << " err=" << (err_val) << " > " << (tol) << "\n"; \
      return 1;                                                                              \
    }                                                                                        \
  } while (0)

}  // namespace

int main(int argc, char** argv) {
  bool run_profile = false;
  bool bench_only = false;
  for (int i = 1; i < argc; ++i) {
    if (std::string(argv[i]) == "--profile") run_profile = true;
    if (std::string(argv[i]) == "--bench-only") { run_profile = true; bench_only = true; }
  }
  TestCtx ctx;
  std::string err;
  if (!ctx.dev.init(0, err)) {
    std::cerr << "MetalDevice init failed: " << err << "\n";
    return 1;
  }
  const std::string src_path = Dory2MetalEngine::find_default_metal_src();
  if (src_path.empty()) {
    std::cerr << "Could not locate metal_dory2.metal\n";
    return 1;
  }
  std::ifstream ifs(src_path, std::ios::binary);
  std::ostringstream oss;
  oss << ifs.rdbuf();
  if (!ctx.mod.load_from_source(ctx.dev, oss.str(), "metal_dory2.metal", err)) {
    std::cerr << "MetalModule compile failed: " << err << "\n";
    return 1;
  }
  std::printf("DORY2_METAL_TEST device=\"%s\" arch=%s kernels=%zu src=%s\n",
              ctx.dev.device_name().c_str(), ctx.dev.arch_name().c_str(),
              ctx.mod.kernel_count(), src_path.c_str());

  // Verify all 47 kernel entry points exist.
  const char* kAllKernels[] = {
      "k_dory2_copy_f32", "k_dory2_zero_f32", "k_dory2_f32_to_bf16", "k_dory2_gather_rows_f32",
      "k_dory2_gemv_bf16", "k_dory2_gemm_bf16",
      "k_dory2_quant_x_q8_1", "k_dory2_gemv_q8_0_soa", "k_dory2_gemv_q8_0_soa_multi", "k_dory2_gemm_q8_0",
      "k_dory2_fitq2_prep_x", "k_dory2_gemv_fitq2_t5p5", "k_dory2_gemv_fitq2_t5p5_multi",
      "k_dory2_gemm_fitq2_t5p5_m8_amx", "k_dory2_gemv_fitq2_gen",
      "k_dory2_gemm_fitq2_t5p5", "k_dory2_gemm_fitq2_t5p5_m32", "k_dory2_gemm_fitq2_gen",
      "k_dory2_unpack_t5p5_i8", "k_dory2_gemv_i8", "k_dory2_gemm_i8_amx", "k_dory2_gemm_i8_amx_m32",
      "k_dory2_lm_head_exact_slice_bf16", "k_dory2_lm_head_gather_bf16",
      "k_dory2_lm_head_gather_bf16_packed", "k_dory2_lm_head_exact_slice_q8_0",
      "k_dory2_lm_head_gather_q8_0", "k_dory2_lm_head_gather_q8_0_packed",
      "k_dory2_rmsnorm", "k_dory2_affine_mod", "k_dory2_rmsnorm_affine_mod",
      "k_dory2_add_rmsnorm", "k_dory2_gated_residual_rmsnorm_affine",
      "k_dory2_adapter_scale", "k_dory2_adapter_scale_up_bf16",
      "k_dory2_gated_residual", "k_dory2_add", "k_dory2_relu2",
      "k_dory2_gdp_conv1d_silu", "k_dory2_gdp_conv1d_silu_packed",
      "k_dory2_gdp_qk_norm", "k_dory2_gdp_scalars",
      "k_dory2_gdp_scan", "k_dory2_gdp_scan_packed",
      "k_dory2_gdp_gated_rmsnorm", "k_dory2_gdp_step_m1_fused",
      "k_dory2_kv_append_fp16", "k_dory2_kv_append_fp16_batched", "k_dory2_kv_append_fp16_packed",
      "k_dory2_gqa_attn", "k_dory2_gqa_decode_fast", "k_dory2_gqa_prefill_fa2",
      "k_dory2_gqa_attn_batched", "k_dory2_gqa_decode_packed", "k_dory2_gqa_prefill_fa2_packed", "k_dory2_seam_entry", "k_dory2_state_update_exit",
      "k_dory2_argmax", "k_dory2_gram_diag", "k_dory2_gram_block128",
  };
  for (const char* kn : kAllKernels) (void)ctx.kern(kn);

  std::mt19937 rng(20261231u);
  std::uniform_real_distribution<float> dist(-0.5f, 0.5f);

  if (!bench_only) {

  // -------------------------------------------------------------------------
  // Test 1: BF16 GEMV (M=1) & simdgroup_float8x8 GEMM (M=37) + bias + add_mode
  // -------------------------------------------------------------------------
  {
    const uint32_t M = 37, N = 136, K = 256;
    auto bW = ctx.alloc(N * K * sizeof(uint16_t));
    auto bX = ctx.alloc(M * K * sizeof(float));
    auto bB = ctx.alloc(N * sizeof(float));
    auto bY1 = ctx.alloc(N * sizeof(float));
    auto bYm = ctx.alloc(M * N * sizeof(float));
    auto* W = reinterpret_cast<uint16_t*>(bW.host_ptr);
    auto* X = reinterpret_cast<float*>(bX.host_ptr);
    auto* B = reinterpret_cast<float*>(bB.host_ptr);
    auto* Y1 = reinterpret_cast<float*>(bY1.host_ptr);
    auto* Ym = reinterpret_cast<float*>(bYm.host_ptr);
    for (size_t i = 0; i < N * K; ++i) W[i] = f32_to_bf16(dist(rng));
    for (size_t i = 0; i < M * K; ++i) X[i] = dist(rng);
    for (size_t i = 0; i < N; ++i) B[i] = dist(rng);
    for (size_t i = 0; i < M * N; ++i) Ym[i] = dist(rng);
    std::vector<float> ref_m(Ym, Ym + M * N);
    for (uint32_t m = 0; m < M; ++m) {
      for (uint32_t n = 0; n < N; ++n) {
        double acc = B[n];
        for (uint32_t k = 0; k < K; ++k) {
          acc += static_cast<double>(bf16_to_f32(W[n * K + k])) * static_cast<double>(X[m * K + k]);
        }
        ref_m[m * N + n] += static_cast<float>(acc);
      }
    }
    std::vector<float> ref_1(N);
    for (uint32_t n = 0; n < N; ++n) {
      double acc = B[n];
      for (uint32_t k = 0; k < K; ++k) {
        acc += static_cast<double>(bf16_to_f32(W[n * K + k])) * static_cast<double>(X[k]);
      }
      ref_1[n] = static_cast<float>(acc);
    }

    MetalBurstBuilder b(ctx.dev);
    if (!b.push_args(*ctx.kern("k_dory2_gemv_bf16"), (N + 7u) / 8u, 1u, 1u, 128u, 1u, 1u, true, err,
                     MetalPtr{bW.gpu_addr}, MetalPtr{bX.gpu_addr}, MetalPtr{bB.gpu_addr},
                     MetalPtr{bY1.gpu_addr}, N, K, 1u, 0u, 0u, 0u) ||
        !b.push_args(*ctx.kern("k_dory2_gemm_bf16"), (N + 63u) / 64u, (M + 63u) / 64u, 1u, 256u, 1u, 1u, true, err,
                     MetalPtr{bW.gpu_addr}, MetalPtr{bX.gpu_addr}, MetalPtr{bB.gpu_addr},
                     MetalPtr{bYm.gpu_addr}, M, N, K, 0u, 0u, 1u) ||
        !b.submit_and_wait(err)) {
      std::cerr << "BF16 test failed: " << err << "\n";
      return 1;
    }
    CHECK_TOL("BF16 GEMV (M=1)", max_abs_diff(Y1, ref_1.data(), N), 1e-4);
    CHECK_TOL("BF16 AMX GEMM (M=37, add=1)", max_abs_diff(Ym, ref_m.data(), M * N), 1e-3);
  }

  // -------------------------------------------------------------------------
  // Test 2: Q8_0 SOA quant_x_q8_1 + GEMV (M=1) + AMX GEMM (M=41) + packed gather
  // -------------------------------------------------------------------------
  {
    const uint32_t M = 41, N = 136, K = 256;
    const uint32_t nblk = K / 32u;
    auto bWqs = ctx.alloc(N * K);
    auto bWd = ctx.alloc(N * nblk * sizeof(uint16_t));
    auto bX = ctx.alloc(M * K * sizeof(float));
    auto bXqs = ctx.alloc(M * K);
    auto bXd = ctx.alloc(M * nblk * sizeof(float));
    auto bY1 = ctx.alloc(N * sizeof(float));
    auto bYm = ctx.alloc(M * N * sizeof(float));
    auto bOptIds = ctx.alloc(8 * sizeof(int32_t));
    auto bOptRows = ctx.alloc(8 * sizeof(int32_t));
    auto bOptOut = ctx.alloc(8 * sizeof(float));

    auto* Wqs = reinterpret_cast<int8_t*>(bWqs.host_ptr);
    auto* Wd = reinterpret_cast<uint16_t*>(bWd.host_ptr);
    auto* X = reinterpret_cast<float*>(bX.host_ptr);
    for (size_t i = 0; i < N * K; ++i) Wqs[i] = static_cast<int8_t>((rng() % 251) - 125);
    for (size_t i = 0; i < N * nblk; ++i) Wd[i] = f32_to_f16(0.01f + std::abs(dist(rng)) * 0.05f);
    for (size_t i = 0; i < M * K; ++i) X[i] = dist(rng);

    auto* oids = reinterpret_cast<int32_t*>(bOptIds.host_ptr);
    auto* orows = reinterpret_cast<int32_t*>(bOptRows.host_ptr);
    for (int i = 0; i < 8; ++i) {
      oids[i] = (i * 17) % static_cast<int>(N);
      orows[i] = (i * 5) % static_cast<int>(M);
    }

    MetalBurstBuilder b(ctx.dev);
    if (!b.push_args(*ctx.kern("k_dory2_quant_x_q8_1"), ((K >> 5u) + 7u) / 8u, M, 1u, 256u, 1u, 1u, true, err,
                     MetalPtr{bX.gpu_addr}, MetalPtr{bXqs.gpu_addr}, MetalPtr{bXd.gpu_addr}, M, K) ||
        !b.push_args(*ctx.kern("k_dory2_gemv_q8_0_soa"), (N + 7u) / 8u, 1u, 1u, 128u, 1u, 1u, true, err,
                     MetalPtr{bWqs.gpu_addr}, MetalPtr{bWd.gpu_addr},
                     MetalPtr{bXqs.gpu_addr}, MetalPtr{bXd.gpu_addr}, MetalPtr{0},
                     MetalPtr{bY1.gpu_addr}, N, K, 1u, 0u, 0u, 0u) ||
        !b.push_args(*ctx.kern("k_dory2_gemm_q8_0"), (N + 63u) / 64u, (M + 63u) / 64u, 1u, 256u, 1u, 1u, true, err,
                     MetalPtr{bWqs.gpu_addr}, MetalPtr{bWd.gpu_addr},
                     MetalPtr{bXqs.gpu_addr}, MetalPtr{bXd.gpu_addr}, MetalPtr{0},
                     MetalPtr{bYm.gpu_addr}, M, N, K, 0u, 0u, 0u) ||
        !b.push_args(*ctx.kern("k_dory2_lm_head_gather_q8_0_packed"), 2u, 1u, 1u, 128u, 1u, 1u, true, err,
                     MetalPtr{bWqs.gpu_addr}, MetalPtr{bWd.gpu_addr},
                     MetalPtr{bOptIds.gpu_addr}, MetalPtr{bOptRows.gpu_addr},
                     MetalPtr{bXqs.gpu_addr}, MetalPtr{bXd.gpu_addr},
                     MetalPtr{bOptOut.gpu_addr}, 8u, K, N) ||
        !b.submit_and_wait(err)) {
      std::cerr << "Q8_0 test failed: " << err << "\n";
      return 1;
    }

    // Exact CPU reference using quantized x_q8/x_d (plus verify quantizer against raw X).
    std::vector<float> ref(M * N, 0.0f);
    for (uint32_t m = 0; m < M; ++m) {
      for (uint32_t n = 0; n < N; ++n) {
        double acc = 0.0;
        for (uint32_t blk = 0; blk < nblk; ++blk) {
          float amax = 0.0f;
          for (uint32_t j = 0; j < 32u; ++j) amax = std::max(amax, std::abs(X[m * K + blk * 32u + j]));
          const float xd = amax / 127.0f;
          const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
          const float wd = f16_to_f32(Wd[n * nblk + blk]);
          int32_t dp = 0;
          for (uint32_t j = 0; j < 32u; ++j) {
            const int32_t xq = std::clamp(static_cast<int32_t>(std::nearbyint(X[m * K + blk * 32u + j] * inv)), -127, 127);
            dp += xq * static_cast<int32_t>(Wqs[n * K + blk * 32u + j]);
          }
          acc += static_cast<double>(wd * xd) * static_cast<double>(dp);
        }
        ref[m * N + n] = static_cast<float>(acc);
      }
    }
    std::vector<float> ref_opt(8);
    for (int i = 0; i < 8; ++i) ref_opt[i] = ref[static_cast<size_t>(orows[i]) * N + static_cast<size_t>(oids[i])];

    CHECK_TOL("Q8_0 SOA GEMV (M=1)", max_abs_diff(reinterpret_cast<float*>(bY1.host_ptr), ref.data(), N), 1e-4);
    CHECK_TOL("Q8_0 SOA AMX GEMM (M=41)", max_abs_diff(reinterpret_cast<float*>(bYm.host_ptr), ref.data(), M * N), 1e-3);
    if (!b.push_args(*ctx.kern("k_dory2_gemv_q8_0_soa_multi"), (N + 7u) / 8u, (M + 3u) / 4u, 1u, 128u, 1u, 1u, true, err,
                     MetalPtr{bWqs.gpu_addr}, MetalPtr{bWd.gpu_addr},
                     MetalPtr{bXqs.gpu_addr}, MetalPtr{bXd.gpu_addr}, MetalPtr{0},
                     MetalPtr{bYm.gpu_addr}, N, K, M, 0u, 0u, 0u) ||
        !b.submit_and_wait(err)) {
      std::cerr << "Q8_0 multi test failed: " << err << "\n";
      return 1;
    }
    CHECK_TOL("Q8_0 SOA MULTI (M=41)", max_abs_diff(reinterpret_cast<float*>(bYm.host_ptr), ref.data(), M * N), 1e-4);
    CHECK_TOL("Q8_0 Packed LM Head Gather", max_abs_diff(reinterpret_cast<float*>(bOptOut.host_ptr), ref_opt.data(), 8), 1e-4);
  }

  // -------------------------------------------------------------------------
  // Test 3: FITQ2 (T5P5=5, T3P5=3, T3=2) + SUH Hadamard-128: M=1 GEMV & M=35 AMX GEMM
  // -------------------------------------------------------------------------
  for (uint32_t cid : {5u, 3u, 2u}) {
    const uint32_t M = 35, N = 128, K = 256;
    const uint32_t tw_u32 = kps::keel::muse_fitq2::expected_tile_words(static_cast<uint8_t>(cid));
    const uint32_t tr = N / 16u, tc = K / 16u, n_ksup = K / 128u;
    const float centre = (cid == 5u) ? 45.0f : (cid == 3u) ? 21.0f : (32347.0f / 256.0f);
    const float k_bias = (cid == 3u || cid == 4u || cid == 5u) ? 0.0f : (128.0f - centre);

    auto bTiles = ctx.alloc(tr * tc * tw_u32 * sizeof(uint32_t));
    auto bSeff = ctx.alloc(N * sizeof(float));
    auto bSuh = ctx.alloc(K / 8u);
    auto bX = ctx.alloc(M * K * sizeof(float));
    auto bXq8 = ctx.alloc(M * K);
    auto bXds = ctx.alloc(M * n_ksup * 2u * sizeof(float));
    auto bY1 = ctx.alloc(N * sizeof(float));
    auto bYm = ctx.alloc(M * N * sizeof(float));

    auto* tiles = reinterpret_cast<uint32_t*>(bTiles.host_ptr);
    auto* seff = reinterpret_cast<float*>(bSeff.host_ptr);
    auto* suh = reinterpret_cast<uint8_t*>(bSuh.host_ptr);
    auto* X = reinterpret_cast<float*>(bX.host_ptr);
    for (size_t i = 0; i < tr * tc * tw_u32; ++i) tiles[i] = rng();
    for (uint32_t n = 0; n < N; ++n) seff[n] = 0.005f + std::abs(dist(rng)) * 0.02f;
    for (uint32_t i = 0; i < K / 8u; ++i) suh[i] = static_cast<uint8_t>(rng() & 0xFFu);
    for (size_t i = 0; i < M * K; ++i) X[i] = dist(rng);

    // Exact CPU reference: SUH + FWHT128 + int8 quant + decode tiles + matmul!
    std::vector<int8_t> xq_ref(M * K);
    std::vector<float> xd_ref(M * n_ksup), xys_ref(M * n_ksup);
    for (uint32_t m = 0; m < M; ++m) {
      for (uint32_t ks = 0; ks < n_ksup; ++ks) {
        float v[128];
        for (uint32_t j = 0; j < 128u; ++j) {
          const uint32_t c = ks * 128u + j;
          const float sgn = ((suh[c >> 3u] >> (c & 7u)) & 1u) ? -1.0f : 1.0f;
          v[j] = X[m * K + c] * sgn;
        }
        fwht128_cpu(v);
        float amax = 0.0f;
        for (float f : v) amax = std::max(amax, std::abs(f));
        const float d = amax / 127.0f;
        const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        int32_t qsum = 0;
        for (uint32_t j = 0; j < 128u; ++j) {
          const int32_t q = std::clamp(static_cast<int32_t>(std::nearbyint(v[j] * inv)), -127, 127);
          xq_ref[m * K + ks * 128u + j] = static_cast<int8_t>(q);
          qsum += q;
        }
        xd_ref[m * n_ksup + ks] = d;
        xys_ref[m * n_ksup + ks] = d * static_cast<float>(qsum);
      }
    }
    std::vector<int8_t> W_dec(N * K);
    for (uint32_t r = 0; r < tr; ++r) {
      for (uint32_t c = 0; c < tc; ++c) {
        int8_t blk[16][16];
        decode_fitq2_tile_cpu(tiles + (r * tc + c) * tw_u32, cid, blk);
        for (uint32_t rr = 0; rr < 16u; ++rr) {
          for (uint32_t cc = 0; cc < 16u; ++cc) {
            W_dec[(r * 16u + rr) * K + (c * 16u + cc)] = blk[rr][cc];
          }
        }
      }
    }
    std::vector<float> ref(M * N, 0.0f);
    for (uint32_t m = 0; m < M; ++m) {
      for (uint32_t n = 0; n < N; ++n) {
        double acc = 0.0;
        for (uint32_t ks = 0; ks < n_ksup; ++ks) {
          int32_t isum = 0;
          for (uint32_t j = 0; j < 128u; ++j) {
            isum += static_cast<int32_t>(W_dec[n * K + ks * 128u + j]) *
                    static_cast<int32_t>(xq_ref[m * K + ks * 128u + j]);
          }
          acc += static_cast<double>(xd_ref[m * n_ksup + ks]) * static_cast<double>(isum);
          acc += static_cast<double>(k_bias) * static_cast<double>(xys_ref[m * n_ksup + ks]);
        }
        ref[m * N + n] = static_cast<float>(acc * static_cast<double>(seff[n]));
      }
    }

    MetalBurstBuilder b(ctx.dev);
    if (!b.push_args(*ctx.kern("k_dory2_fitq2_prep_x"), ((K >> 7u) + 7u) / 8u, M, 1u, 256u, 1u, 1u, true, err,
                     MetalPtr{bX.gpu_addr}, MetalPtr{bSuh.gpu_addr},
                     MetalPtr{bXq8.gpu_addr}, MetalPtr{bXds.gpu_addr}, M, K, K)) {
      std::cerr << "FITQ2 prep_x failed: " << err << "\n";
      return 1;
    }
    if (cid == 5u) {
      if (!b.push_args(*ctx.kern("k_dory2_gemv_fitq2_t5p5"), ((N >> 4u) + 1u) / 2u, 1u, 1u, 128u, 1u, 1u, true, err,
                       MetalPtr{bTiles.gpu_addr}, MetalPtr{bSeff.gpu_addr},
                       MetalPtr{bXq8.gpu_addr}, MetalPtr{bXds.gpu_addr}, MetalPtr{0},
                       MetalPtr{bY1.gpu_addr}, N, K, 1u, 0u, 0u, 0u) ||
          !b.push_args(*ctx.kern("k_dory2_gemm_fitq2_t5p5"), (N + 63u) / 64u, (M + 63u) / 64u, 1u, 256u, 1u, 1u, true, err,
                       MetalPtr{bTiles.gpu_addr}, MetalPtr{bSeff.gpu_addr},
                       MetalPtr{bXq8.gpu_addr}, MetalPtr{bXds.gpu_addr}, MetalPtr{0},
                       MetalPtr{bYm.gpu_addr}, N, K, M, 0u, 0u, 0u)) {
        std::cerr << "FITQ2 t5p5 failed: " << err << "\n";
        return 1;
      }
      if (!b.submit_and_wait(err)) {
        std::cerr << "FITQ2 t5p5 submit failed: " << err << "\n";
        return 1;
      }
      CHECK_TOL("FITQ2 T5P5 AMX GEMM64 (M=35)",
                max_abs_diff(reinterpret_cast<float*>(bYm.host_ptr), ref.data(), M * N), 1e-3);
      if (!b.push_args(*ctx.kern("k_dory2_gemm_fitq2_t5p5_m32"), (N + 63u) / 64u, (M + 31u) / 32u, 1u, 128u, 1u, 1u, true, err,
                       MetalPtr{bTiles.gpu_addr}, MetalPtr{bSeff.gpu_addr},
                       MetalPtr{bXq8.gpu_addr}, MetalPtr{bXds.gpu_addr}, MetalPtr{0},
                       MetalPtr{bYm.gpu_addr}, N, K, M, 0u, 0u, 0u)) {
        std::cerr << "FITQ2 t5p5_m32 failed: " << err << "\n";
        return 1;
      }
      if (!b.submit_and_wait(err)) {
        std::cerr << "FITQ2 t5p5_m32 submit failed: " << err << "\n";
        return 1;
      }
      CHECK_TOL("FITQ2 T5P5 AMX GEMM32 (M=35)",
                max_abs_diff(reinterpret_cast<float*>(bYm.host_ptr), ref.data(), M * N), 1e-3);
      if (!b.push_args(*ctx.kern("k_dory2_gemm_fitq2_t5p5_m8_amx"), ((N >> 4u) + 1u) / 2u, (M + 7u) / 8u, 1u, 128u, 1u, 1u, true, err,
                       MetalPtr{bTiles.gpu_addr}, MetalPtr{bSeff.gpu_addr},
                       MetalPtr{bXq8.gpu_addr}, MetalPtr{bXds.gpu_addr}, MetalPtr{0},
                       MetalPtr{bYm.gpu_addr}, N, K, M, 0u, 0u, 0u) ||
          !b.submit_and_wait(err)) {
        std::cerr << "FITQ2 t5p5_m8_amx failed: " << err << "\n";
        return 1;
      }
      CHECK_TOL("FITQ2 T5P5 AMX GEMM8 (M=35)",
                max_abs_diff(reinterpret_cast<float*>(bYm.host_ptr), ref.data(), M * N), 1e-4);
      if (!b.push_args(*ctx.kern("k_dory2_gemv_fitq2_t5p5_multi"), ((N >> 4u) + 1u) / 2u, (M + 3u) / 4u, 1u, 128u, 1u, 1u, true, err,
                       MetalPtr{bTiles.gpu_addr}, MetalPtr{bSeff.gpu_addr},
                       MetalPtr{bXq8.gpu_addr}, MetalPtr{bXds.gpu_addr}, MetalPtr{0},
                       MetalPtr{bYm.gpu_addr}, N, K, M, 0u, 0u, 0u) ||
          !b.submit_and_wait(err)) {
        std::cerr << "FITQ2 t5p5_multi failed: " << err << "\n";
        return 1;
      }
      CHECK_TOL("FITQ2 T5P5 MULTI (M=35)",
                max_abs_diff(reinterpret_cast<float*>(bYm.host_ptr), ref.data(), M * N), 1e-4);

      // Wave C: verify k_dory2_unpack_t5p5_i8 + k_dory2_gemv_i8 + k_dory2_gemm_i8_amx + _m32!
      auto bWi8 = ctx.alloc(N * K);
      auto bYi8_1 = ctx.alloc(N * sizeof(float));
      auto bYi8_m = ctx.alloc(M * N * sizeof(float));
      auto bYi8_m32 = ctx.alloc(M * N * sizeof(float));
      if (!b.push_args(*ctx.kern("k_dory2_unpack_t5p5_i8"), ((K >> 4u) + 15u) / 16u, N >> 4u, 1u, 256u, 1u, 1u, true, err,
                       MetalPtr{bTiles.gpu_addr}, MetalPtr{bWi8.gpu_addr}, N, K) ||
          !b.push_args(*ctx.kern("k_dory2_gemv_i8"), (N + 7u) / 8u, 1u, 1u, 128u, 1u, 1u, true, err,
                       MetalPtr{bWi8.gpu_addr}, MetalPtr{bSeff.gpu_addr},
                       MetalPtr{bXq8.gpu_addr}, MetalPtr{bXds.gpu_addr}, MetalPtr{0},
                       MetalPtr{bYi8_1.gpu_addr}, N, K, 1u, 0u, 0u, 0u) ||
          !b.push_args(*ctx.kern("k_dory2_gemm_i8_amx"), (N + 63u) / 64u, (M + 63u) / 64u, 1u, 256u, 1u, 1u, true, err,
                       MetalPtr{bWi8.gpu_addr}, MetalPtr{bSeff.gpu_addr},
                       MetalPtr{bXq8.gpu_addr}, MetalPtr{bXds.gpu_addr}, MetalPtr{0},
                       MetalPtr{bYi8_m.gpu_addr}, N, K, M, 0u, 0u, 0u) ||
          !b.push_args(*ctx.kern("k_dory2_gemm_i8_amx_m32"), (N + 63u) / 64u, (M + 31u) / 32u, 1u, 128u, 1u, 1u, true, err,
                       MetalPtr{bWi8.gpu_addr}, MetalPtr{bSeff.gpu_addr},
                       MetalPtr{bXq8.gpu_addr}, MetalPtr{bXds.gpu_addr}, MetalPtr{0},
                       MetalPtr{bYi8_m32.gpu_addr}, N, K, M, 0u, 0u, 0u) ||
          !b.submit_and_wait(err)) {
        std::cerr << "Wave C INT8 unpack+AMX test failed: " << err << "\n";
        return 1;
      }
      const bool unpack_bit_exact = (std::memcmp(bWi8.host_ptr, W_dec.data(), N * K) == 0);
      std::printf("  [%-40s] bit_exact=%s %s\n", "T5P5 -> INT8 Unpack (128x256)",
                  unpack_bit_exact ? "true" : "false", unpack_bit_exact ? "PASS" : "FAIL");
      if (!unpack_bit_exact) return 1;
      CHECK_TOL("INT8 Unpacked GEMV (M=1)",
                max_abs_diff(reinterpret_cast<float*>(bYi8_1.host_ptr), ref.data(), N), 1e-4);
      CHECK_TOL("INT8 Unpacked AMX GEMM64 (M=35)",
                max_abs_diff(reinterpret_cast<float*>(bYi8_m.host_ptr), ref.data(), M * N), 1e-3);
      CHECK_TOL("INT8 Unpacked AMX GEMM32 (M=35)",
                max_abs_diff(reinterpret_cast<float*>(bYi8_m32.host_ptr), ref.data(), M * N), 1e-3);
    } else {
      if (!b.push_args(*ctx.kern("k_dory2_gemv_fitq2_gen"), N >> 4u, 1u, 1u, 128u, 1u, 1u, true, err,
                       MetalPtr{bTiles.gpu_addr}, MetalPtr{bSeff.gpu_addr},
                       MetalPtr{bXq8.gpu_addr}, MetalPtr{bXds.gpu_addr}, MetalPtr{0},
                       MetalPtr{bY1.gpu_addr}, N, K, 1u, 0u, 0u, cid, centre, 0u) ||
          !b.push_args(*ctx.kern("k_dory2_gemm_fitq2_gen"), (N + 63u) / 64u, (M + 63u) / 64u, 1u, 256u, 1u, 1u, true, err,
                       MetalPtr{bTiles.gpu_addr}, MetalPtr{bSeff.gpu_addr},
                       MetalPtr{bXq8.gpu_addr}, MetalPtr{bXds.gpu_addr}, MetalPtr{0},
                       MetalPtr{bYm.gpu_addr}, N, K, M, 0u, 0u, cid, centre, 0u)) {
        std::cerr << "FITQ2 gen failed: " << err << "\n";
        return 1;
      }
    }
    if (!b.submit_and_wait(err)) {
      std::cerr << "FITQ2 submit failed: " << err << "\n";
      return 1;
    }
    const std::string tag = (cid == 5u) ? "T5P5" : (cid == 3u) ? "T3P5" : "T3";
    CHECK_TOL(("FITQ2 " + tag + " GEMV (M=1)").c_str(),
              max_abs_diff(reinterpret_cast<float*>(bY1.host_ptr), ref.data(), N), 1e-4);
    CHECK_TOL(("FITQ2 " + tag + " AMX GEMM (M=35)").c_str(),
              max_abs_diff(reinterpret_cast<float*>(bYm.host_ptr), ref.data(), M * N), 1e-3);
  }

  // -------------------------------------------------------------------------
  // Test 4: RMSNorm, Fused Residual+RMSNorm+Affine, Seam, State Update, Argmax
  // -------------------------------------------------------------------------
  {
    const uint32_t M = 4, D = 3072;
    const float eps = 1e-5f;
    auto bX = ctx.alloc(M * D * sizeof(float));
    auto bY = ctx.alloc(M * D * sizeof(float));
    auto bW = ctx.alloc(D * sizeof(float));
    auto bG = ctx.alloc(D * sizeof(float));
    auto bB = ctx.alloc(D * sizeof(float));
    auto bGate = ctx.alloc(D * sizeof(float));
    auto bOut = ctx.alloc(M * D * sizeof(float));
    auto bIdx = ctx.alloc(256);

    auto* X = reinterpret_cast<float*>(bX.host_ptr);
    auto* Y = reinterpret_cast<float*>(bY.host_ptr);
    auto* W = reinterpret_cast<float*>(bW.host_ptr);
    auto* G = reinterpret_cast<float*>(bG.host_ptr);
    auto* B = reinterpret_cast<float*>(bB.host_ptr);
    auto* Gate = reinterpret_cast<float*>(bGate.host_ptr);
    for (size_t i = 0; i < M * D; ++i) { X[i] = dist(rng); Y[i] = dist(rng); }
    for (size_t i = 0; i < D; ++i) {
      W[i] = 0.5f + std::abs(dist(rng));
      G[i] = dist(rng) * 0.2f;
      B[i] = dist(rng) * 0.2f;
      Gate[i] = dist(rng) * 0.2f;
    }

    std::vector<float> ref_x(X, X + M * D), ref_out(M * D);
    for (uint32_t m = 0; m < M; ++m) {
      double sq = 0.0;
      for (uint32_t j = 0; j < D; ++j) {
        const float v = ref_x[m * D + j] + (1.0f + Gate[j]) * Y[m * D + j];
        ref_x[m * D + j] = v;
        sq += static_cast<double>(v) * static_cast<double>(v);
      }
      const float inv = 1.0f / std::sqrt(static_cast<float>(sq / D) + eps);
      for (uint32_t j = 0; j < D; ++j) {
        ref_out[m * D + j] = (1.0f + G[j]) * (ref_x[m * D + j] * inv * W[j]) + B[j];
      }
    }
    int32_t ref_arg = 0;
    for (uint32_t j = 1; j < D; ++j) {
      if (ref_out[j] > ref_out[ref_arg]) ref_arg = static_cast<int32_t>(j);
    }

    MetalBurstBuilder b(ctx.dev);
    if (!b.push_args(*ctx.kern("k_dory2_gated_residual_rmsnorm_affine"), M, 1u, 1u, 256u, 1u, 1u, true, err,
                     MetalPtr{bX.gpu_addr}, MetalPtr{bY.gpu_addr}, MetalPtr{bGate.gpu_addr},
                     MetalPtr{bW.gpu_addr}, MetalPtr{bG.gpu_addr}, MetalPtr{bB.gpu_addr},
                     MetalPtr{bOut.gpu_addr}, M, D, eps) ||
        !b.push_args(*ctx.kern("k_dory2_argmax"), 1u, 1u, 1u, 256u, 1u, 1u, true, err,
                     MetalPtr{bOut.gpu_addr}, MetalPtr{bIdx.gpu_addr}, D) ||
        !b.submit_and_wait(err)) {
      std::cerr << "RMSNorm/Argmax test failed: " << err << "\n";
      return 1;
    }
    CHECK_TOL("Fused GatedRes+RMSNorm+Affine", max_abs_diff(reinterpret_cast<float*>(bOut.host_ptr), ref_out.data(), M * D), 1e-5);
    const int32_t gpu_arg = *reinterpret_cast<int32_t*>(bIdx.host_ptr);
    std::printf("  [%-40s] gpu=%d cpu=%d %s\n", "Argmax", gpu_arg, ref_arg,
                (gpu_arg == ref_arg) ? "PASS" : "FAIL");
    if (gpu_arg != ref_arg) return 1;
  }

  // -------------------------------------------------------------------------
  // Test 5: GDP Full Multi-Token Pipeline vs Fused M=1 B-Slot vs Exact CPU FP32
  // -------------------------------------------------------------------------
  {
    const uint32_t T = 4;
    const uint32_t ch = 11264, koff = 9216, qoff = 10752;
    const float eps = 1e-5f;
    auto bRaw = ctx.alloc(T * ch * sizeof(float));
    auto bConvW = ctx.alloc(ch * 4u * sizeof(float));
    auto bConvOut = ctx.alloc(T * ch * sizeof(float));
    auto bQnorm = ctx.alloc(T * 512u * sizeof(float));
    auto bKnorm = ctx.alloc(T * 1536u * sizeof(float));
    auto bAraw = ctx.alloc(T * 96u * sizeof(float));
    auto bBraw = ctx.alloc(T * 288u * sizeof(float));
    auto bAlog = ctx.alloc(96u * sizeof(float));
    auto bDt = ctx.alloc(96u * sizeof(float));
    auto bDec = ctx.alloc(T * 96u * sizeof(float));
    auto bBeta = ctx.alloc(T * 288u * sizeof(float));
    auto bZ = ctx.alloc(T * 3072u * sizeof(float));
    auto bNormW = ctx.alloc(3072u * sizeof(float));
    auto bRo = ctx.alloc(T * 3072u * sizeof(float));
    auto bOutMulti = ctx.alloc(T * 3072u * sizeof(float));
    auto bOutFused = ctx.alloc(T * 3072u * sizeof(float));
    auto bStateMulti = ctx.alloc(96u * 64u * 32u * sizeof(float));
    auto bConvMulti = ctx.alloc(3u * ch * sizeof(float));
    auto bStateFused = ctx.alloc(96u * 64u * 32u * sizeof(float));
    auto bConvFused = ctx.alloc(3u * ch * sizeof(float));
    auto bSPtrs = ctx.alloc(sizeof(uint64_t));
    auto bCPtrs = ctx.alloc(sizeof(uint64_t));
    auto bSlots = ctx.alloc(sizeof(int32_t));

    auto* raw = reinterpret_cast<float*>(bRaw.host_ptr);
    auto* convw = reinterpret_cast<float*>(bConvW.host_ptr);
    auto* araw = reinterpret_cast<float*>(bAraw.host_ptr);
    auto* braw = reinterpret_cast<float*>(bBraw.host_ptr);
    auto* alog = reinterpret_cast<float*>(bAlog.host_ptr);
    auto* dt = reinterpret_cast<float*>(bDt.host_ptr);
    auto* zbuf = reinterpret_cast<float*>(bZ.host_ptr);
    auto* nw = reinterpret_cast<float*>(bNormW.host_ptr);
    for (size_t i = 0; i < T * ch; ++i) raw[i] = dist(rng);
    for (size_t i = 0; i < ch * 4u; ++i) convw[i] = dist(rng);
    for (size_t i = 0; i < T * 96u; ++i) araw[i] = dist(rng);
    for (size_t i = 0; i < T * 288u; ++i) braw[i] = dist(rng);
    for (size_t i = 0; i < 96u; ++i) { alog[i] = dist(rng) - 1.0f; dt[i] = dist(rng); }
    for (size_t i = 0; i < T * 3072u; ++i) zbuf[i] = dist(rng);
    for (size_t i = 0; i < 3072u; ++i) nw[i] = 0.8f + std::abs(dist(rng));

    *reinterpret_cast<uint64_t*>(bSPtrs.host_ptr) = bStateFused.gpu_addr;
    *reinterpret_cast<uint64_t*>(bCPtrs.host_ptr) = bConvFused.gpu_addr;
    *reinterpret_cast<int32_t*>(bSlots.host_ptr) = 0;

    // Run multi-token GPU path
    {
      MetalBurstBuilder b(ctx.dev);
      if (!b.push_args(*ctx.kern("k_dory2_gdp_conv1d_silu"), (ch + 255u) / 256u, 1u, 1u, 256u, 1u, 1u, true, err,
                       MetalPtr{bRaw.gpu_addr}, MetalPtr{bConvW.gpu_addr},
                       MetalPtr{bConvMulti.gpu_addr}, MetalPtr{bConvOut.gpu_addr}, T, ch) ||
          !b.push_args(*ctx.kern("k_dory2_gdp_qk_norm"), 32u, T, 1u, 64u, 1u, 1u, true, err,
                       MetalPtr{bConvOut.gpu_addr}, MetalPtr{bQnorm.gpu_addr}, MetalPtr{bKnorm.gpu_addr},
                       T, ch, koff, qoff) ||
          !b.push_args(*ctx.kern("k_dory2_gdp_scalars"), (T * 288u + 255u) / 256u, 1u, 1u, 256u, 1u, 1u, true, err,
                       MetalPtr{bAraw.gpu_addr}, MetalPtr{bBraw.gpu_addr},
                       MetalPtr{bAlog.gpu_addr}, MetalPtr{bDt.gpu_addr},
                       MetalPtr{bDec.gpu_addr}, MetalPtr{bBeta.gpu_addr}, T) ||
          !b.push_args(*ctx.kern("k_dory2_gdp_scan"), 96u, 1u, 1u, 128u, 1u, 1u, true, err,
                       MetalPtr{bQnorm.gpu_addr}, MetalPtr{bKnorm.gpu_addr}, MetalPtr{bConvOut.gpu_addr},
                       MetalPtr{bDec.gpu_addr}, MetalPtr{bBeta.gpu_addr},
                       MetalPtr{bStateMulti.gpu_addr}, MetalPtr{bRo.gpu_addr}, T, ch) ||
          !b.push_args(*ctx.kern("k_dory2_gdp_gated_rmsnorm"), 8u, T, 1u, 256u, 1u, 1u, true, err,
                       MetalPtr{bRo.gpu_addr}, MetalPtr{bZ.gpu_addr}, MetalPtr{bNormW.gpu_addr},
                       MetalPtr{bOutMulti.gpu_addr}, T, eps) ||
          !b.submit_and_wait(err)) {
        std::cerr << "GDP multi-token test failed: " << err << "\n";
        return 1;
      }
    }

    // Run fused M=1 step T times sequentially
    {
      MetalBurstBuilder b(ctx.dev);
      for (uint32_t t = 0; t < T; ++t) {
        if (!b.push_args(*ctx.kern("k_dory2_gdp_step_m1_fused"), 8u, 1u, 1u, 256u, 1u, 1u, true, err,
                         MetalPtr{bRaw.gpu_addr + t * ch * sizeof(float)},
                         MetalPtr{bConvW.gpu_addr},
                         MetalPtr{bAraw.gpu_addr + t * 96u * sizeof(float)},
                         MetalPtr{bBraw.gpu_addr + t * 288u * sizeof(float)},
                         MetalPtr{bAlog.gpu_addr}, MetalPtr{bDt.gpu_addr},
                         MetalPtr{bZ.gpu_addr + t * 3072u * sizeof(float)},
                         MetalPtr{bNormW.gpu_addr},
                         MetalPtr{bSPtrs.gpu_addr}, MetalPtr{bCPtrs.gpu_addr},
                         MetalPtr{bSlots.gpu_addr},
                         MetalPtr{bOutFused.gpu_addr + t * 3072u * sizeof(float)},
                         0u, 1u, eps)) {
          std::cerr << "GDP fused M=1 failed: " << err << "\n";
          return 1;
        }
      }
      if (!b.submit_and_wait(err)) {
        std::cerr << "GDP fused M=1 submit failed: " << err << "\n";
        return 1;
      }
    }

    // Exact CPU reference for GDP
    std::vector<float> cpu_conv(3u * ch, 0.0f);
    std::vector<float> cpu_s(96u * 64u * 32u, 0.0f);
    std::vector<float> cpu_out(T * 3072u, 0.0f);
    for (uint32_t t = 0; t < T; ++t) {
      std::vector<float> co(ch);
      for (uint32_t c = 0; c < ch; ++c) {
        const float cur = raw[t * ch + c];
        const float acc = cpu_conv[0 * ch + c] * convw[c * 4 + 0] +
                          cpu_conv[1 * ch + c] * convw[c * 4 + 1] +
                          cpu_conv[2 * ch + c] * convw[c * 4 + 2] +
                          cur * convw[c * 4 + 3];
        co[c] = silu_cpu(acc);
        cpu_conv[0 * ch + c] = cpu_conv[1 * ch + c];
        cpu_conv[1 * ch + c] = cpu_conv[2 * ch + c];
        cpu_conv[2 * ch + c] = cur;
      }
      float qn[8][64], kn[3][8][64];
      for (uint32_t kh = 0; kh < 8; ++kh) {
        double sq = 0.0;
        for (uint32_t d = 0; d < 64; ++d) sq += static_cast<double>(co[qoff + kh * 64 + d]) * co[qoff + kh * 64 + d];
        const float sc = 1.0f / (std::sqrt(static_cast<float>(sq) + 1e-6f) * 8.0f);
        for (uint32_t d = 0; d < 64; ++d) qn[kh][d] = co[qoff + kh * 64 + d] * sc;
        for (uint32_t u = 0; u < 3; ++u) {
          double ksq = 0.0;
          for (uint32_t d = 0; d < 64; ++d) {
            const float kv = co[koff + (u * 8 + kh) * 64 + d];
            ksq += static_cast<double>(kv) * kv;
          }
          const float ksc = 1.0f / std::sqrt(static_cast<float>(ksq) + 1e-6f);
          for (uint32_t d = 0; d < 64; ++d) kn[u][kh][d] = co[koff + (u * 8 + kh) * 64 + d] * ksc;
        }
      }
      std::vector<float> ro(3072u, 0.0f);
      for (uint32_t vh = 0; vh < 96; ++vh) {
        const uint32_t kh = vh / 12u;
        const float dec = std::exp(-std::exp(alog[vh]) * softplus_cpu(araw[t * 96 + vh] + dt[vh]));
        float* sh = cpu_s.data() + vh * 64u * 32u;
        for (size_t i = 0; i < 64u * 32u; ++i) sh[i] *= dec;
        for (uint32_t u = 0; u < 3; ++u) {
          const float bt = sigmoid_cpu(braw[(t * 3 + u) * 96 + vh]);
          for (uint32_t col = 0; col < 32; ++col) {
            double sk = 0.0;
            for (uint32_t kd = 0; kd < 64; ++kd) sk += static_cast<double>(sh[kd * 32 + col]) * kn[u][kh][kd];
            const float target = co[(u * 96 + vh) * 32 + col];
            const float delta = bt * (target - static_cast<float>(sk));
            for (uint32_t kd = 0; kd < 64; ++kd) sh[kd * 32 + col] += delta * kn[u][kh][kd];
          }
        }
        for (uint32_t col = 0; col < 32; ++col) {
          double rsum = 0.0;
          for (uint32_t kd = 0; kd < 64; ++kd) rsum += static_cast<double>(sh[kd * 32 + col]) * qn[kh][kd];
          ro[vh * 32 + col] = static_cast<float>(rsum);
        }
      }
      for (uint32_t kh = 0; kh < 8; ++kh) {
        double sq = 0.0;
        float g[384];
        for (uint32_t j = 0; j < 384; ++j) {
          g[j] = ro[kh * 384 + j] * silu_cpu(zbuf[t * 3072 + kh * 384 + j]);
          sq += static_cast<double>(g[j]) * g[j];
        }
        const float inv = 1.0f / std::sqrt(static_cast<float>(sq / 384.0) + eps);
        for (uint32_t j = 0; j < 384; ++j) {
          cpu_out[t * 3072 + kh * 384 + j] = g[j] * inv * nw[kh * 384 + j];
        }
      }
    }

    CHECK_TOL("GDP Multi-Token vs CPU",
              max_abs_diff(reinterpret_cast<float*>(bOutMulti.host_ptr), cpu_out.data(), T * 3072u), 1e-4);
    CHECK_TOL("GDP Fused M=1 vs CPU",
              max_abs_diff(reinterpret_cast<float*>(bOutFused.host_ptr), cpu_out.data(), T * 3072u), 1e-4);
    CHECK_TOL("GDP State Multi vs Fused",
              max_abs_diff(reinterpret_cast<float*>(bStateMulti.host_ptr),
                           reinterpret_cast<float*>(bStateFused.host_ptr), 96u * 64u * 32u), 1e-5);

    // Also verify single-dispatch multi-slot packed conv1d + scan against exact CPU reference!
    {
      struct SliceMetaG { int32_t slot; uint32_t tok_off; uint32_t tok_len; uint32_t start_pos; };
      auto bStatePk = ctx.alloc(96u * 64u * 32u * sizeof(float));
      auto bConvPk = ctx.alloc(3u * ch * sizeof(float));
      auto bConvOutPk = ctx.alloc(T * ch * sizeof(float));
      auto bRoPk = ctx.alloc(T * 3072u * sizeof(float));
      auto bOutPk = ctx.alloc(T * 3072u * sizeof(float));
      auto bSl = ctx.alloc(sizeof(SliceMetaG));
      *reinterpret_cast<uint64_t*>(bSPtrs.host_ptr) = bStatePk.gpu_addr;
      *reinterpret_cast<uint64_t*>(bCPtrs.host_ptr) = bConvPk.gpu_addr;
      *reinterpret_cast<SliceMetaG*>(bSl.host_ptr) = SliceMetaG{0, 0u, T, 0u};

      MetalBurstBuilder bpk(ctx.dev);
      if (!bpk.push_args(*ctx.kern("k_dory2_gdp_conv1d_silu_packed"), (ch + 255u) / 256u, 1u, 1u,
                         256u, 1u, 1u, true, err,
                         MetalPtr{bRaw.gpu_addr}, MetalPtr{bConvW.gpu_addr},
                         MetalPtr{bCPtrs.gpu_addr}, MetalPtr{bSl.gpu_addr},
                         MetalPtr{bConvOutPk.gpu_addr}, 0u, 1u, ch) ||
          !bpk.push_args(*ctx.kern("k_dory2_gdp_qk_norm"), 32u, T, 1u, 64u, 1u, 1u, true, err,
                         MetalPtr{bConvOutPk.gpu_addr}, MetalPtr{bQnorm.gpu_addr},
                         MetalPtr{bKnorm.gpu_addr}, T, ch, koff, qoff) ||
          !bpk.push_args(*ctx.kern("k_dory2_gdp_scan_packed"), 96u, 1u, 1u, 128u, 1u, 1u, true, err,
                         MetalPtr{bQnorm.gpu_addr}, MetalPtr{bKnorm.gpu_addr},
                         MetalPtr{bConvOutPk.gpu_addr}, MetalPtr{bDec.gpu_addr},
                         MetalPtr{bBeta.gpu_addr}, MetalPtr{bSPtrs.gpu_addr},
                         MetalPtr{bSl.gpu_addr}, MetalPtr{bRoPk.gpu_addr}, 0u, 1u, ch) ||
          !bpk.push_args(*ctx.kern("k_dory2_gdp_gated_rmsnorm"), 8u, T, 1u, 256u, 1u, 1u, true, err,
                         MetalPtr{bRoPk.gpu_addr}, MetalPtr{bZ.gpu_addr}, MetalPtr{bNormW.gpu_addr},
                         MetalPtr{bOutPk.gpu_addr}, T, eps) ||
          !bpk.submit_and_wait(err)) {
        std::cerr << "GDP packed test failed: " << err << "\n";
        return 1;
      }
      CHECK_TOL("GDP Packed Conv+Scan vs CPU",
                max_abs_diff(reinterpret_cast<float*>(bOutPk.host_ptr), cpu_out.data(), T * 3072u), 1e-4);
    }
  }

  // -------------------------------------------------------------------------
  // Test 6: NoPE GQA Attention — FA2 Prefill (T=37, pos=11) + Fast Decode + Batched Decode
  // -------------------------------------------------------------------------
  {
    const uint32_t max_ctx = 96;
    const uint32_t pre_pos = 11;
    const uint32_t T = 37;
    const uint32_t kv_dim = 1024;
    auto bKc = ctx.alloc(max_ctx * kv_dim * sizeof(uint16_t));
    auto bVc = ctx.alloc(max_ctx * kv_dim * sizeof(uint16_t));
    auto bQ = ctx.alloc(T * 3072u * sizeof(float));
    auto bK = ctx.alloc((pre_pos + T) * kv_dim * sizeof(float));
    auto bV = ctx.alloc((pre_pos + T) * kv_dim * sizeof(float));
    auto bOutFa2 = ctx.alloc(T * 3072u * sizeof(float));
    auto bOutDec = ctx.alloc(T * 3072u * sizeof(float));
    auto bOutBat = ctx.alloc(3072u * sizeof(float));
    auto bKPtrs = ctx.alloc(sizeof(uint64_t));
    auto bVPtrs = ctx.alloc(sizeof(uint64_t));
    auto bSlots = ctx.alloc(sizeof(int32_t));
    auto bPos = ctx.alloc(sizeof(uint32_t));

    auto* Q = reinterpret_cast<float*>(bQ.host_ptr);
    auto* K = reinterpret_cast<float*>(bK.host_ptr);
    auto* V = reinterpret_cast<float*>(bV.host_ptr);
    for (size_t i = 0; i < T * 3072u; ++i) Q[i] = dist(rng);
    for (size_t i = 0; i < (pre_pos + T) * kv_dim; ++i) { K[i] = dist(rng); V[i] = dist(rng); }

    *reinterpret_cast<uint64_t*>(bKPtrs.host_ptr) = bKc.gpu_addr;
    *reinterpret_cast<uint64_t*>(bVPtrs.host_ptr) = bVc.gpu_addr;
    *reinterpret_cast<int32_t*>(bSlots.host_ptr) = 0;
    *reinterpret_cast<uint32_t*>(bPos.host_ptr) = pre_pos + T - 1u;

    MetalBurstBuilder b(ctx.dev);
    if (!b.push_args(*ctx.kern("k_dory2_kv_append_fp16"), ((pre_pos + T) * kv_dim + 255u) / 256u, 1u, 1u,
                     256u, 1u, 1u, true, err,
                     MetalPtr{bK.gpu_addr}, MetalPtr{bV.gpu_addr},
                     MetalPtr{bKc.gpu_addr}, MetalPtr{bVc.gpu_addr}, pre_pos + T, 0u, kv_dim) ||
        !b.push_args(*ctx.kern("k_dory2_gqa_prefill_fa2"), 8u, (T + 15u) / 16u, 1u, 192u, 1u, 1u, true, err,
                     MetalPtr{bQ.gpu_addr}, MetalPtr{bKc.gpu_addr}, MetalPtr{bVc.gpu_addr},
                     MetalPtr{bOutFa2.gpu_addr}, T, pre_pos) ||
        !b.push_args(*ctx.kern("k_dory2_gqa_decode_fast"), 24u, T, 1u, 128u, 1u, 1u, true, err,
                     MetalPtr{bQ.gpu_addr}, MetalPtr{bKc.gpu_addr}, MetalPtr{bVc.gpu_addr},
                     MetalPtr{bOutDec.gpu_addr}, T, pre_pos) ||
        !b.push_args(*ctx.kern("k_dory2_gqa_attn_batched"), 24u, 1u, 1u, 128u, 1u, 1u, true, err,
                     MetalPtr{bQ.gpu_addr + (T - 1u) * 3072u * sizeof(float)},
                     MetalPtr{bKPtrs.gpu_addr}, MetalPtr{bVPtrs.gpu_addr},
                     MetalPtr{bSlots.gpu_addr}, MetalPtr{bPos.gpu_addr},
                     MetalPtr{bOutBat.gpu_addr}, 0u, max_ctx, 1u) ||
        !b.submit_and_wait(err)) {
      std::cerr << "GQA test failed: " << err << "\n";
      return 1;
    }

    // Exact CPU reference using the FP16-quantized KV cache
    const auto* kc = reinterpret_cast<const uint16_t*>(bKc.host_ptr);
    const auto* vc = reinterpret_cast<const uint16_t*>(bVc.host_ptr);
    std::vector<float> ref(T * 3072u, 0.0f);
    const double inv_sqrt = 1.0 / std::sqrt(128.0);
    for (uint32_t t = 0; t < T; ++t) {
      const uint32_t seq_len = pre_pos + t + 1u;
      for (uint32_t qh = 0; qh < 24u; ++qh) {
        const uint32_t kvh = qh / 3u;
        const float* qv = Q + (t * 24u + qh) * 128u;
        std::vector<double> scores(seq_len);
        double smax = -1e300;
        for (uint32_t tt = 0; tt < seq_len; ++tt) {
          double dot = 0.0;
          const uint16_t* kv = kc + tt * kv_dim + kvh * 128u;
          for (uint32_t d = 0; d < 128u; ++d) dot += static_cast<double>(qv[d]) * static_cast<double>(f16_to_f32(kv[d]));
          scores[tt] = dot * inv_sqrt;
          smax = std::max(smax, scores[tt]);
        }
        double lsum = 0.0;
        for (uint32_t tt = 0; tt < seq_len; ++tt) {
          scores[tt] = std::exp(scores[tt] - smax);
          lsum += scores[tt];
        }
        float* ov = ref.data() + (t * 24u + qh) * 128u;
        for (uint32_t d = 0; d < 128u; ++d) {
          double acc = 0.0;
          for (uint32_t tt = 0; tt < seq_len; ++tt) {
            acc += scores[tt] * static_cast<double>(f16_to_f32(vc[tt * kv_dim + kvh * 128u + d]));
          }
          ov[d] = static_cast<float>(acc / lsum);
        }
      }
    }

    CHECK_TOL("NoPE GQA FA2 Prefill (T=37, pos=11)",
              max_abs_diff(reinterpret_cast<float*>(bOutFa2.host_ptr), ref.data(), T * 3072u), 1e-3);
    CHECK_TOL("NoPE GQA Decode Fast (T=37, pos=11)",
              max_abs_diff(reinterpret_cast<float*>(bOutDec.host_ptr), ref.data(), T * 3072u), 1e-4);
    CHECK_TOL("NoPE GQA Batched Decode (last tok)",
              max_abs_diff(reinterpret_cast<float*>(bOutBat.host_ptr),
                           ref.data() + (T - 1u) * 3072u, 3072u), 1e-4);

    // Also verify single-dispatch multi-slot packed KV append + FA2 prefill + decode packed!
    struct SliceMetaT {
      int32_t slot;
      uint32_t tok_off;
      uint32_t tok_len;
      uint32_t start_pos;
    };
    auto bKc2 = ctx.alloc(max_ctx * kv_dim * sizeof(uint16_t));
    auto bVc2 = ctx.alloc(max_ctx * kv_dim * sizeof(uint16_t));
    auto bOutPkFa2 = ctx.alloc(T * 3072u * sizeof(float));
    auto bOutPkDec = ctx.alloc(T * 3072u * sizeof(float));
    auto bSlMeta = ctx.alloc(sizeof(SliceMetaT));
    *reinterpret_cast<uint64_t*>(bKPtrs.host_ptr) = bKc2.gpu_addr;
    *reinterpret_cast<uint64_t*>(bVPtrs.host_ptr) = bVc2.gpu_addr;
    // Pre-populate prefix [0..pre_pos) then append [pre_pos..pre_pos+T) via packed kernel
    std::memcpy(bKc2.host_ptr, bKc.host_ptr, pre_pos * kv_dim * sizeof(uint16_t));
    std::memcpy(bVc2.host_ptr, bVc.host_ptr, pre_pos * kv_dim * sizeof(uint16_t));
    *reinterpret_cast<SliceMetaT*>(bSlMeta.host_ptr) = SliceMetaT{0, 0u, T, pre_pos};

    MetalBurstBuilder b2(ctx.dev);
    if (!b2.push_args(*ctx.kern("k_dory2_kv_append_fp16_packed"), (T * kv_dim + 255u) / 256u, 1u, 1u,
                      256u, 1u, 1u, true, err,
                      MetalPtr{bK.gpu_addr + pre_pos * kv_dim * sizeof(float)},
                      MetalPtr{bV.gpu_addr + pre_pos * kv_dim * sizeof(float)},
                      MetalPtr{bKPtrs.gpu_addr}, MetalPtr{bVPtrs.gpu_addr},
                      MetalPtr{bSlMeta.gpu_addr}, 0u, max_ctx, 1u, kv_dim) ||
        !b2.push_args(*ctx.kern("k_dory2_gqa_prefill_fa2_packed"), 8u, (T + 15u) / 16u, 1u, 192u, 1u, 1u, true, err,
                      MetalPtr{bQ.gpu_addr}, MetalPtr{bKPtrs.gpu_addr}, MetalPtr{bVPtrs.gpu_addr},
                      MetalPtr{bSlMeta.gpu_addr}, MetalPtr{bOutPkFa2.gpu_addr}, 0u, max_ctx, 1u) ||
        !b2.push_args(*ctx.kern("k_dory2_gqa_decode_packed"), 24u, T, 1u, 128u, 1u, 1u, true, err,
                      MetalPtr{bQ.gpu_addr}, MetalPtr{bKPtrs.gpu_addr}, MetalPtr{bVPtrs.gpu_addr},
                      MetalPtr{bSlMeta.gpu_addr}, MetalPtr{bOutPkDec.gpu_addr}, 0u, max_ctx, 1u) ||
        !b2.submit_and_wait(err)) {
      std::cerr << "GQA packed test failed: " << err << "\n";
      return 1;
    }
    CHECK_TOL("NoPE GQA FA2 Packed (T=37, pos=11)",
              max_abs_diff(reinterpret_cast<float*>(bOutPkFa2.host_ptr), ref.data(), T * 3072u), 1e-3);
    CHECK_TOL("NoPE GQA Decode Packed (T=37, pos=11)",
              max_abs_diff(reinterpret_cast<float*>(bOutPkDec.host_ptr), ref.data(), T * 3072u), 1e-4);
  }

  // -------------------------------------------------------------------------
  // Test 7: Wave A Slot-Prefix Clone Pattern (Concurrent 15-Layer KV + GDP Copy)
  // -------------------------------------------------------------------------
  {
    const uint32_t max_ctx = 64u, pos = 29u, kv_f32 = pos * 512u;
    const size_t layer_kv_bytes = size_t(max_ctx) * 1024u * 2u;
    const uint32_t n_gdp_s = 56u * 256u;  // representative slice of GDP state
    const uint32_t n_gdp_c = 56u * 128u;
    auto sK = ctx.alloc(15u * layer_kv_bytes), dK = ctx.alloc(15u * layer_kv_bytes);
    auto sV = ctx.alloc(15u * layer_kv_bytes), dV = ctx.alloc(15u * layer_kv_bytes);
    auto sGs = ctx.alloc(n_gdp_s * sizeof(float)), dGs = ctx.alloc(n_gdp_s * sizeof(float));
    auto sGc = ctx.alloc(n_gdp_c * sizeof(float)), dGc = ctx.alloc(n_gdp_c * sizeof(float));
    for (size_t i = 0; i < 15u * layer_kv_bytes / 4u; ++i) {
      reinterpret_cast<uint32_t*>(sK.host_ptr)[i] = rng();
      reinterpret_cast<uint32_t*>(sV.host_ptr)[i] = rng();
    }
    for (uint32_t i = 0; i < n_gdp_s; ++i) reinterpret_cast<float*>(sGs.host_ptr)[i] = dist(rng);
    for (uint32_t i = 0; i < n_gdp_c; ++i) reinterpret_cast<float*>(sGc.host_ptr)[i] = dist(rng);

    MetalBurstBuilder bc(ctx.dev);
    const uint32_t kv_gx = (kv_f32 + 1023u) / 1024u;
    if (!bc.push_args(*ctx.kern("k_dory2_copy_f32"), (n_gdp_s + 1023u) / 1024u, 1u, 1u, 256u, 1u, 1u, true, err,
                      MetalPtr{sGs.gpu_addr}, MetalPtr{dGs.gpu_addr}, n_gdp_s) ||
        !bc.push_args(*ctx.kern("k_dory2_copy_f32"), (n_gdp_c + 1023u) / 1024u, 1u, 1u, 256u, 1u, 1u, false, err,
                      MetalPtr{sGc.gpu_addr}, MetalPtr{dGc.gpu_addr}, n_gdp_c)) {
      std::cerr << "clone_slot_prefix GDP copy failed: " << err << "\n";
      return 1;
    }
    for (uint32_t v = 0; v < 15u; ++v) {
      const size_t off = size_t(v) * layer_kv_bytes;
      if (!bc.push_args(*ctx.kern("k_dory2_copy_f32"), kv_gx, 1u, 1u, 256u, 1u, 1u, false, err,
                        MetalPtr{sK.gpu_addr + off}, MetalPtr{dK.gpu_addr + off}, kv_f32) ||
          !bc.push_args(*ctx.kern("k_dory2_copy_f32"), kv_gx, 1u, 1u, 256u, 1u, 1u, false, err,
                        MetalPtr{sV.gpu_addr + off}, MetalPtr{dV.gpu_addr + off}, kv_f32)) {
        std::cerr << "clone_slot_prefix KV copy failed: " << err << "\n";
        return 1;
      }
    }
    if (!bc.submit_and_wait(err)) {
      std::cerr << "clone_slot_prefix submit failed: " << err << "\n";
      return 1;
    }
    bool exact_ok = (std::memcmp(sGs.host_ptr, dGs.host_ptr, n_gdp_s * sizeof(float)) == 0) &&
                    (std::memcmp(sGc.host_ptr, dGc.host_ptr, n_gdp_c * sizeof(float)) == 0);
    for (uint32_t v = 0; v < 15u && exact_ok; ++v) {
      const size_t off = size_t(v) * layer_kv_bytes;
      exact_ok = exact_ok &&
                 (std::memcmp(static_cast<uint8_t*>(sK.host_ptr) + off,
                              static_cast<uint8_t*>(dK.host_ptr) + off, size_t(kv_f32) * 4u) == 0) &&
                 (std::memcmp(static_cast<uint8_t*>(sV.host_ptr) + off,
                              static_cast<uint8_t*>(dV.host_ptr) + off, size_t(kv_f32) * 4u) == 0);
      // Verify bytes past `pos` in dst remain untouched (zero)!
      const uint32_t tail_word =
          *reinterpret_cast<const uint32_t*>(static_cast<uint8_t*>(dK.host_ptr) + off + size_t(kv_f32) * 4u);
      exact_ok = exact_ok && (tail_word == 0u);
    }
    std::printf("  [%-40s] bit_exact=%s %s\n", "Clone Slot Prefix (15L KV + GDP)",
                exact_ok ? "true" : "false", exact_ok ? "PASS" : "FAIL");
    if (!exact_ok) return 1;
  }

  std::printf("DORY2_METAL_TEST ALL PASS\n");
  }
  if (!run_profile) return 0;

  // =========================================================================
  // Micro-Benchmark Profiler (--profile)
  // =========================================================================
  std::printf("\n=== DORY2 METAL KERNEL MICRO-BENCHMARK (%s) ===\n", ctx.dev.device_name().c_str());

  auto bench_ms = [&](const char* label, int iters, auto&& enqueue_fn) -> double {
    // Warmup
    {
      MetalBurstBuilder wb(ctx.dev);
      enqueue_fn(wb);
      if (!wb.submit_and_wait(err)) {
        std::cerr << "profile warmup failed (" << label << "): " << err << "\n";
        std::exit(1);
      }
    }
    const auto t0 = std::chrono::steady_clock::now();
    {
      MetalBurstBuilder tb(ctx.dev);
      for (int it = 0; it < iters; ++it) enqueue_fn(tb);
      if (!tb.submit_and_wait(err)) {
        std::cerr << "profile timed failed (" << label << "): " << err << "\n";
        std::exit(1);
      }
    }
    const double total_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    const double per_ms = total_ms / static_cast<double>(iters);
    std::printf("  %-44s : %8.3f ms/call (%d iters)\n", label, per_ms, iters);
    return per_ms;
  };

  // Allocate reusable large buffers for M up to 2048, N/K up to 12288
  const uint32_t maxM = 2048u;
  auto pX = ctx.alloc(size_t(maxM) * 12288u * sizeof(float));
  auto pY = ctx.alloc(size_t(maxM) * 12288u * sizeof(float));
  auto pXq8 = ctx.alloc(size_t(maxM) * 12288u);
  auto pXd = ctx.alloc(size_t(maxM) * (12288u / 32u) * sizeof(float));
  auto pXds = ctx.alloc(size_t(maxM) * (12288u / 128u) * 8u);
  auto pSuh = ctx.alloc(12288u / 8u);
  // T5P5 tiles for 12288 x 3072 (768 * 192 * 44 * 4 = 25.95 MiB)
  auto pTiles = ctx.alloc(size_t(12288u / 16u) * (3072u / 16u) * 44u * sizeof(uint32_t));
  auto pSeff = ctx.alloc(12288u * sizeof(float));
  auto pWbf16 = ctx.alloc(size_t(12288u) * 3072u * sizeof(uint16_t));
  auto pWq8 = ctx.alloc(size_t(12288u) * 3072u);
  auto pWd = ctx.alloc(size_t(12288u) * (3072u / 32u) * sizeof(uint16_t));
  auto pWi8 = ctx.alloc(size_t(12288u) * 3072u);

  // GDP & GQA buffers
  struct SliceMeta {
    int32_t slot;
    uint32_t tok_off;
    uint32_t tok_len;
    uint32_t start_pos;
  };
  const uint32_t pT = 133u;
  const uint32_t pCh = 11264u;
  auto pRaw = ctx.alloc(size_t(16u * pT) * pCh * sizeof(float));
  auto pConvW = ctx.alloc(size_t(pCh) * 4u * sizeof(float));
  auto pConvSt = ctx.alloc(16u * 3u * pCh * sizeof(float));
  auto pConvOut = ctx.alloc(size_t(16u * pT) * pCh * sizeof(float));
  auto pQn = ctx.alloc(size_t(16u * pT) * 512u * sizeof(float));
  auto pKn = ctx.alloc(size_t(16u * pT) * 1536u * sizeof(float));
  auto pDec = ctx.alloc(size_t(16u * pT) * 96u * sizeof(float));
  auto pBet = ctx.alloc(size_t(16u * pT) * 288u * sizeof(float));
  auto pGdpS = ctx.alloc(16u * 96u * 64u * 32u * sizeof(float));
  auto pRo = ctx.alloc(size_t(16u * pT) * 3072u * sizeof(float));
  auto pQ = ctx.alloc(size_t(16u * pT) * 3072u * sizeof(float));
  auto pKc = ctx.alloc(size_t(512u) * 1024u * sizeof(uint16_t));
  auto pVc = ctx.alloc(size_t(512u) * 1024u * sizeof(uint16_t));
  auto pSPtrs = ctx.alloc(16u * sizeof(uint64_t));
  auto pCPtrs = ctx.alloc(16u * sizeof(uint64_t));
  auto pSlices = ctx.alloc(16u * sizeof(SliceMeta));
  for (uint32_t s = 0; s < 16u; ++s) {
    reinterpret_cast<uint64_t*>(pSPtrs.host_ptr)[s] = pGdpS.gpu_addr + s * 96u * 64u * 32u * sizeof(float);
    reinterpret_cast<uint64_t*>(pCPtrs.host_ptr)[s] = pConvSt.gpu_addr + s * 3u * pCh * sizeof(float);
    reinterpret_cast<SliceMeta*>(pSlices.host_ptr)[s] = SliceMeta{int32_t(s), s * pT, pT, 0u};
  }

  // Fill with small non-zero values
  {
    auto* xf = reinterpret_cast<float*>(pX.host_ptr);
    for (size_t i = 0; i < 12288u * 16u; ++i) xf[i] = 0.01f * float((i % 17) - 8);
    auto* sf = reinterpret_cast<float*>(pSeff.host_ptr);
    for (size_t i = 0; i < 12288u; ++i) sf[i] = 0.01f;
  }

  double t_prep_133_3k = bench_ms("fitq2_prep_x M=133 K=3072", 20, [&](MetalBurstBuilder& b) {
    (void)b.push_args(*ctx.kern("k_dory2_fitq2_prep_x"), ((3072u >> 7u) + 7u) / 8u, 133u, 1u, 256u, 1u, 1u, true, err,
                      MetalPtr{pX.gpu_addr}, MetalPtr{pSuh.gpu_addr},
                      MetalPtr{pXq8.gpu_addr}, MetalPtr{pXds.gpu_addr}, 133u, 3072u, 3072u);
  });
  double t_prep_2048_3k = bench_ms("fitq2_prep_x M=2048 K=3072", 10, [&](MetalBurstBuilder& b) {
    (void)b.push_args(*ctx.kern("k_dory2_fitq2_prep_x"), ((3072u >> 7u) + 7u) / 8u, 2048u, 1u, 256u, 1u, 1u, true, err,
                      MetalPtr{pX.gpu_addr}, MetalPtr{pSuh.gpu_addr},
                      MetalPtr{pXq8.gpu_addr}, MetalPtr{pXds.gpu_addr}, 2048u, 3072u, 3072u);
  });
  double t_prep_133_12k = bench_ms("fitq2_prep_x M=133 K=12288", 20, [&](MetalBurstBuilder& b) {
    (void)b.push_args(*ctx.kern("k_dory2_fitq2_prep_x"), ((12288u >> 7u) + 7u) / 8u, 133u, 1u, 256u, 1u, 1u, true, err,
                      MetalPtr{pX.gpu_addr}, MetalPtr{pSuh.gpu_addr},
                      MetalPtr{pXq8.gpu_addr}, MetalPtr{pXds.gpu_addr}, 133u, 12288u, 12288u);
  });

  double t_t5p5_133_3x3 = bench_ms("gemm_fitq2_t5p5 M=133 N=3072 K=3072 (16K,256t)", 10, [&](MetalBurstBuilder& b) {
    (void)b.push_args(*ctx.kern("k_dory2_gemm_fitq2_t5p5"), (3072u + 63u) / 64u, (133u + 63u) / 64u, 1u, 256u, 1u, 1u, true, err,
                      MetalPtr{pTiles.gpu_addr}, MetalPtr{pSeff.gpu_addr},
                      MetalPtr{pXq8.gpu_addr}, MetalPtr{pXds.gpu_addr}, MetalPtr{0},
                      MetalPtr{pY.gpu_addr}, 3072u, 3072u, 133u, 0u, 0u, 0u);
  });
  double t_t5p5_133_12x3 = bench_ms("gemm_fitq2_t5p5 M=133 N=12288 K=3072 (16K,256t)", 5, [&](MetalBurstBuilder& b) {
    (void)b.push_args(*ctx.kern("k_dory2_gemm_fitq2_t5p5"), (12288u + 63u) / 64u, (133u + 63u) / 64u, 1u, 256u, 1u, 1u, true, err,
                      MetalPtr{pTiles.gpu_addr}, MetalPtr{pSeff.gpu_addr},
                      MetalPtr{pXq8.gpu_addr}, MetalPtr{pXds.gpu_addr}, MetalPtr{0},
                      MetalPtr{pY.gpu_addr}, 12288u, 3072u, 133u, 0u, 0u, 0u);
  });
  double t_t5p5_133_3x12 = bench_ms("gemm_fitq2_t5p5 M=133 N=3072 K=12288 (16K,256t)", 5, [&](MetalBurstBuilder& b) {
    (void)b.push_args(*ctx.kern("k_dory2_gemm_fitq2_t5p5"), (3072u + 63u) / 64u, (133u + 63u) / 64u, 1u, 256u, 1u, 1u, true, err,
                      MetalPtr{pTiles.gpu_addr}, MetalPtr{pSeff.gpu_addr},
                      MetalPtr{pXq8.gpu_addr}, MetalPtr{pXds.gpu_addr}, MetalPtr{0},
                      MetalPtr{pY.gpu_addr}, 3072u, 12288u, 133u, 0u, 0u, 0u);
  });

  double t_t5p5_2048_3x3 = bench_ms("gemm_fitq2_t5p5 M=2048 N=3072 K=3072 (16K,256t)", 3, [&](MetalBurstBuilder& b) {
    (void)b.push_args(*ctx.kern("k_dory2_gemm_fitq2_t5p5"), (3072u + 63u) / 64u, (2048u + 63u) / 64u, 1u, 256u, 1u, 1u, true, err,
                      MetalPtr{pTiles.gpu_addr}, MetalPtr{pSeff.gpu_addr},
                      MetalPtr{pXq8.gpu_addr}, MetalPtr{pXds.gpu_addr}, MetalPtr{0},
                      MetalPtr{pY.gpu_addr}, 3072u, 3072u, 2048u, 0u, 0u, 0u);
  });
  double t_t5p5_2048_12x3 = bench_ms("gemm_fitq2_t5p5 M=2048 N=12288 K=3072 (16K,256t)", 2, [&](MetalBurstBuilder& b) {
    (void)b.push_args(*ctx.kern("k_dory2_gemm_fitq2_t5p5"), (12288u + 63u) / 64u, (2048u + 63u) / 64u, 1u, 256u, 1u, 1u, true, err,
                      MetalPtr{pTiles.gpu_addr}, MetalPtr{pSeff.gpu_addr},
                      MetalPtr{pXq8.gpu_addr}, MetalPtr{pXds.gpu_addr}, MetalPtr{0},
                      MetalPtr{pY.gpu_addr}, 12288u, 3072u, 2048u, 0u, 0u, 0u);
  });
  double t_t5p5_2048_3x12 = bench_ms("gemm_fitq2_t5p5 M=2048 N=3072 K=12288 (16K,256t)", 2, [&](MetalBurstBuilder& b) {
    (void)b.push_args(*ctx.kern("k_dory2_gemm_fitq2_t5p5"), (3072u + 63u) / 64u, (2048u + 63u) / 64u, 1u, 256u, 1u, 1u, true, err,
                      MetalPtr{pTiles.gpu_addr}, MetalPtr{pSeff.gpu_addr},
                      MetalPtr{pXq8.gpu_addr}, MetalPtr{pXds.gpu_addr}, MetalPtr{0},
                      MetalPtr{pY.gpu_addr}, 3072u, 12288u, 2048u, 0u, 0u, 0u);
  });

  // Wave C: unpack_t5p5_i8 + pre-unpacked pure INT8 AMX GEMM (prefetch-overlapped!)
  double t_unp_3x3 = bench_ms("unpack_t5p5_i8 3072x3072", 20, [&](MetalBurstBuilder& b) {
    (void)b.push_args(*ctx.kern("k_dory2_unpack_t5p5_i8"), ((3072u >> 4u) + 15u) / 16u, 3072u >> 4u, 1u, 256u, 1u, 1u, true, err,
                      MetalPtr{pTiles.gpu_addr}, MetalPtr{pWi8.gpu_addr}, 3072u, 3072u);
  });
  double t_unp_12x3 = bench_ms("unpack_t5p5_i8 12288x3072", 10, [&](MetalBurstBuilder& b) {
    (void)b.push_args(*ctx.kern("k_dory2_unpack_t5p5_i8"), ((3072u >> 4u) + 15u) / 16u, 12288u >> 4u, 1u, 256u, 1u, 1u, true, err,
                      MetalPtr{pTiles.gpu_addr}, MetalPtr{pWi8.gpu_addr}, 12288u, 3072u);
  });
  (void)t_unp_3x3;
  (void)t_unp_12x3;
  double t_i8_133_3x3 = bench_ms("gemm_i8_amx M=133 N=3072 K=3072 (pre-unp)", 10, [&](MetalBurstBuilder& b) {
    (void)b.push_args(*ctx.kern("k_dory2_gemm_i8_amx"), (3072u + 63u) / 64u, (133u + 63u) / 64u, 1u, 256u, 1u, 1u, true, err,
                      MetalPtr{pWi8.gpu_addr}, MetalPtr{pSeff.gpu_addr},
                      MetalPtr{pXq8.gpu_addr}, MetalPtr{pXds.gpu_addr}, MetalPtr{0},
                      MetalPtr{pY.gpu_addr}, 3072u, 3072u, 133u, 0u, 0u, 0u);
  });
  (void)bench_ms("gemm_i8_amx M=347 N=3072 K=3072 (pre-unp)", 10, [&](MetalBurstBuilder& b) {
    (void)b.push_args(*ctx.kern("k_dory2_gemm_i8_amx"), (3072u + 63u) / 64u, (347u + 63u) / 64u, 1u, 256u, 1u, 1u, true, err,
                      MetalPtr{pWi8.gpu_addr}, MetalPtr{pSeff.gpu_addr},
                      MetalPtr{pXq8.gpu_addr}, MetalPtr{pXds.gpu_addr}, MetalPtr{0},
                      MetalPtr{pY.gpu_addr}, 3072u, 3072u, 347u, 0u, 0u, 0u);
  });
  (void)bench_ms("gemm_i8_amx M=1530 N=3072 K=3072 (pre-unp)", 3, [&](MetalBurstBuilder& b) {
    (void)b.push_args(*ctx.kern("k_dory2_gemm_i8_amx"), (3072u + 63u) / 64u, (1530u + 63u) / 64u, 1u, 256u, 1u, 1u, true, err,
                      MetalPtr{pWi8.gpu_addr}, MetalPtr{pSeff.gpu_addr},
                      MetalPtr{pXq8.gpu_addr}, MetalPtr{pXds.gpu_addr}, MetalPtr{0},
                      MetalPtr{pY.gpu_addr}, 3072u, 3072u, 1530u, 0u, 0u, 0u);
  });
  double t_i8_2048_3x3 = bench_ms("gemm_i8_amx M=2048 N=3072 K=3072 (pre-unp)", 3, [&](MetalBurstBuilder& b) {
    (void)b.push_args(*ctx.kern("k_dory2_gemm_i8_amx"), (3072u + 63u) / 64u, (2048u + 63u) / 64u, 1u, 256u, 1u, 1u, true, err,
                      MetalPtr{pWi8.gpu_addr}, MetalPtr{pSeff.gpu_addr},
                      MetalPtr{pXq8.gpu_addr}, MetalPtr{pXds.gpu_addr}, MetalPtr{0},
                      MetalPtr{pY.gpu_addr}, 3072u, 3072u, 2048u, 0u, 0u, 0u);
  });
  double t_i8_2048_12x3 = bench_ms("gemm_i8_amx M=2048 N=12288 K=3072 (pre-unp)", 2, [&](MetalBurstBuilder& b) {
    (void)b.push_args(*ctx.kern("k_dory2_gemm_i8_amx"), (12288u + 63u) / 64u, (2048u + 63u) / 64u, 1u, 256u, 1u, 1u, true, err,
                      MetalPtr{pWi8.gpu_addr}, MetalPtr{pSeff.gpu_addr},
                      MetalPtr{pXq8.gpu_addr}, MetalPtr{pXds.gpu_addr}, MetalPtr{0},
                      MetalPtr{pY.gpu_addr}, 12288u, 3072u, 2048u, 0u, 0u, 0u);
  });
  double t_i8_2048_3x12 = bench_ms("gemm_i8_amx M=2048 N=3072 K=12288 (pre-unp)", 2, [&](MetalBurstBuilder& b) {
    (void)b.push_args(*ctx.kern("k_dory2_gemm_i8_amx"), (3072u + 63u) / 64u, (2048u + 63u) / 64u, 1u, 256u, 1u, 1u, true, err,
                      MetalPtr{pWi8.gpu_addr}, MetalPtr{pSeff.gpu_addr},
                      MetalPtr{pXq8.gpu_addr}, MetalPtr{pXds.gpu_addr}, MetalPtr{0},
                      MetalPtr{pY.gpu_addr}, 3072u, 12288u, 2048u, 0u, 0u, 0u);
  });
  (void)t_i8_133_3x3;
  (void)t_i8_2048_3x3;
  (void)t_i8_2048_12x3;
  (void)t_i8_2048_3x12;
  (void)bench_ms("gemm_fitq2_gen(t5p5 exact) M=2048 N=3072 K=3072", 3, [&](MetalBurstBuilder& b) {
    (void)b.push_args(*ctx.kern("k_dory2_gemm_fitq2_gen"), (3072u + 63u) / 64u, (2048u + 63u) / 64u, 1u, 256u, 1u, 1u, true, err,
                      MetalPtr{pTiles.gpu_addr}, MetalPtr{pSeff.gpu_addr},
                      MetalPtr{pXq8.gpu_addr}, MetalPtr{pXds.gpu_addr}, MetalPtr{0},
                      MetalPtr{pY.gpu_addr}, 3072u, 3072u, 2048u, 0u, 0u, 5u, 45.0f, 0u);
  });

  (void)bench_ms("gemm_q8_0 M=133 N=3072 K=3072", 10, [&](MetalBurstBuilder& b) {
    (void)b.push_args(*ctx.kern("k_dory2_gemm_q8_0"), (3072u + 63u) / 64u, (133u + 63u) / 64u, 1u, 256u, 1u, 1u, true, err,
                      MetalPtr{pWq8.gpu_addr}, MetalPtr{pWd.gpu_addr},
                      MetalPtr{pXq8.gpu_addr}, MetalPtr{pXd.gpu_addr}, MetalPtr{0},
                      MetalPtr{pY.gpu_addr}, 133u, 3072u, 3072u, 0u, 0u, 0u);
  });
  (void)bench_ms("gemm_q8_0 M=2048 N=3072 K=3072", 3, [&](MetalBurstBuilder& b) {
    (void)b.push_args(*ctx.kern("k_dory2_gemm_q8_0"), (3072u + 63u) / 64u, (2048u + 63u) / 64u, 1u, 256u, 1u, 1u, true, err,
                      MetalPtr{pWq8.gpu_addr}, MetalPtr{pWd.gpu_addr},
                      MetalPtr{pXq8.gpu_addr}, MetalPtr{pXd.gpu_addr}, MetalPtr{0},
                      MetalPtr{pY.gpu_addr}, 2048u, 3072u, 3072u, 0u, 0u, 0u);
  });
  (void)bench_ms("gemm_bf16 M=133 N=3072 K=3072", 10, [&](MetalBurstBuilder& b) {
    (void)b.push_args(*ctx.kern("k_dory2_gemm_bf16"), (3072u + 63u) / 64u, (133u + 63u) / 64u, 1u, 256u, 1u, 1u, true, err,
                      MetalPtr{pWbf16.gpu_addr}, MetalPtr{pX.gpu_addr}, MetalPtr{0},
                      MetalPtr{pY.gpu_addr}, 133u, 3072u, 3072u, 0u, 0u, 0u);
  });
  (void)bench_ms("gemm_bf16 M=2048 N=3072 K=3072", 3, [&](MetalBurstBuilder& b) {
    (void)b.push_args(*ctx.kern("k_dory2_gemm_bf16"), (3072u + 63u) / 64u, (2048u + 63u) / 64u, 1u, 256u, 1u, 1u, true, err,
                      MetalPtr{pWbf16.gpu_addr}, MetalPtr{pX.gpu_addr}, MetalPtr{0},
                      MetalPtr{pY.gpu_addr}, 2048u, 3072u, 3072u, 0u, 0u, 0u);
  });

  double t_conv_133 = bench_ms("gdp_conv1d_silu T=133 B=1", 20, [&](MetalBurstBuilder& b) {
    (void)b.push_args(*ctx.kern("k_dory2_gdp_conv1d_silu"), (pCh + 255u) / 256u, 1u, 1u, 256u, 1u, 1u, true, err,
                      MetalPtr{pRaw.gpu_addr}, MetalPtr{pConvW.gpu_addr},
                      MetalPtr{pConvSt.gpu_addr}, MetalPtr{pConvOut.gpu_addr}, pT, pCh);
  });
  double t_conv_133_b16 = bench_ms("gdp_conv1d_silu_packed T=133 B=16 (1 disp)", 10, [&](MetalBurstBuilder& b) {
    (void)b.push_args(*ctx.kern("k_dory2_gdp_conv1d_silu_packed"), (pCh + 255u) / 256u, 16u, 1u, 256u, 1u, 1u, true, err,
                      MetalPtr{pRaw.gpu_addr}, MetalPtr{pConvW.gpu_addr},
                      MetalPtr{pCPtrs.gpu_addr}, MetalPtr{pSlices.gpu_addr},
                      MetalPtr{pConvOut.gpu_addr}, 0u, 16u, pCh);
  });
  double t_scan_133_b1 = bench_ms("gdp_scan T=133 B=1 (128-thr, 7-bar)", 20, [&](MetalBurstBuilder& b) {
    (void)b.push_args(*ctx.kern("k_dory2_gdp_scan"), 96u, 1u, 1u, 128u, 1u, 1u, true, err,
                      MetalPtr{pQn.gpu_addr}, MetalPtr{pKn.gpu_addr}, MetalPtr{pConvOut.gpu_addr},
                      MetalPtr{pDec.gpu_addr}, MetalPtr{pBet.gpu_addr},
                      MetalPtr{pGdpS.gpu_addr}, MetalPtr{pRo.gpu_addr}, pT, pCh);
  });
  double t_scan_133_b16_pk = bench_ms("gdp_scan_packed T=133 B=16 (1 disp, 128-thr)", 5, [&](MetalBurstBuilder& b) {
    (void)b.push_args(*ctx.kern("k_dory2_gdp_scan_packed"), 96u, 16u, 1u, 128u, 1u, 1u, true, err,
                      MetalPtr{pQn.gpu_addr}, MetalPtr{pKn.gpu_addr}, MetalPtr{pConvOut.gpu_addr},
                      MetalPtr{pDec.gpu_addr}, MetalPtr{pBet.gpu_addr},
                      MetalPtr{pSPtrs.gpu_addr}, MetalPtr{pSlices.gpu_addr},
                      MetalPtr{pRo.gpu_addr}, 0u, 16u, pCh);
  });
  double t_fa2_133 = bench_ms("gqa_prefill_fa2 T=133 pos=0", 20, [&](MetalBurstBuilder& b) {
    (void)b.push_args(*ctx.kern("k_dory2_gqa_prefill_fa2"), 8u, (pT + 15u) / 16u, 1u, 192u, 1u, 1u, true, err,
                      MetalPtr{pQ.gpu_addr}, MetalPtr{pKc.gpu_addr}, MetalPtr{pVc.gpu_addr},
                      MetalPtr{pRo.gpu_addr}, pT, 0u);
  });

  // Extrapolated 4-loop (124 layer visits: 56 GDP, 15 FullAttn, 53 MLP) budget
  const double c1_lin_est = (324.3 + 40.0 + 4.0) * t_t5p5_133_3x3 + 53.0 * (t_t5p5_133_12x3 + t_t5p5_133_3x12);
  const double c1_gdp_est = 56.0 * (t_conv_133 + t_scan_133_b1);
  const double c1_fa2_est = 15.0 * t_fa2_133;
  const double c1_prep_est = 177.0 * t_prep_133_3k + 53.0 * t_prep_133_12k;
  const double c16_lin_est = (324.3 + 40.0 + 4.0) * t_t5p5_2048_3x3 + 53.0 * (t_t5p5_2048_12x3 + t_t5p5_2048_3x12);
  const double c16_gdp_est = 56.0 * (t_conv_133_b16 + t_scan_133_b16_pk);
  std::printf("\n--- Extrapolated 4-Loop (124-layer) Budget on %s ---\n", ctx.dev.device_name().c_str());
  std::printf("  C=1  (M=133):  T5P5_GEMM=%.1f ms  GDP_scan+conv=%.1f ms  FA2=%.1f ms  prep_x=%.1f ms  SUM=%.1f ms\n",
              c1_lin_est, c1_gdp_est, c1_fa2_est, c1_prep_est, c1_lin_est + c1_gdp_est + c1_fa2_est + c1_prep_est);
  std::printf("  C=16 (M=2048): T5P5_GEMM=%.1f ms  GDP_scan+conv=%.1f ms  prep_x=%.1f ms  SUM=%.1f ms (%.1f ms/dec)\n",
              c16_lin_est, c16_gdp_est, 177.0 * t_prep_2048_3k,
              c16_lin_est + c16_gdp_est + 177.0 * t_prep_2048_3k,
              (c16_lin_est + c16_gdp_est + 177.0 * t_prep_2048_3k) / 16.0);
  return 0;
}
