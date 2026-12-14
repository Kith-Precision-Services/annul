// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// Clean-room unit tests for Apple Silicon Catalyst-Metal runtime:
//   1. MetalDevice init, unified memory & capabilities
//   2. MetalUmaAlloc & UmaSlabArena (make_metal_uma_ops) host_ptr + gpuAddress
//   3. MetalModule runtime MSL 3.1 compilation (inline + directory with metal_common.metal)
//   4. MetalArgPacker byte-for-byte ABI lockstep (including FusedQ8Slabs6 == 152 B)
//   5. MetalBurstBuilder concurrent dispatches + MTLBarrierScopeBuffers hazard barrier
//   6. PrebakedMetalSequence async replay + synchronize
//   7. Native hardware simdgroup_half8x8 and simdgroup_bfloat8x8 8x8 matmul verification

#include "kps/keel/catalyst_metal_runtime.hpp"
#include "kps/keel/vellum_hip_arena.hpp"
#include "kps/keel/vellum_hip_engine.hpp"
#include "kps/keel/vellum_hip_gemm_moe.hpp"

#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace {

using namespace kps::keel::catalyst_metal;
using namespace kps::keel::hip_arena;
using kps::keel::hip_gemm_moe::hip_kernels::FusedGemvSlabs6;
using kps::keel::hip_gemm_moe::hip_kernels::FusedQ8Slabs6;

uint16_t f32_to_bf16_rne(float f) noexcept {
  uint32_t bits = 0u;
  std::memcpy(&bits, &f, sizeof(bits));
  const uint32_t lsb = (bits >> 16u) & 1u;
  bits += 0x7fffu + lsb;
  return static_cast<uint16_t>(bits >> 16u);
}

uint16_t f32_to_f16_simple(float f) noexcept {
  // Exact conversion for small integers and halves used in matmul tests.
  uint32_t bits = 0u;
  std::memcpy(&bits, &f, sizeof(bits));
  const uint32_t sign = (bits >> 16u) & 0x8000u;
  const int32_t exp = static_cast<int32_t>((bits >> 23u) & 0xffu) - 127;
  const uint32_t mant = bits & 0x7fffffu;
  if (exp < -14) return static_cast<uint16_t>(sign);
  const uint32_t h_exp = static_cast<uint32_t>(exp + 15) << 10u;
  const uint32_t h_mant = mant >> 13u;
  return static_cast<uint16_t>(sign | h_exp | h_mant);
}

const char* kTestMslSource = R"MSL(
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

struct MetalFusedQ8Slabs6 {
  device const uchar* w[6];
  device float*       y[6];
  int                 n[6];
  int                 off[7];
};

struct ScaleArgs {
  device const float* src;
  device float*       dst;
  int                 n;
  float               scale;
};

kernel void k_test_scale_f32(
    constant ScaleArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]) {
  const int i = int(tgid.x) * 64 + int(tid);
  if (i < a.n) {
    a.dst[i] = a.src[i] * a.scale;
  }
}

struct AddArgs {
  device const float* x;
  device const float* y;
  device float*       out;
  int                 n;
};

kernel void k_test_add_f32(
    constant AddArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]) {
  const int i = int(tgid.x) * 64 + int(tid);
  if (i < a.n) {
    a.out[i] = a.x[i] + a.y[i];
  }
}

struct SlabAbiArgs {
  MetalFusedQ8Slabs6 slabs;
  device uint*       meta_out;
  int                active_slabs;
};

kernel void k_test_slabs6_abi(
    constant SlabAbiArgs& a [[buffer(0)]],
    uint tid [[thread_index_in_threadgroup]]) {
  if (tid != 0u) return;
  a.meta_out[0] = uint(sizeof(MetalFusedQ8Slabs6));
  a.meta_out[1] = uint(alignof(MetalFusedQ8Slabs6));
  a.meta_out[2] = uint(a.active_slabs);
  a.meta_out[3] = uint(a.slabs.off[a.active_slabs]);
  for (int s = 0; s < a.active_slabs; ++s) {
    const float wv = float(a.slabs.w[s][0]);
    a.slabs.y[s][0] = wv + float(a.slabs.n[s]);
  }
}

struct Matmul8x8Args {
  device const half* a_ptr;
  device const half* b_ptr;
  device float*      c_ptr;
};

kernel void k_test_simdgroup_half8x8(
    constant Matmul8x8Args& a [[buffer(0)]]) {
  simdgroup_half8x8 ma;
  simdgroup_half8x8 mb;
  simdgroup_float8x8 mc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_load(ma, a.a_ptr, 8);
  simdgroup_load(mb, a.b_ptr, 8);
  simdgroup_multiply_accumulate(mc, ma, mb, mc);
  simdgroup_store(mc, a.c_ptr, 8);
}

struct Bf16Matmul8x8Args {
  device const bfloat* a_ptr;
  device const bfloat* b_ptr;
  device float*        c_ptr;
};

kernel void k_test_simdgroup_bfloat8x8(
    constant Bf16Matmul8x8Args& a [[buffer(0)]]) {
  simdgroup_bfloat8x8 ma;
  simdgroup_bfloat8x8 mb;
  simdgroup_float8x8 mc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_load(ma, a.a_ptr, 8);
  simdgroup_load(mb, a.b_ptr, 8);
  simdgroup_multiply_accumulate(mc, ma, mb, mc);
  simdgroup_store(mc, a.c_ptr, 8);
}
)MSL";

void test_packer_layout() {
  static_assert(sizeof(FusedQ8Slabs6) == 152u);
  static_assert(alignof(FusedQ8Slabs6) == 8u);
  static_assert(sizeof(FusedGemvSlabs6) == 152u);
  static_assert(alignof(FusedGemvSlabs6) == 8u);

  MetalArgPacker p;
  void* ptr1 = reinterpret_cast<void*>(static_cast<uintptr_t>(0x1122334455667788ull));
  void* ptr2 = nullptr;
  const int32_t n = 42;
  const float s = 2.5f;
  p.pack_all(ptr1, ptr2, n, s);
  assert(p.size() == 24u);

  uint64_t r1 = 0, r2 = 1;
  int32_t rn = 0;
  float rs = 0.0f;
  std::memcpy(&r1, p.data() + 0u, 8u);
  std::memcpy(&r2, p.data() + 8u, 8u);
  std::memcpy(&rn, p.data() + 16u, 4u);
  std::memcpy(&rs, p.data() + 20u, 4u);
  assert(r1 == 0x1122334455667788ull);
  assert(r2 == 0ull);
  assert(rn == 42);
  assert(rs == 2.5f);

  // Verify trailing padding to 8 bytes when pointer + single int32 are packed.
  p.pack_all(ptr1, n);
  assert(p.size() == 16u);
}

void test_device_arena_burst_and_simdgroup() {
  MetalDevice dev;
  std::string err;
  assert(dev.init(0, err));
  assert(dev.is_initialized());
  assert(!dev.device_name().empty());
  assert(dev.recommended_max_working_set_bytes() > 0u);
  assert(dev.max_buffer_bytes() > 0u);
  assert(dev.max_threadgroup_memory_bytes() >= 16384u);
  assert(dev.simd_width() == 32u);

  std::printf("[catalyst_metal_runtime_test] device='%s' arch='%s' unified=%d "
              "working_set=%.2f GiB max_buf=%.2f GiB tg_mem=%u B\n",
              dev.device_name().c_str(),
              dev.arch_name().c_str(),
              dev.has_unified_memory() ? 1 : 0,
              static_cast<double>(dev.recommended_max_working_set_bytes()) / (1024.0 * 1024.0 * 1024.0),
              static_cast<double>(dev.max_buffer_bytes()) / (1024.0 * 1024.0 * 1024.0),
              dev.max_threadgroup_memory_bytes());

  // 1. Compile inline MSL 3.1 kernels.
  MetalModule mod;
  assert(mod.load_from_source(dev, kTestMslSource, "inline_test.metal", err));
  assert(mod.valid());
  assert(mod.kernel_count() == 5u);

  const MetalKernelInfo* k_scale = nullptr;
  const MetalKernelInfo* k_add = nullptr;
  const MetalKernelInfo* k_slabs = nullptr;
  const MetalKernelInfo* k_h8x8 = nullptr;
  const MetalKernelInfo* k_bf8x8 = nullptr;
  assert(mod.resolve("k_test_scale_f32", k_scale, err));
  assert(mod.resolve("k_test_add_f32", k_add, err));
  assert(mod.resolve("k_test_slabs6_abi", k_slabs, err));
  assert(mod.resolve("k_test_simdgroup_half8x8", k_h8x8, err));
  assert(mod.resolve("k_test_simdgroup_bfloat8x8", k_bf8x8, err));
  assert(k_scale->thread_execution_width == 32u);

  // 2. Allocate slabs through UmaSlabArena + make_metal_uma_ops.
  {
    UmaSlabArenaConfig cfg{};
    cfg.slab_bytes = 64u * 1024u;
    cfg.max_total_bytes = 4u * 1024u * 1024u;
    cfg.coherent_uma = true;
    UmaSlabArena arena(cfg, make_metal_uma_ops(dev));

    constexpr int32_t kN = 1024;
    auto s_in = arena.allocate(static_cast<size_t>(kN) * sizeof(float));
    auto s_a = arena.allocate(static_cast<size_t>(kN) * sizeof(float));
    auto s_b = arena.allocate(static_cast<size_t>(kN) * sizeof(float));
    auto s_out = arena.allocate(static_cast<size_t>(kN) * sizeof(float));
    assert(s_in && s_a && s_b && s_out);
    assert(s_in->host_ptr != nullptr && s_in->dev_ptr != nullptr);
    assert(dev.active_slab_count() >= 1u);

    auto* h_in = static_cast<float*>(s_in->host_ptr);
    for (int32_t i = 0; i < kN; ++i) {
      h_in[i] = static_cast<float>(i) * 0.25f - 10.0f;
    }

    // 3. Concurrent dispatches (scale x2 and scale x3) followed by barrier + add!
    MetalBurstBuilder burst(dev);
    const uint32_t gx = static_cast<uint32_t>((kN + 63) / 64);
    assert(burst.push_args(
        *k_scale, gx, 1, 1, 64, 1, 1, /*barrier=*/false, err,
        static_cast<const float*>(s_in->dev_ptr),
        static_cast<float*>(s_a->dev_ptr), kN, 2.0f));
    assert(burst.push_args(
        *k_scale, gx, 1, 1, 64, 1, 1, /*barrier=*/false, err,
        static_cast<const float*>(s_in->dev_ptr),
        static_cast<float*>(s_b->dev_ptr), kN, 3.0f));
    assert(burst.push_args(
        *k_add, gx, 1, 1, 64, 1, 1, /*barrier=*/true, err,
        static_cast<const float*>(s_a->dev_ptr),
        static_cast<const float*>(s_b->dev_ptr),
        static_cast<float*>(s_out->dev_ptr), kN));
    assert(burst.dispatch_count() == 3u);
    assert(burst.submit_and_wait(err));

    const auto* h_out = static_cast<const float*>(s_out->host_ptr);
    for (int32_t i = 0; i < kN; ++i) {
      const float expected = h_in[i] * 5.0f;
      assert(std::fabs(h_out[i] - expected) < 1e-4f);
    }

    // 4. Verify PrebakedMetalSequence async replay + synchronize.
    PrebakedMetalSequence seq{};
    MetalArgPacker pk;
    pk.pack_all(static_cast<const float*>(s_in->dev_ptr),
                static_cast<float*>(s_a->dev_ptr), kN, 4.0f);
    seq.dispatches.push_back(MetalDispatch{
        k_scale, gx, 1, 1, 64, 1, 1,
        static_cast<uint32_t>(seq.arg_blob.size()),
        static_cast<uint32_t>(pk.size()),
        false});
    seq.arg_blob.insert(seq.arg_blob.end(), pk.data(), pk.data() + pk.size());

    pk.pack_all(static_cast<const float*>(s_a->dev_ptr),
                static_cast<const float*>(s_b->dev_ptr),
                static_cast<float*>(s_out->dev_ptr), kN);
    seq.dispatches.push_back(MetalDispatch{
        k_add, gx, 1, 1, 64, 1, 1,
        static_cast<uint32_t>(seq.arg_blob.size()),
        static_cast<uint32_t>(pk.size()),
        true});
    seq.arg_blob.insert(seq.arg_blob.end(), pk.data(), pk.data() + pk.size());

    assert(dev.replay_sequence(seq, /*wait_completion=*/false, err));
    assert(dev.synchronize(err));
    for (int32_t i = 0; i < kN; ++i) {
      const float expected = h_in[i] * 7.0f;
      assert(std::fabs(h_out[i] - expected) < 1e-4f);
    }

    // 5. Verify FusedQ8Slabs6 C++ <-> MSL struct ABI lockstep on live GPU.
    auto s_w0 = arena.allocate(256u);
    auto s_w1 = arena.allocate(256u);
    auto s_y0 = arena.allocate(256u);
    auto s_y1 = arena.allocate(256u);
    auto s_meta = arena.allocate(256u);
    assert(s_w0 && s_w1 && s_y0 && s_y1 && s_meta);
    s_w0->host_bytes()[0] = 17u;
    s_w1->host_bytes()[0] = 29u;

    FusedQ8Slabs6 slabs{};
    slabs.w[0] = static_cast<const uint8_t*>(s_w0->dev_ptr);
    slabs.w[1] = static_cast<const uint8_t*>(s_w1->dev_ptr);
    slabs.y[0] = static_cast<float*>(s_y0->dev_ptr);
    slabs.y[1] = static_cast<float*>(s_y1->dev_ptr);
    slabs.n[0] = 100;
    slabs.n[1] = 200;
    slabs.off[0] = 0;
    slabs.off[1] = 100;
    slabs.off[2] = 300;

    assert(burst.push_args(
        *k_slabs, 1, 1, 1, 32, 1, 1, /*barrier=*/true, err,
        slabs, static_cast<uint32_t*>(s_meta->dev_ptr), int32_t{2}));
    assert(burst.submit_and_wait(err));

    const auto* h_meta = static_cast<const uint32_t*>(s_meta->host_ptr);
    assert(h_meta[0] == sizeof(FusedQ8Slabs6));
    assert(h_meta[1] == alignof(FusedQ8Slabs6));
    assert(h_meta[2] == 2u);
    assert(h_meta[3] == 300u);
    assert(std::fabs(*static_cast<const float*>(s_y0->host_ptr) - 117.0f) < 1e-4f);
    assert(std::fabs(*static_cast<const float*>(s_y1->host_ptr) - 229.0f) < 1e-4f);

    // 6. Verify native simdgroup_half8x8 and simdgroup_bfloat8x8 8x8 matrix multiply.
    auto s_ma_f16 = arena.allocate(64u * sizeof(uint16_t));
    auto s_mb_f16 = arena.allocate(64u * sizeof(uint16_t));
    auto s_mc_f16 = arena.allocate(64u * sizeof(float));
    auto s_ma_bf16 = arena.allocate(64u * sizeof(uint16_t));
    auto s_mb_bf16 = arena.allocate(64u * sizeof(uint16_t));
    auto s_mc_bf16 = arena.allocate(64u * sizeof(float));
    assert(s_ma_f16 && s_mb_f16 && s_mc_f16 && s_ma_bf16 && s_mb_bf16 && s_mc_bf16);

    float ref_a[64]{}, ref_b[64]{}, ref_c[64]{};
    auto* ha_f16 = static_cast<uint16_t*>(s_ma_f16->host_ptr);
    auto* hb_f16 = static_cast<uint16_t*>(s_mb_f16->host_ptr);
    auto* ha_bf = static_cast<uint16_t*>(s_ma_bf16->host_ptr);
    auto* hb_bf = static_cast<uint16_t*>(s_mb_bf16->host_ptr);
    for (int r = 0; r < 8; ++r) {
      for (int c = 0; c < 8; ++c) {
        const float va = static_cast<float>((r * 3 + c) % 7 - 3) * 0.5f;
        const float vb = static_cast<float>((r + c * 5) % 5 - 2) * 0.5f;
        ref_a[r * 8 + c] = va;
        ref_b[r * 8 + c] = vb;
        ha_f16[r * 8 + c] = f32_to_f16_simple(va);
        hb_f16[r * 8 + c] = f32_to_f16_simple(vb);
        ha_bf[r * 8 + c] = f32_to_bf16_rne(va);
        hb_bf[r * 8 + c] = f32_to_bf16_rne(vb);
      }
    }
    for (int r = 0; r < 8; ++r) {
      for (int c = 0; c < 8; ++c) {
        float acc = 0.0f;
        for (int k = 0; k < 8; ++k) acc += ref_a[r * 8 + k] * ref_b[k * 8 + c];
        ref_c[r * 8 + c] = acc;
      }
    }

    assert(burst.push_args(
        *k_h8x8, 1, 1, 1, 32, 1, 1, /*barrier=*/false, err,
        s_ma_f16->dev_ptr, s_mb_f16->dev_ptr, s_mc_f16->dev_ptr));
    assert(burst.push_args(
        *k_bf8x8, 1, 1, 1, 32, 1, 1, /*barrier=*/false, err,
        s_ma_bf16->dev_ptr, s_mb_bf16->dev_ptr, s_mc_bf16->dev_ptr));
    assert(burst.submit_and_wait(err));

    const auto* hc_f16 = static_cast<const float*>(s_mc_f16->host_ptr);
    const auto* hc_bf = static_cast<const float*>(s_mc_bf16->host_ptr);
    for (int i = 0; i < 64; ++i) {
      assert(std::fabs(hc_f16[i] - ref_c[i]) < 1e-3f);
      assert(std::fabs(hc_bf[i] - ref_c[i]) < 1e-3f);
    }

    arena.release_all();
    assert(dev.active_slab_count() == 0u);
  }

  // 7. Test load_directory with metal_common.metal + two module files.
  {
    const auto tmp_dir = std::filesystem::temp_directory_path() / "annul_catalyst_metal_dir_test";
    std::error_code ec;
    std::filesystem::remove_all(tmp_dir, ec);
    std::filesystem::create_directories(tmp_dir, ec);
    {
      std::ofstream f(tmp_dir / "metal_common.metal");
      f << "#include <metal_stdlib>\nusing namespace metal;\n"
           "inline float helper_mul2(float x) { return x * 2.0f; }\n";
    }
    {
      std::ofstream f(tmp_dir / "mod_a.metal");
      f << "struct ModAArgs { device float* out; float v; };\n"
           "kernel void k_dir_a(constant ModAArgs& a [[buffer(0)]], uint tid [[thread_index_in_threadgroup]]) {\n"
           "  if (tid == 0u) a.out[0] = helper_mul2(a.v);\n"
           "}\n";
    }
    {
      std::ofstream f(tmp_dir / "mod_b.metal");
      f << "struct ModBArgs { device float* out; float v; };\n"
           "kernel void k_dir_b(constant ModBArgs& a [[buffer(0)]], uint tid [[thread_index_in_threadgroup]]) {\n"
           "  if (tid == 0u) a.out[1] = helper_mul2(a.v) + 1.0f;\n"
           "}\n";
    }

    MetalModule dir_mod;
    assert(dir_mod.load_directory(dev, tmp_dir.string(), err));
    assert(dir_mod.kernel_count() == 2u);
    const MetalKernelInfo* ka = nullptr;
    const MetalKernelInfo* kb = nullptr;
    assert(dir_mod.resolve("k_dir_a", ka, err));
    assert(dir_mod.resolve("k_dir_b", kb, err));

    MetalUmaAlloc buf{};
    assert(dev.alloc_shared(256u, buf, err));
    MetalBurstBuilder burst(dev);
    assert(burst.push_args(*ka, 1, 1, 1, 32, 1, 1, false, err, buf.dev_ptr, 11.0f));
    assert(burst.push_args(*kb, 1, 1, 1, 32, 1, 1, false, err, buf.dev_ptr, 15.0f));
    assert(burst.submit_and_wait(err));
    const auto* out = static_cast<const float*>(buf.host_ptr);
    assert(std::fabs(out[0] - 22.0f) < 1e-4f);
    assert(std::fabs(out[1] - 31.0f) < 1e-4f);
    dev.free_shared(buf);
    std::filesystem::remove_all(tmp_dir, ec);
  }

  // 8. Verify full production keel/src/metal/ directory compile & kernel table resolve + live GPU argmax & SoloSpec!
  {
    MetalModule prod_mod;
    assert(prod_mod.load_default_directory(dev, err));
    assert(prod_mod.kernel_count() >= 109u);
    kps::keel::detail::CatalystKernelTable kt{};
    assert(kt.resolve_all(prod_mod, err));
    assert(kt.row_argmax_f32 != nullptr);
    assert(kt.solospec_embed_bf16 != nullptr);
    assert(kt.solospec_embed_q8_0 != nullptr);
    assert(kt.shortconv4_solospec_f32 != nullptr);
    assert(kt.solospec_shared_route_f32 != nullptr);
    assert(kt.solospec_topk_f32 != nullptr);
    assert(kt.solospec_kv_copy_f16 != nullptr);
    assert(kt.solospec_kv_copy_tq4 != nullptr);
    assert(kt.solospec_kv_copy_tq8 != nullptr);
    assert(kt.flash_attn_solospec_split_part_f16 != nullptr);
    assert(kt.flash_attn_solospec_split_part_tq4 != nullptr);
    assert(kt.flash_attn_solospec_split_part_tq8 != nullptr);

    // Live Apple Silicon Metal GPU test of k_metal_row_argmax_f32:
    // Tests unaligned row stride (1026 -> row 1 is 8B not 16B aligned!), NaN/Inf skip,
    // all-negative row, and smallest-ID tie-break across 3 rows.
    const int32_t n_rows = 3;
    const int32_t row_stride = 1026;
    const int32_t vocab_unpadded = 1025;
    MetalUmaAlloc log_buf{};
    MetalUmaAlloc out_buf{};
    assert(dev.alloc_shared(static_cast<size_t>(n_rows * row_stride) * sizeof(float), log_buf, err));
    assert(dev.alloc_shared(static_cast<size_t>(n_rows) * sizeof(int32_t), out_buf, err));
    auto* lp = static_cast<float*>(log_buf.host_ptr);
    for (int32_t i = 0; i < n_rows * row_stride; ++i) lp[i] = -50.0f;
    // Row 0 (16B aligned): tie at 7.5 between id=513 and id=900, plus NaN at id=10, plus huge padded tail at 1025.
    lp[0 * row_stride + 10] = std::numeric_limits<float>::quiet_NaN();
    lp[0 * row_stride + 513] = 7.5f;
    lp[0 * row_stride + 900] = 7.5f;
    lp[0 * row_stride + 1025] = 999.0f;  // padded beyond vocab_unpadded: must be ignored!
    // Row 1 (8B aligned, exercises scalar path): peak at id=1024 (-2.5f among -50.0f), +Inf at id=3 ignored.
    lp[1 * row_stride + 3] = std::numeric_limits<float>::infinity();
    lp[1 * row_stride + 1024] = -2.5f;
    // Row 2 (16B aligned): peak at id=0 (-10.0f).
    lp[2 * row_stride + 0] = -10.0f;

    MetalBurstBuilder burst(dev);
    assert(burst.push_args(*kt.row_argmax_f32, static_cast<uint32_t>(n_rows), 1, 1, 256, 1, 1, false, err,
                           log_buf.dev_ptr, out_buf.dev_ptr, n_rows, row_stride, vocab_unpadded));
    assert(burst.submit_and_wait(err));
    const auto* ids = static_cast<const int32_t*>(out_buf.host_ptr);
    assert(ids[0] == 513);
    assert(ids[1] == 1024);
    assert(ids[2] == 0);

    // 8b. Live GPU test of k_metal_solospec_topk_f32 on the same logits buffer (NaN/Inf/tie/padding).
    {
      const int32_t K = 4;
      MetalUmaAlloc top1_buf{}, ctok_buf{}, clp_buf{};
      assert(dev.alloc_shared(static_cast<size_t>(n_rows) * sizeof(int32_t), top1_buf, err));
      assert(dev.alloc_shared(static_cast<size_t>(n_rows * K) * sizeof(int32_t), ctok_buf, err));
      assert(dev.alloc_shared(static_cast<size_t>(n_rows * K) * sizeof(float), clp_buf, err));
      assert(burst.push_args(*kt.solospec_topk_f32, static_cast<uint32_t>(n_rows), 1, 1, 256, 1, 1, true, err,
                             log_buf.dev_ptr, n_rows, row_stride, vocab_unpadded, K,
                             top1_buf.dev_ptr, ctok_buf.dev_ptr, clp_buf.dev_ptr));
      assert(burst.submit_and_wait(err));
      const auto* t1 = static_cast<const int32_t*>(top1_buf.host_ptr);
      const auto* ct = static_cast<const int32_t*>(ctok_buf.host_ptr);
      const auto* clp = static_cast<const float*>(clp_buf.host_ptr);
      assert(t1[0] == 513 && ct[0] == 513 && ct[1] == 900);
      assert(std::fabs(clp[0] - (-std::log(2.0f))) < 1e-3f);
      assert(std::fabs(clp[1] - (-std::log(2.0f))) < 1e-3f);
      assert(t1[1] == 1024 && ct[K + 0] == 1024 && std::fabs(clp[K + 0]) < 1e-3f);
      assert(t1[2] == 0 && ct[2 * K + 0] == 0 && std::fabs(clp[2 * K + 0]) < 1e-3f);
      dev.free_shared(clp_buf);
      dev.free_shared(ctok_buf);
      dev.free_shared(top1_buf);
    }

    // 8c. Live GPU test of k_metal_solospec_shared_route_f32 across 300 experts (> 256).
    {
      const int32_t B = 4;
      const int32_t n_exp = 300;
      const int32_t top_k = 6;
      MetalUmaAlloc rlog_buf{}, rbias_buf{}, span_buf{}, tid_buf{}, tw_buf{};
      assert(dev.alloc_shared(static_cast<size_t>(B * n_exp) * sizeof(float), rlog_buf, err));
      assert(dev.alloc_shared(static_cast<size_t>(n_exp) * sizeof(float), rbias_buf, err));
      assert(dev.alloc_shared(sizeof(kps::keel::hip_ops::ShortConvSpanDesc), span_buf, err));
      assert(dev.alloc_shared(static_cast<size_t>(B * top_k) * sizeof(int32_t), tid_buf, err));
      assert(dev.alloc_shared(static_cast<size_t>(B * top_k) * sizeof(float), tw_buf, err));
      auto* rl = static_cast<float*>(rlog_buf.host_ptr);
      auto* rb = static_cast<float*>(rbias_buf.host_ptr);
      for (int32_t i = 0; i < B * n_exp; ++i) rl[i] = -10.0f;
      for (int32_t e = 0; e < n_exp; ++e) rb[e] = 0.0f;
      // Row 1 top-2: 270, 271; Row 0 top-2: 10, 11; Row 2 top-1: 299; Row 3 top-1: 42.
      rl[1 * n_exp + 270] = 6.0f;
      rl[1 * n_exp + 271] = 5.0f;
      rl[0 * n_exp + 10] = 6.0f;
      rl[0 * n_exp + 11] = 5.0f;
      rl[2 * n_exp + 299] = 6.0f;
      rl[3 * n_exp + 42] = 6.0f;
      *static_cast<kps::keel::hip_ops::ShortConvSpanDesc*>(span_buf.host_ptr) = {0, 0, B};
      assert(burst.push_args(*kt.solospec_shared_route_f32, 1, 1, 1, 256, 1, 1, true, err,
                             rlog_buf.dev_ptr, rbias_buf.dev_ptr, span_buf.dev_ptr,
                             int32_t{1}, n_exp, top_k, 1.0f, 1.0f,
                             tid_buf.dev_ptr, tw_buf.dev_ptr));
      assert(burst.submit_and_wait(err));
      const auto* tids = static_cast<const int32_t*>(tid_buf.host_ptr);
      const auto* tws = static_cast<const float*>(tw_buf.host_ptr);
      const int32_t expect[6] = {270, 271, 10, 11, 299, 42};
      for (int32_t r = 0; r < B; ++r) {
        float wsum = 0.0f;
        for (int32_t k = 0; k < top_k; ++k) {
          assert(tids[r * top_k + k] == expect[k]);
          wsum += tws[r * top_k + k];
        }
        assert(std::fabs(wsum - 1.0f) < 1e-3f);
      }
      dev.free_shared(tw_buf);
      dev.free_shared(tid_buf);
      dev.free_shared(span_buf);
      dev.free_shared(rbias_buf);
      dev.free_shared(rlog_buf);
    }

    // 8d. Live GPU test of k_metal_shortconv4_solospec_f32 (draft read-only + tree verify + commit trace).
    {
      const int32_t ch = 4;
      const int32_t n_rows_sc = 3;
      const int32_t n_visits = 1;
      MetalUmaAlloc x_buf{}, y_buf{}, w_buf{}, sp_buf{}, par_buf{}, live_buf{}, tr_buf{};
      assert(dev.alloc_shared(static_cast<size_t>(n_rows_sc * ch) * sizeof(float), x_buf, err));
      assert(dev.alloc_shared(static_cast<size_t>(n_rows_sc * ch) * sizeof(float), y_buf, err));
      assert(dev.alloc_shared(static_cast<size_t>(ch * 4) * sizeof(float), w_buf, err));
      assert(dev.alloc_shared(sizeof(kps::keel::hip_ops::ShortConvSpanDesc), sp_buf, err));
      assert(dev.alloc_shared(static_cast<size_t>(n_rows_sc) * sizeof(int8_t), par_buf, err));
      assert(dev.alloc_shared(static_cast<size_t>(3 * ch) * sizeof(uint16_t), live_buf, err));
      assert(dev.alloc_shared(kps::keel::kVellumSconvTraceSlots * 3u * static_cast<size_t>(ch) * sizeof(uint16_t),
                              tr_buf, err));
      auto* xp = static_cast<float*>(x_buf.host_ptr);
      auto* wp = static_cast<float*>(w_buf.host_ptr);
      auto* lv = static_cast<uint16_t*>(live_buf.host_ptr);
      auto* par = static_cast<int8_t*>(par_buf.host_ptr);
      // Branching tree: node 0 is root (-1), node 1 and node 2 are BOTH children of node 0!
      par[0] = -1; par[1] = 0; par[2] = 0;
      for (int32_t c = 0; c < ch; ++c) {
        lv[0 * ch + c] = f32_to_bf16_rne(0.0f);
        lv[1 * ch + c] = f32_to_bf16_rne(0.0f);
        lv[2 * ch + c] = f32_to_bf16_rne(1.0f);
        wp[c * 4 + 0] = 0.0f; wp[c * 4 + 1] = 0.0f; wp[c * 4 + 2] = 1.0f; wp[c * 4 + 3] = 0.0f;
        xp[0 * ch + c] = 2.0f;
        xp[1 * ch + c] = 10.0f;
        xp[2 * ch + c] = 4.0f;
      }
      *static_cast<kps::keel::hip_ops::ShortConvSpanDesc*>(sp_buf.host_ptr) = {0, 0, n_rows_sc};
      // Mode 1 (tree verify): node 2 must see parent node 0 (2.0f), NOT sibling node 1 (10.0f)!
      assert(burst.push_args(*kt.shortconv4_solospec_f32, 1, 1, 1, 256, 1, 1, true, err,
                             x_buf.dev_ptr, y_buf.dev_ptr, w_buf.dev_ptr,
                             static_cast<const float*>(nullptr), int32_t{0},
                             sp_buf.dev_ptr, par_buf.dev_ptr, int32_t{1},
                             live_buf.dev_ptr, tr_buf.dev_ptr,
                             n_visits, int32_t{0}, int32_t{0}, ch, int32_t{1}, int32_t{0}));
      // Commit trace slot 3 (node 2 + 1) back to hist_live!
      assert(burst.push_args(*kt.shortconv_commit_trace, 1, 1, 1, 256, 1, 1, true, err,
                             live_buf.dev_ptr, tr_buf.dev_ptr,
                             int32_t{0}, n_visits, int32_t{3}, ch));
      assert(burst.submit_and_wait(err));
      const auto* yp = static_cast<const float*>(y_buf.host_ptr);
      const float inv5 = 0.4472135955f;
      // Node 2 output: (w2 * node0 + xc2) * inv5 = (1.0 * 2.0 + 4.0) * inv5 = 6.0 * inv5
      assert(std::fabs(yp[2 * ch + 0] - 6.0f * inv5) < 1e-3f);
      // Committed hist_live after node 2: t0=1.0, t1=2.0, t2=4.0 (NOT 10.0!)
      assert(lv[0 * ch + 0] == f32_to_bf16_rne(1.0f));
      assert(lv[1 * ch + 0] == f32_to_bf16_rne(2.0f));
      assert(lv[2 * ch + 0] == f32_to_bf16_rne(4.0f));
      dev.free_shared(tr_buf);
      dev.free_shared(live_buf);
      dev.free_shared(par_buf);
      dev.free_shared(sp_buf);
      dev.free_shared(w_buf);
      dev.free_shared(y_buf);
      dev.free_shared(x_buf);
    }

    // 8e. Live GPU test of k_metal_solospec_embed_bf16 (soft-carry), k_metal_solospec_kv_copy_f16,
    //     and k_metal_flash_attn_solospec_split_part_f16 -> k_metal_flash_attn_decode_split_reduce_f16!
    {
      // (i) Soft-carry BF16 embedding: row 0 single token 1 (=2.0f), row 1 soft carry 0.25*tok0(=4.0f)+0.75*tok2(=8.0f)=7.0f
      const int32_t M_e = 2, D_e = 16, V_e = 4;
      MetalUmaAlloc emb_buf{}, tok_buf{}, cc_buf{}, ct_buf{}, cp_buf{}, eout_buf{};
      assert(dev.alloc_shared(static_cast<size_t>(V_e * D_e) * sizeof(uint16_t), emb_buf, err));
      assert(dev.alloc_shared(static_cast<size_t>(M_e) * sizeof(int32_t), tok_buf, err));
      assert(dev.alloc_shared(static_cast<size_t>(M_e) * sizeof(int32_t), cc_buf, err));
      assert(dev.alloc_shared(static_cast<size_t>(M_e * kps::keel::kVellumMaxSoloSpecCarryK) * sizeof(int32_t), ct_buf, err));
      assert(dev.alloc_shared(static_cast<size_t>(M_e * kps::keel::kVellumMaxSoloSpecCarryK) * sizeof(float), cp_buf, err));
      assert(dev.alloc_shared(static_cast<size_t>(M_e * D_e) * sizeof(float), eout_buf, err));
      auto* eb = static_cast<uint16_t*>(emb_buf.host_ptr);
      for (int32_t d = 0; d < D_e; ++d) {
        eb[0 * D_e + d] = f32_to_bf16_rne(4.0f);
        eb[1 * D_e + d] = f32_to_bf16_rne(2.0f);
        eb[2 * D_e + d] = f32_to_bf16_rne(8.0f);
        eb[3 * D_e + d] = f32_to_bf16_rne(0.0f);
      }
      auto* tk = static_cast<int32_t*>(tok_buf.host_ptr);
      auto* cc = static_cast<int32_t*>(cc_buf.host_ptr);
      auto* ct = static_cast<int32_t*>(ct_buf.host_ptr);
      auto* cp = static_cast<float*>(cp_buf.host_ptr);
      tk[0] = 1; tk[1] = 3;
      cc[0] = 0; cc[1] = 2;
      ct[1 * kps::keel::kVellumMaxSoloSpecCarryK + 0] = 0;
      ct[1 * kps::keel::kVellumMaxSoloSpecCarryK + 1] = 2;
      cp[1 * kps::keel::kVellumMaxSoloSpecCarryK + 0] = 0.25f;
      cp[1 * kps::keel::kVellumMaxSoloSpecCarryK + 1] = 0.75f;
      assert(burst.push_args(*kt.solospec_embed_bf16, 1, static_cast<uint32_t>(M_e), 1, 256, 1, 1, true, err,
                             emb_buf.dev_ptr, tok_buf.dev_ptr, cc_buf.dev_ptr, ct_buf.dev_ptr, cp_buf.dev_ptr,
                             eout_buf.dev_ptr, M_e, D_e));
      assert(burst.submit_and_wait(err));
      const auto* eo = static_cast<const float*>(eout_buf.host_ptr);
      assert(std::fabs(eo[0 * D_e + 0] - 2.0f) < 1e-3f);
      assert(std::fabs(eo[1 * D_e + 0] - 7.0f) < 1e-3f);
      dev.free_shared(eout_buf);
      dev.free_shared(cp_buf);
      dev.free_shared(ct_buf);
      dev.free_shared(cc_buf);
      dev.free_shared(tok_buf);
      dev.free_shared(emb_buf);

      // (ii) Tree-ancestry SoloSpec split attention + split reduce + KV copy:
      // 3 nodes at block_base_pos=0: node 0 (root, V=1.0), node 1 (child of 0, V=10.0), node 2 (child of 0, V=3.0).
      // Node 2 ancestry_mask = (1<<0)|(1<<2) = 0x5 => must attend ONLY to nodes 0 and 2 (avg V = 2.0, NOT 10.0!).
      // Then copy node 2 (src_pos=2) -> dst_pos=1 via k_metal_solospec_kv_copy_f16 and verify pool_v[pos=1] == 3.0!
      const int32_t n_r = 3, H_a = 1, KV_a = 1, hd_a = 128, pt_tok = 64, n_sp = 2;
      MetalUmaAlloc r_buf{}, q_buf{}, pt_buf{}, pk_buf{}, pv_buf{}, pm_buf{}, pl_buf{}, po_buf{}, ao_buf{};
      assert(dev.alloc_shared(static_cast<size_t>(n_r) * sizeof(kps::keel::hip_attn::SoloSpecAttnRowDesc), r_buf, err));
      assert(dev.alloc_shared(static_cast<size_t>(n_r * H_a * hd_a) * sizeof(float), q_buf, err));
      assert(dev.alloc_shared(static_cast<size_t>(2) * sizeof(int32_t), pt_buf, err));
      assert(dev.alloc_shared(static_cast<size_t>(pt_tok * KV_a * hd_a) * sizeof(uint16_t), pk_buf, err));
      assert(dev.alloc_shared(static_cast<size_t>(pt_tok * KV_a * hd_a) * sizeof(uint16_t), pv_buf, err));
      assert(dev.alloc_shared(static_cast<size_t>(n_r * H_a * n_sp) * sizeof(float), pm_buf, err));
      assert(dev.alloc_shared(static_cast<size_t>(n_r * H_a * n_sp) * sizeof(float), pl_buf, err));
      assert(dev.alloc_shared(static_cast<size_t>(n_r * H_a * n_sp * hd_a) * sizeof(float), po_buf, err));
      assert(dev.alloc_shared(static_cast<size_t>(n_r * H_a * hd_a) * sizeof(float), ao_buf, err));
      auto* rdesc = static_cast<kps::keel::hip_attn::SoloSpecAttnRowDesc*>(r_buf.host_ptr);
      rdesc[0] = {0, 0, 0, n_r, 0, 0x1u, 0u};
      rdesc[1] = {0, 1, 0, n_r, 0, 0x3u, 0u};
      rdesc[2] = {0, 1, 0, n_r, 0, 0x5u, 0u};
      static_cast<int32_t*>(pt_buf.host_ptr)[0] = 0;
      auto* qp = static_cast<float*>(q_buf.host_ptr);
      auto* pk = static_cast<uint16_t*>(pk_buf.host_ptr);
      auto* pv = static_cast<uint16_t*>(pv_buf.host_ptr);
      for (int32_t i = 0; i < n_r * hd_a; ++i) qp[i] = 0.0f;
      for (int32_t d = 0; d < hd_a; ++d) {
        pk[0 * hd_a + d] = f32_to_f16_simple(0.0f);
        pk[1 * hd_a + d] = f32_to_f16_simple(0.0f);
        pk[2 * hd_a + d] = f32_to_f16_simple(0.0f);
        pv[0 * hd_a + d] = f32_to_f16_simple(1.0f);
        pv[1 * hd_a + d] = f32_to_f16_simple(10.0f);
        pv[2 * hd_a + d] = f32_to_f16_simple(3.0f);
      }
      assert(burst.push_args(*kt.flash_attn_solospec_split_part_f16,
                             static_cast<uint32_t>(H_a), static_cast<uint32_t>(n_r), static_cast<uint32_t>(n_sp),
                             32, 1, 1, true, err,
                             r_buf.dev_ptr, n_r, q_buf.dev_ptr, pt_buf.dev_ptr, int32_t{2},
                             pk_buf.dev_ptr, pv_buf.dev_ptr,
                             static_cast<const uint16_t*>(nullptr), static_cast<const uint16_t*>(nullptr),
                             static_cast<const float*>(nullptr), static_cast<const float*>(nullptr),
                             static_cast<const float*>(nullptr),
                             pm_buf.dev_ptr, pl_buf.dev_ptr, po_buf.dev_ptr,
                             H_a, KV_a, pt_tok, int32_t{1024}, int32_t{0}, n_sp,
                             int32_t{0}, int32_t{0}, false));
      assert(burst.push_args(*kt.flash_attn_decode_split_reduce_f16,
                             static_cast<uint32_t>(H_a), static_cast<uint32_t>(n_r), 1,
                             32, 1, 1, true, err,
                             pm_buf.dev_ptr, pl_buf.dev_ptr, po_buf.dev_ptr,
                             static_cast<const float*>(nullptr), static_cast<const float*>(nullptr),
                             ao_buf.dev_ptr, static_cast<uint16_t*>(nullptr),
                             n_r, H_a, hd_a, n_sp));
      assert(burst.push_args(*kt.solospec_kv_copy_f16, 1, 1, 1, 256, 1, 1, true, err,
                             pt_buf.dev_ptr, int32_t{2}, pk_buf.dev_ptr, pv_buf.dev_ptr,
                             int32_t{0}, int32_t{2}, int32_t{1}, int32_t{0}, pt_tok, hd_a));
      assert(burst.submit_and_wait(err));
      const auto* ao = static_cast<const float*>(ao_buf.host_ptr);
      assert(std::fabs(ao[0 * hd_a + 0] - 1.0f) < 1e-3f);
      assert(std::fabs(ao[1 * hd_a + 0] - 5.5f) < 1e-3f);
      assert(std::fabs(ao[2 * hd_a + 0] - 2.0f) < 1e-3f);
      assert(pv[1 * hd_a + 0] == f32_to_f16_simple(3.0f));
      dev.free_shared(ao_buf);
      dev.free_shared(po_buf);
      dev.free_shared(pl_buf);
      dev.free_shared(pm_buf);
      dev.free_shared(pv_buf);
      dev.free_shared(pk_buf);
      dev.free_shared(pt_buf);
      dev.free_shared(q_buf);
      dev.free_shared(r_buf);
    }

    dev.free_shared(out_buf);
    dev.free_shared(log_buf);

    std::printf("[catalyst_metal_runtime_test] production MetalModule resolved %zu kernels + GPU row_argmax_f32 & SoloSpec OK\n",
                prod_mod.kernel_count());
  }

  dev.shutdown();
  assert(!dev.is_initialized());
  std::printf("[catalyst_metal_runtime_test] ALL PASS\n");
}

}  // namespace

int main() {
  test_packer_layout();
  test_device_arena_burst_and_simdgroup();
  return 0;
}
