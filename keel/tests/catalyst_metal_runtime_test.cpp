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
#include "kps/keel/catalyst_metal_kv.hpp"
#include "kps/keel/inkwell_moe_soa_fdot2.hpp"
#include "kps/keel/turboquant_kv.hpp"
#include "kps/keel/vellum_hip_arena.hpp"
#include "kps/keel/vellum_hip_engine.hpp"
#include "kps/keel/vellum_hip_gemm_moe.hpp"

#include <unistd.h>
#include <thread>
#include <algorithm>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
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
  {
    MetalKvPool kv;
    std::uint8_t *k = nullptr, *v = nullptr;
    size_t publishes = 0;
    auto bind = [&](const auto& keys, const auto& values) {
      ++publishes;
      k = static_cast<std::uint8_t*>(keys.host_ptr);
      v = static_cast<std::uint8_t*>(values.host_ptr);
    };
    constexpr size_t page = 256;
    assert(kv.init(dev, 4096, page, bind, err));
    const auto floor = kv.resident_bytes();
    assert(floor == 2 * 512 * page && publishes == 1);
    assert(kv.acquire(0, err));
    k[9] = 55;
    v[11] = 87;
    assert(kv.acquire(513, err));
    k[513 * page] = 77;
    assert(kv.acquire(4095, err) && publishes == 3);
    assert(!kv.acquire(4096, err));
    assert(kv.resident_bytes() == kv.reserved_bytes());
    kv.release(4095);
    assert(k[513 * page] == 77 && k[9] == 55 && v[11] == 87);
    kv.release(513);
    assert(k[9] == 55 && v[11] == 87);
    kv.release(0);
    assert(kv.resident_bytes() == floor);
    kv.shutdown();
    assert(kv.resident_bytes() == 0);
  }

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

  // 1b. In one burst: the GPU doubles x, a CPU thread adds one to what it finds, and only then the GPU
  // triples that. The memory between them is not Metal's own.
  {
    const size_t page = static_cast<size_t>(getpagesize());
    void* mine = nullptr;
    assert(posix_memalign(&mine, page, page) == 0);
    MetalUmaAlloc x, mid, y;
    assert(dev.alloc_shared(64 * sizeof(float), x, err) && dev.alloc_shared(64 * sizeof(float), y, err));
    assert(dev.adopt_shared(mine, page, mid, err) && mid.host_ptr == mine);
    auto* xs = static_cast<float*>(x.host_ptr);
    auto* ms = static_cast<float*>(mine);
    auto* ys = static_cast<float*>(y.host_ptr);
    for (int i = 0; i < 64; ++i) { xs[i] = static_cast<float>(i); ms[i] = -1.0f; ys[i] = -1.0f; }
    MetalSharedEvent ready, done;
    assert(ready.init(dev, err) && done.init(dev, err) && !ready.wait_for(1u, 1u));
    std::thread cpu([&] {
      assert(ready.wait_for(1u, 10000u));
      std::this_thread::sleep_for(std::chrono::milliseconds(20));  // the GPU has to wait
      for (int i = 0; i < 64; ++i) ms[i] += 1.0f;
      done.raise_to(1u);
    });
    MetalBurstBuilder burst(dev, /*side_by_side=*/true);
    assert(burst.push_args(*k_scale, 1u, 1u, 1u, 64u, 1u, 1u, true, err, x.gpu_addr, mid.gpu_addr, 64, 2.0f) &&
           burst.raise_event(ready, 1u, err) && burst.wait_event(done, 1u, err) &&
           burst.push_args(*k_scale, 1u, 1u, 1u, 64u, 1u, 1u, true, err, mid.gpu_addr, y.gpu_addr, 64, 3.0f) &&
           burst.submit_and_wait(err));
    cpu.join();
    for (int i = 0; i < 64; ++i) assert(ys[i] == 3.0f * (2.0f * static_cast<float>(i) + 1.0f));

    // The CPU hears of it at once, not when the GPU is through with what comes after.
    MetalSharedEvent started, ended;
    assert(started.init(dev, err) && ended.init(dev, err));
    bool in_time = false;
    std::thread listener([&] {
      assert(started.wait_for(1u, 10000u));
      in_time = ended.value() == 0u;
    });
    MetalUmaAlloc big;
    constexpr int kBig = 16 << 20;
    assert(dev.alloc_shared(static_cast<size_t>(kBig) * sizeof(float), big, err));
    MetalBurstBuilder parts(dev, /*side_by_side=*/true);
    assert(parts.push_args(*k_scale, 1u, 1u, 1u, 64u, 1u, 1u, true, err, x.gpu_addr, y.gpu_addr, 64, 1.0f) &&
           parts.raise_event(started, 1u, err));
    for (int i = 0; i < 200; ++i) {
      assert(parts.push_args(*k_scale, static_cast<uint32_t>(kBig / 64), 1u, 1u, 64u, 1u, 1u, true, err, big.gpu_addr,
                             big.gpu_addr, kBig, 1.0f));
    }
    assert(parts.raise_event(ended, 1u, err) && parts.submit_and_wait(err));
    listener.join();
    assert(in_time);
    dev.free_shared(big);
    dev.free_shared(x);
    dev.free_shared(y);
    dev.free_shared(mid);
    std::free(mine);
  }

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

// ---------------------------------------------------------------------------
// Roofline GPU Correctness & Microbenchmark Suite (FlashAttn, Q8_0, MoE, Ops)
// ---------------------------------------------------------------------------

template <typename Fn>
double bench_gpu_us(int warmup, int iters, Fn&& fn) {
  for (int i = 0; i < warmup; ++i) fn();
  const auto t0 = std::chrono::steady_clock::now();
  for (int i = 0; i < iters; ++i) fn();
  const auto t1 = std::chrono::steady_clock::now();
  return std::chrono::duration<double, std::micro>(t1 - t0).count() / static_cast<double>(iters);
}

// Batched GPU kernel timer: dispatches `batch` back-to-back kernels inside one Metal command buffer
// to amortize macOS Metal submit_and_wait roundtrip overhead (~120 us) and reveal true GPU time.
template <typename PushFn>
double bench_gpu_batched_us(MetalBurstBuilder& burst, std::string& err, int warmup, int iters, int batch, PushFn&& push_fn) {
  for (int i = 0; i < warmup; ++i) {
    for (int b = 0; b < batch; ++b) push_fn();
    assert(burst.submit_and_wait(err));
  }
  const auto t0 = std::chrono::steady_clock::now();
  for (int i = 0; i < iters; ++i) {
    for (int b = 0; b < batch; ++b) push_fn();
    assert(burst.submit_and_wait(err));
  }
  const auto t1 = std::chrono::steady_clock::now();
  return std::chrono::duration<double, std::micro>(t1 - t0).count() / static_cast<double>(iters * batch);
}

void pack_q8_0_row(const float* src, uint8_t* dst, int32_t K) {
  const int32_t nblk = K / 32;
  for (int32_t b = 0; b < nblk; ++b) {
    float amax = 0.0f;
    for (int32_t i = 0; i < 32; ++i) {
      amax = std::max(amax, std::fabs(src[b * 32 + i]));
    }
    const float d = amax / 127.0f;
    const float inv_d = (d > 1e-12f) ? (1.0f / d) : 0.0f;
    uint8_t* blk = dst + static_cast<size_t>(b) * 34u;
    const uint16_t d16 = kps::keel::inkwell_moe_soa::detail::host_f32_to_f16_bits(d);
    blk[0] = static_cast<uint8_t>(d16 & 0xffu);
    blk[1] = static_cast<uint8_t>(d16 >> 8u);
    for (int32_t i = 0; i < 32; ++i) {
      int32_t q = static_cast<int32_t>(std::lround(src[b * 32 + i] * inv_d));
      q = std::max(-127, std::min(127, q));
      blk[2 + i] = static_cast<uint8_t>(static_cast<int8_t>(q));
    }
  }
}

float dequant_q8_0_dot(const uint8_t* w_row, const float* x_row, int32_t K) {
  const int32_t nblk = K / 32;
  double acc = 0.0;
  for (int32_t b = 0; b < nblk; ++b) {
    const uint8_t* blk = w_row + static_cast<size_t>(b) * 34u;
    const uint16_t d16 = static_cast<uint16_t>(blk[0]) | (static_cast<uint16_t>(blk[1]) << 8u);
    const double d = static_cast<double>(kps::keel::quant::f16_to_f32(d16));
    for (int32_t i = 0; i < 32; ++i) {
      const int8_t q = static_cast<int8_t>(blk[2 + i]);
      acc += d * static_cast<double>(q) * static_cast<double>(x_row[b * 32 + i]);
    }
  }
  return static_cast<float>(acc);
}

void test_roofline_kernels_correctness_and_bench() {
  const bool run_bench = (std::getenv("ANNUL_METAL_BENCH") != nullptr &&
                          std::string(std::getenv("ANNUL_METAL_BENCH")) == "1");
  MetalDevice dev;
  std::string err;
  assert(dev.init(0, err));
  MetalModule mod;
  assert(mod.load_default_directory(dev, err));
  kps::keel::detail::CatalystKernelTable kt{};
  assert(kt.resolve_all(mod, err));
  MetalBurstBuilder burst(dev);

  // =========================================================================
  // 1. Prefill FlashAttention (SWA FP16 & Global TQ4) with inline rel_bias_w
  // =========================================================================
  {
    const int32_t H = 6, KV = 2, hd = 128, seq = 96, pt_tok = 64, swa_win = 48, swa_ring = 128;
    const int32_t rel_extent = 64, max_pages = 4;
    std::mt19937 rng(12345);
    std::uniform_real_distribution<float> dist(-0.35f, 0.35f);

    MetalUmaAlloc rows_b{}, q_b{}, pt_b{}, pk16_b{}, pv16_b{}, pk4_b{}, pv4_b{}, sk_b{}, sv_b{};
    MetalUmaAlloc rclip_b{}, rbw_b{}, sink_b{}, gate_b{}, out_swa_b{}, out_tq4_b{};
    assert(dev.alloc_shared(seq * sizeof(kps::keel::hip_ops::QrkvRowMeta), rows_b, err));
    assert(dev.alloc_shared(seq * H * hd * sizeof(float), q_b, err));
    assert(dev.alloc_shared(max_pages * sizeof(int32_t), pt_b, err));
    assert(dev.alloc_shared(max_pages * pt_tok * KV * hd * sizeof(uint16_t), pk16_b, err));
    assert(dev.alloc_shared(max_pages * pt_tok * KV * hd * sizeof(uint16_t), pv16_b, err));
    assert(dev.alloc_shared(max_pages * pt_tok * KV * 64, pk4_b, err));
    assert(dev.alloc_shared(max_pages * pt_tok * KV * 64, pv4_b, err));
    assert(dev.alloc_shared(max_pages * pt_tok * KV * sizeof(uint16_t), sk_b, err));
    assert(dev.alloc_shared(max_pages * pt_tok * KV * sizeof(uint16_t), sv_b, err));
    assert(dev.alloc_shared(seq * H * 16 * sizeof(float), rclip_b, err));
    assert(dev.alloc_shared(rel_extent * 16 * sizeof(float), rbw_b, err));
    assert(dev.alloc_shared(seq * H * sizeof(float), sink_b, err));
    assert(dev.alloc_shared(seq * H * hd * sizeof(float), gate_b, err));
    assert(dev.alloc_shared(seq * H * hd * sizeof(float), out_swa_b, err));
    assert(dev.alloc_shared(seq * H * hd * sizeof(float), out_tq4_b, err));

    auto* rows = static_cast<kps::keel::hip_ops::QrkvRowMeta*>(rows_b.host_ptr);
    for (int32_t i = 0; i < seq; ++i) rows[i] = {0, i};
    auto* pt = static_cast<int32_t*>(pt_b.host_ptr);
    for (int32_t p = 0; p < max_pages; ++p) pt[p] = p;

    auto* q = static_cast<float*>(q_b.host_ptr);
    auto* rclip = static_cast<float*>(rclip_b.host_ptr);
    auto* rbw = static_cast<float*>(rbw_b.host_ptr);
    auto* sink = static_cast<float*>(sink_b.host_ptr);
    auto* gate = static_cast<float*>(gate_b.host_ptr);
    for (int32_t i = 0; i < seq * H * hd; ++i) { q[i] = dist(rng); gate[i] = dist(rng); }
    for (int32_t i = 0; i < seq * H * 16; ++i) rclip[i] = dist(rng);
    for (int32_t i = 0; i < rel_extent * 16; ++i) rbw[i] = dist(rng) * 0.5f;
    for (int32_t i = 0; i < seq * H; ++i) sink[i] = -0.5f + dist(rng);

    auto* pk16 = static_cast<uint16_t*>(pk16_b.host_ptr);
    auto* pv16 = static_cast<uint16_t*>(pv16_b.host_ptr);
    auto* pk4 = static_cast<uint8_t*>(pk4_b.host_ptr);
    auto* pv4 = static_cast<uint8_t*>(pv4_b.host_ptr);
    auto* sk = static_cast<uint16_t*>(sk_b.host_ptr);
    auto* sv = static_cast<uint16_t*>(sv_b.host_ptr);
    std::vector<float> k_f16_ref(seq * KV * hd), v_f16_ref(seq * KV * hd);
    std::vector<float> k_tq4_ref(seq * KV * hd), v_tq4_ref(seq * KV * hd);
    for (int32_t t = 0; t < seq; ++t) {
      for (int32_t kh = 0; kh < KV; ++kh) {
        const size_t head_idx = static_cast<size_t>(t) * KV + kh;
        float kvec[128], vvec[128];
        for (int32_t d = 0; d < 128; ++d) {
          kvec[d] = dist(rng);
          vvec[d] = dist(rng);
          const uint16_t kf = kps::keel::quant::f32_to_f16(kvec[d]);
          const uint16_t vf = kps::keel::quant::f32_to_f16(vvec[d]);
          pk16[head_idx * 128 + d] = kf;
          pv16[head_idx * 128 + d] = vf;
          k_f16_ref[head_idx * 128 + d] = kps::keel::quant::f16_to_f32(kf);
          v_f16_ref[head_idx * 128 + d] = kps::keel::quant::f16_to_f32(vf);
        }
        kps::keel::tq_kv::tq4_quantize_128_host(kvec, true, pk4 + head_idx * 64, &sk[head_idx]);
        kps::keel::tq_kv::tq4_quantize_128_host(vvec, false, pv4 + head_idx * 64, &sv[head_idx]);
        kps::keel::tq_kv::tq4_dequantize_128_host(pk4 + head_idx * 64, sk[head_idx], &k_tq4_ref[head_idx * 128]);
        kps::keel::tq_kv::tq4_dequantize_128_host(pv4 + head_idx * 64, sv[head_idx], &v_tq4_ref[head_idx * 128]);
      }
    }

    auto compute_attn_ref = [&](bool is_global, bool is_tq4, bool clamp_far, std::vector<float>& out_ref) {
      out_ref.assign(seq * H * hd, 0.0f);
      const float scale = 1.0f / std::sqrt(128.0f);
      const int32_t gqa = H / KV;
      for (int32_t r = 0; r < seq; ++r) {
        for (int32_t h = 0; h < H; ++h) {
          const int32_t kh = h / gqa;
          const int32_t k0 = is_global ? 0 : std::max(0, r - swa_win + 1);
          double m = sink[r * H + h];
          double l = 1.0;
          std::vector<double> scores(r - k0 + 1);
          for (int32_t k = k0; k <= r; ++k) {
            double dot_v = 0.0;
            const auto& Kref = is_tq4 ? k_tq4_ref : k_f16_ref;
            for (int32_t d = 0; d < 128; ++d) {
              dot_v += static_cast<double>(q[(r * H + h) * 128 + d]) *
                       static_cast<double>(Kref[(k * KV + kh) * 128 + d]);
            }
            const int32_t dist_k = r - k;
            double rb = 0.0;
            if (dist_k < rel_extent || clamp_far) {
              const int32_t eff = std::min(dist_k, rel_extent - 1);
              for (int32_t j = 0; j < 16; ++j) {
                rb += static_cast<double>(rclip[(r * H + h) * 16 + j]) *
                      static_cast<double>(rbw[eff * 16 + j]);
              }
            }
            const double sc = dot_v * scale + rb;
            scores[k - k0] = sc;
            if (sc > m) m = sc;
          }
          l = std::exp(static_cast<double>(sink[r * H + h]) - m);
          float o_acc[128]{};
          const auto& Vref = is_tq4 ? v_tq4_ref : v_f16_ref;
          for (int32_t k = k0; k <= r; ++k) {
            const double p = std::exp(scores[k - k0] - m);
            l += p;
            for (int32_t d = 0; d < 128; ++d) {
              o_acc[d] += static_cast<float>(p * static_cast<double>(Vref[(k * KV + kh) * 128 + d]));
            }
          }
          for (int32_t d = 0; d < 128; ++d) o_acc[d] /= static_cast<float>(l);
          if (is_tq4) kps::keel::tq_kv::fwht128_host(o_acc, /*inverse=*/true);
          for (int32_t d = 0; d < 128; ++d) {
            const float g = 1.0f / (1.0f + std::exp(-gate[(r * H + h) * 128 + d]));
            out_ref[(r * H + h) * 128 + d] = o_acc[d] * g;
          }
        }
      }
    };

    const uint32_t gy = static_cast<uint32_t>((seq + 31) / 32);
    assert(burst.push_args(
        *kt.flash_attn_prefill_swa_f16, static_cast<uint32_t>(H), gy, 1, 128, 1, 1, true, err,
        rows_b.dev_ptr, int32_t{0}, seq, q_b.dev_ptr, pt_b.dev_ptr, max_pages,
        pk16_b.dev_ptr, pv16_b.dev_ptr, static_cast<const float*>(nullptr),
        sink_b.dev_ptr, gate_b.dev_ptr, out_swa_b.dev_ptr,
        H, KV, hd, pt_tok, swa_win, swa_ring, rel_extent, true,
        rclip_b.dev_ptr, rbw_b.dev_ptr, static_cast<uint16_t*>(nullptr)));
    assert(burst.push_args(
        *kt.flash_attn_prefill_global_tq4, static_cast<uint32_t>(H), gy, 1, 128, 1, 1, true, err,
        rows_b.dev_ptr, int32_t{0}, seq, q_b.dev_ptr, pt_b.dev_ptr, max_pages,
        pk4_b.dev_ptr, pv4_b.dev_ptr, sk_b.dev_ptr, sv_b.dev_ptr,
        static_cast<const float*>(nullptr),
        sink_b.dev_ptr, gate_b.dev_ptr, out_tq4_b.dev_ptr,
        H, KV, hd, pt_tok, swa_win, int32_t{0}, rel_extent, false,
        rclip_b.dev_ptr, rbw_b.dev_ptr, static_cast<uint16_t*>(nullptr)));
    assert(burst.submit_and_wait(err));

    std::vector<float> ref_swa, ref_tq4;
    compute_attn_ref(false, false, true, ref_swa);
    compute_attn_ref(true, true, false, ref_tq4);
    const auto* gpu_swa = static_cast<const float*>(out_swa_b.host_ptr);
    const auto* gpu_tq4 = static_cast<const float*>(out_tq4_b.host_ptr);
    float max_err_swa = 0.0f, max_err_tq4 = 0.0f;
    for (int32_t i = 0; i < seq * H * hd; ++i) {
      max_err_swa = std::max(max_err_swa, std::fabs(gpu_swa[i] - ref_swa[i]));
      max_err_tq4 = std::max(max_err_tq4, std::fabs(gpu_tq4[i] - ref_tq4[i]));
    }
    std::printf("[roofline_verify] flash_attn_prefill swa_f16 max_err=%.6f | global_tq4 max_err=%.6f\n",
                max_err_swa, max_err_tq4);
    assert(max_err_swa < 2e-3f);
    assert(max_err_tq4 < 2e-3f);

    // Also verify optional 8-SG zero-spill D-split & GQA-shared prefill variants if present.
    const MetalKernelInfo* k_d8_swa = nullptr;
    const MetalKernelInfo* k_d8_tq4 = nullptr;
    if (mod.resolve("k_metal_flash_attn_prefill_dsplit8_swa_f16", k_d8_swa, err) &&
        mod.resolve("k_metal_flash_attn_prefill_dsplit8_global_tq4", k_d8_tq4, err)) {
      std::memset(out_swa_b.host_ptr, 0, seq * H * hd * sizeof(float));
      std::memset(out_tq4_b.host_ptr, 0, seq * H * hd * sizeof(float));
      const uint32_t d8_gy = static_cast<uint32_t>((seq + 31) / 32);
      assert(burst.push_args(
          *k_d8_swa, static_cast<uint32_t>(H), d8_gy, 1, 256, 1, 1, true, err,
          rows_b.dev_ptr, int32_t{0}, seq, q_b.dev_ptr, pt_b.dev_ptr, max_pages,
          pk16_b.dev_ptr, pv16_b.dev_ptr, static_cast<const float*>(nullptr),
          sink_b.dev_ptr, gate_b.dev_ptr, out_swa_b.dev_ptr,
          H, KV, hd, pt_tok, swa_win, swa_ring, rel_extent, true,
          rclip_b.dev_ptr, rbw_b.dev_ptr, static_cast<uint16_t*>(nullptr)));
      assert(burst.push_args(
          *k_d8_tq4, static_cast<uint32_t>(H), d8_gy, 1, 256, 1, 1, true, err,
          rows_b.dev_ptr, int32_t{0}, seq, q_b.dev_ptr, pt_b.dev_ptr, max_pages,
          pk4_b.dev_ptr, pv4_b.dev_ptr, sk_b.dev_ptr, sv_b.dev_ptr,
          static_cast<const float*>(nullptr),
          sink_b.dev_ptr, gate_b.dev_ptr, out_tq4_b.dev_ptr,
          H, KV, hd, pt_tok, swa_win, int32_t{0}, rel_extent, false,
          rclip_b.dev_ptr, rbw_b.dev_ptr, static_cast<uint16_t*>(nullptr)));
      assert(burst.submit_and_wait(err));
      float e_d8_swa = 0.0f, e_d8_tq4 = 0.0f;
      for (int32_t i = 0; i < seq * H * hd; ++i) {
        e_d8_swa = std::max(e_d8_swa, std::fabs(gpu_swa[i] - ref_swa[i]));
        e_d8_tq4 = std::max(e_d8_tq4, std::fabs(gpu_tq4[i] - ref_tq4[i]));
      }
      std::printf("[roofline_verify] flash_attn_prefill_dsplit8 swa_f16 max_err=%.6f | global_tq4 max_err=%.6f\n",
                  e_d8_swa, e_d8_tq4);
      assert(e_d8_swa < 2e-3f);
      assert(e_d8_tq4 < 2e-3f);
    }

    const MetalKernelInfo* k_gqa_swa = nullptr;
    const MetalKernelInfo* k_gqa_tq4 = nullptr;
    if (mod.resolve("k_metal_flash_attn_prefill_gqa_swa_f16", k_gqa_swa, err) &&
        mod.resolve("k_metal_flash_attn_prefill_gqa_global_tq4", k_gqa_tq4, err)) {
      std::memset(out_swa_b.host_ptr, 0, seq * H * hd * sizeof(float));
      std::memset(out_tq4_b.host_ptr, 0, seq * H * hd * sizeof(float));
      const uint32_t gqa_gy = static_cast<uint32_t>((seq + 15) / 16);
      assert(burst.push_args(
          *k_gqa_swa, static_cast<uint32_t>(KV), gqa_gy, 1, 128, 1, 1, true, err,
          rows_b.dev_ptr, int32_t{0}, seq, q_b.dev_ptr, pt_b.dev_ptr, max_pages,
          pk16_b.dev_ptr, pv16_b.dev_ptr, static_cast<const float*>(nullptr),
          sink_b.dev_ptr, gate_b.dev_ptr, out_swa_b.dev_ptr,
          H, KV, hd, pt_tok, swa_win, swa_ring, rel_extent, true,
          rclip_b.dev_ptr, rbw_b.dev_ptr, static_cast<uint16_t*>(nullptr)));
      assert(burst.push_args(
          *k_gqa_tq4, static_cast<uint32_t>(KV), gqa_gy, 1, 128, 1, 1, true, err,
          rows_b.dev_ptr, int32_t{0}, seq, q_b.dev_ptr, pt_b.dev_ptr, max_pages,
          pk4_b.dev_ptr, pv4_b.dev_ptr, sk_b.dev_ptr, sv_b.dev_ptr,
          static_cast<const float*>(nullptr),
          sink_b.dev_ptr, gate_b.dev_ptr, out_tq4_b.dev_ptr,
          H, KV, hd, pt_tok, swa_win, int32_t{0}, rel_extent, false,
          rclip_b.dev_ptr, rbw_b.dev_ptr, static_cast<uint16_t*>(nullptr)));
      assert(burst.submit_and_wait(err));
      float e_gqa_swa = 0.0f, e_gqa_tq4 = 0.0f;
      for (int32_t i = 0; i < seq * H * hd; ++i) {
        e_gqa_swa = std::max(e_gqa_swa, std::fabs(gpu_swa[i] - ref_swa[i]));
        e_gqa_tq4 = std::max(e_gqa_tq4, std::fabs(gpu_tq4[i] - ref_tq4[i]));
      }
      std::printf("[roofline_verify] flash_attn_prefill_gqa swa_f16 max_err=%.6f | global_tq4 max_err=%.6f\n",
                  e_gqa_swa, e_gqa_tq4);
      assert(e_gqa_swa < 2e-3f);
      assert(e_gqa_tq4 < 2e-3f);
    }

    dev.free_shared(out_tq4_b); dev.free_shared(out_swa_b);
    dev.free_shared(gate_b); dev.free_shared(sink_b);
    dev.free_shared(rbw_b); dev.free_shared(rclip_b);
    dev.free_shared(sv_b); dev.free_shared(sk_b);
    dev.free_shared(pv4_b); dev.free_shared(pk4_b);
    dev.free_shared(pv16_b); dev.free_shared(pk16_b);
    dev.free_shared(pt_b); dev.free_shared(q_b); dev.free_shared(rows_b);
  }

  // =========================================================================
  // 2. Q8_0 Dense GEMV/WMMA (M=1,4,8,16,64), W_o+SConv, Unembed Softcap
  // =========================================================================
  {
    const int32_t K = 512, N = 256, M_max = 64;
    std::mt19937 rng(23456);
    std::uniform_real_distribution<float> dist(-0.25f, 0.25f);
    const size_t row_bytes = static_cast<size_t>(K / 32) * 34u;

    MetalUmaAlloc w_b{}, x_b{}, bias_b{}, y_b{};
    assert(dev.alloc_shared(static_cast<size_t>(N) * row_bytes, w_b, err));
    assert(dev.alloc_shared(static_cast<size_t>(M_max * K) * sizeof(float), x_b, err));
    assert(dev.alloc_shared(static_cast<size_t>(N) * sizeof(float), bias_b, err));
    assert(dev.alloc_shared(static_cast<size_t>(M_max * N) * sizeof(float), y_b, err));

    std::vector<float> wf(static_cast<size_t>(N * K));
    for (auto& v : wf) v = dist(rng);
    for (int32_t n = 0; n < N; ++n) {
      pack_q8_0_row(wf.data() + n * K, w_b.host_bytes() + n * row_bytes, K);
    }
    auto* x = static_cast<float*>(x_b.host_ptr);
    auto* bias = static_cast<float*>(bias_b.host_ptr);
    for (int32_t i = 0; i < M_max * K; ++i) x[i] = dist(rng);
    for (int32_t i = 0; i < N; ++i) bias[i] = dist(rng);

    std::vector<float> y_ref(M_max * N);
    for (int32_t m = 0; m < M_max; ++m) {
      for (int32_t n = 0; n < N; ++n) {
        y_ref[m * N + n] = dequant_q8_0_dot(w_b.host_bytes() + n * row_bytes, x + m * K, K) + bias[n];
      }
    }

    // Test M=1 via k_metal_q8_0_gemv_fused6
    {
      FusedQ8Slabs6 sl{};
      sl.w[0] = w_b.dev_ptr ? static_cast<const uint8_t*>(w_b.dev_ptr) : nullptr;
      sl.y[0] = static_cast<float*>(y_b.dev_ptr);
      sl.n[0] = N; sl.off[0] = 0; sl.off[1] = N;
      assert(burst.push_args(*kt.q8_0_gemv_fused6, static_cast<uint32_t>((N + 3) / 4), 1, 1, 128, 1, 1, true, err,
                             sl, x_b.dev_ptr, bias_b.dev_ptr, int32_t{1}, K, int32_t{1}));
      assert(burst.submit_and_wait(err));
      const auto* y = static_cast<const float*>(y_b.host_ptr);
      float em1 = 0.0f;
      for (int32_t n = 0; n < N; ++n) em1 = std::max(em1, std::fabs(y[n] - y_ref[n]));
      std::printf("[roofline_verify] q8_0_gemv_fused6 M=1 max_err=%.6f\n", em1);
      assert(em1 < 2e-3f);
    }

    // Test M=2, 3, 4, 5, 6, 7, 8 via coalesced multi-row k_metal_q8_0_gemv_fused6_mr4/6/8
    for (int32_t M_cur : {2, 3, 4, 5, 6, 7, 8}) {
      FusedQ8Slabs6 sl{};
      sl.w[0] = static_cast<const uint8_t*>(w_b.dev_ptr);
      sl.y[0] = static_cast<float*>(y_b.dev_ptr);
      sl.n[0] = N; sl.off[0] = 0; sl.off[1] = N;
      const MetalKernelInfo* km = (M_cur <= 4) ? kt.q8_0_gemv_fused6_mr4
                                               : ((M_cur <= 6) ? kt.q8_0_gemv_fused6_mr6
                                                               : kt.q8_0_gemv_fused6_mr8);
      assert(burst.push_args(*km, static_cast<uint32_t>((N + 3) / 4), 1, 1, 128, 1, 1, true, err,
                             sl, x_b.dev_ptr, bias_b.dev_ptr, M_cur, K, int32_t{1}));
      assert(burst.submit_and_wait(err));
      const auto* y = static_cast<const float*>(y_b.host_ptr);
      float em = 0.0f;
      for (int32_t i = 0; i < M_cur * N; ++i) em = std::max(em, std::fabs(y[i] - y_ref[i]));
      std::printf("[roofline_verify] q8_0_gemv_fused6_mr M=%d max_err=%.6f\n", M_cur, em);
      assert(em < 2e-3f);
    }

    // Test M=4, 6, 8 via ultra-lean 8x32 k_metal_q8_0_wmma8_fused6 (5.3 KiB TG, 1 acc/SG)
    for (int32_t M_cur : {4, 6, 8}) {
      FusedQ8Slabs6 sl{};
      sl.w[0] = static_cast<const uint8_t*>(w_b.dev_ptr);
      sl.y[0] = static_cast<float*>(y_b.dev_ptr);
      sl.n[0] = N; sl.off[0] = 0; sl.off[1] = (N + 31) / 32;
      assert(burst.push_args(*kt.q8_0_wmma8_fused6, static_cast<uint32_t>(sl.off[1]),
                             1, 1, 128, 1, 1, true, err,
                             sl, x_b.dev_ptr, bias_b.dev_ptr, M_cur, K, int32_t{1}, int32_t{0}));
      assert(burst.submit_and_wait(err));
      const auto* y = static_cast<const float*>(y_b.host_ptr);
      float em = 0.0f;
      for (int32_t i = 0; i < M_cur * N; ++i) em = std::max(em, std::fabs(y[i] - y_ref[i]));
      std::printf("[roofline_verify] q8_0_wmma8_fused6 M=%d max_err=%.6f\n", M_cur, em);
      assert(em < 5e-3f);
    }

    // Test M=4, 8, 16, 64 via k_metal_q8_0_wmma_fused6
    for (int32_t M_cur : {4, 8, 16, 64}) {
      FusedQ8Slabs6 sl{};
      sl.w[0] = static_cast<const uint8_t*>(w_b.dev_ptr);
      sl.y[0] = static_cast<float*>(y_b.dev_ptr);
      sl.n[0] = N; sl.off[0] = 0; sl.off[1] = (N + 63) / 64;
      assert(burst.push_args(*kt.q8_0_wmma_fused6, static_cast<uint32_t>(sl.off[1]),
                             static_cast<uint32_t>((M_cur + 31) / 32), 1, 128, 1, 1, true, err,
                             sl, x_b.dev_ptr, bias_b.dev_ptr, M_cur, K, int32_t{1}, int32_t{0}));
      assert(burst.submit_and_wait(err));
      const auto* y = static_cast<const float*>(y_b.host_ptr);
      float em = 0.0f;
      for (int32_t i = 0; i < M_cur * N; ++i) em = std::max(em, std::fabs(y[i] - y_ref[i]));
      std::printf("[roofline_verify] q8_0_wmma_fused6 M=%d max_err=%.6f\n", M_cur, em);
      assert(em < 5e-3f);
    }

    // Optional 64x64 8-SG k_metal_q8_0_wmma64_fused6
    const MetalKernelInfo* k_q8_64 = nullptr;
    if (mod.resolve("k_metal_q8_0_wmma64_fused6", k_q8_64, err)) {
      FusedQ8Slabs6 sl{};
      sl.w[0] = static_cast<const uint8_t*>(w_b.dev_ptr);
      sl.y[0] = static_cast<float*>(y_b.dev_ptr);
      sl.n[0] = N; sl.off[0] = 0; sl.off[1] = (N + 63) / 64;
      assert(burst.push_args(*k_q8_64, static_cast<uint32_t>(sl.off[1]),
                             static_cast<uint32_t>((M_max + 63) / 64), 1, 256, 1, 1, true, err,
                             sl, x_b.dev_ptr, bias_b.dev_ptr, M_max, K, int32_t{1}, int32_t{0}));
      assert(burst.submit_and_wait(err));
      const auto* y = static_cast<const float*>(y_b.host_ptr);
      float em = 0.0f;
      for (int32_t i = 0; i < M_max * N; ++i) em = std::max(em, std::fabs(y[i] - y_ref[i]));
      std::printf("[roofline_verify] q8_0_wmma64_fused6 M=%d max_err=%.6f\n", M_max, em);
      assert(em < 5e-3f);
    }

    // Test k_metal_unembed_softcap_q8_0 (M=1) & k_metal_unembed_softcap_q8_0_wmma (M=8, 64)
    {
      const float softcap = 30.0f;
      assert(burst.push_args(*kt.unembed_softcap_q8_0, static_cast<uint32_t>((N + 3) / 4), 1, 1, 128, 1, 1, true, err,
                             x_b.dev_ptr, w_b.dev_ptr, y_b.dev_ptr, int32_t{1}, K, N, softcap));
      assert(burst.submit_and_wait(err));
      const auto* y = static_cast<const float*>(y_b.host_ptr);
      float em = 0.0f;
      for (int32_t n = 0; n < N; ++n) {
        const float exp_v = softcap * std::tanh((y_ref[n] - bias[n]) / softcap);
        em = std::max(em, std::fabs(y[n] - exp_v));
      }
      std::printf("[roofline_verify] unembed_softcap_q8_0 M=1 max_err=%.6f\n", em);
      assert(em < 2e-3f);

      assert(burst.push_args(*kt.unembed_softcap_q8_0_wmma, static_cast<uint32_t>((N + 63) / 64),
                             static_cast<uint32_t>((M_max + 31) / 32), 1, 128, 1, 1, true, err,
                             x_b.dev_ptr, w_b.dev_ptr, y_b.dev_ptr, M_max, K, N, softcap));
      assert(burst.submit_and_wait(err));
      float emw = 0.0f;
      for (int32_t m = 0; m < M_max; ++m) {
        for (int32_t n = 0; n < N; ++n) {
          const float exp_v = softcap * std::tanh((y_ref[m * N + n] - bias[n]) / softcap);
          emw = std::max(emw, std::fabs(y[m * N + n] - exp_v));
        }
      }
      std::printf("[roofline_verify] unembed_softcap_q8_0_wmma M=%d max_err=%.6f\n", M_max, emw);
      assert(emw < 5e-3f);
    }

    // Test k_metal_w_o_q8_wmma_sconv_decode (M=4, 8, 16)
    {
      MetalUmaAlloc wc4_b{}, sp_b{}, hlive_b{};
      assert(dev.alloc_shared(static_cast<size_t>(N * 4) * sizeof(float), wc4_b, err));
      assert(dev.alloc_shared(sizeof(kps::keel::hip_ops::ShortConvSpanDesc), sp_b, err));
      assert(dev.alloc_shared(static_cast<size_t>(3 * N) * sizeof(uint16_t), hlive_b, err));
      auto* wc4 = static_cast<float*>(wc4_b.host_ptr);
      for (int32_t i = 0; i < N * 4; ++i) wc4[i] = dist(rng);

      for (int32_t M_cur : {4, 8, 16}) {
        std::memset(hlive_b.host_ptr, 0, static_cast<size_t>(3 * N) * sizeof(uint16_t));
        *static_cast<kps::keel::hip_ops::ShortConvSpanDesc*>(sp_b.host_ptr) = {0, 0, M_cur};
        assert(burst.push_args(*kt.w_o_q8_wmma_sconv_decode, static_cast<uint32_t>((N + 31) / 32), 1, 1, 128, 1, 1, true, err,
                               w_b.dev_ptr, x_b.dev_ptr, y_b.dev_ptr, wc4_b.dev_ptr, sp_b.dev_ptr, int32_t{1},
                               hlive_b.dev_ptr, static_cast<uint16_t*>(nullptr), int32_t{1}, int32_t{0},
                               M_cur, N, K, int32_t{0}));
        assert(burst.submit_and_wait(err));
        const auto* y = static_cast<const float*>(y_b.host_ptr);
        float em = 0.0f;
        const float inv5 = 0.4472135955f;
        for (int32_t c = 0; c < N; ++c) {
          float h0 = 0.0f, h1 = 0.0f, h2 = 0.0f;
          for (int32_t m = 0; m < M_cur; ++m) {
            const float xc = y_ref[m * N + c] - bias[c];
            const float conv = wc4[c * 4 + 0] * h0 + wc4[c * 4 + 1] * h1 +
                               wc4[c * 4 + 2] * h2 + wc4[c * 4 + 3] * xc + xc;
            em = std::max(em, std::fabs(y[m * N + c] - conv * inv5));
            h0 = h1; h1 = h2;
            const uint16_t bf = f32_to_bf16_rne(xc);
            uint32_t u = static_cast<uint32_t>(bf) << 16u;
            std::memcpy(&h2, &u, 4u);
          }
        }
        std::printf("[roofline_verify] w_o_q8_wmma_sconv_decode M=%d max_err=%.6f\n", M_cur, em);
        assert(em < 1e-2f);
      }

      for (int32_t M_cur : {3, 4, 6, 8}) {
        std::memset(hlive_b.host_ptr, 0, static_cast<size_t>(3 * N) * sizeof(uint16_t));
        *static_cast<kps::keel::hip_ops::ShortConvSpanDesc*>(sp_b.host_ptr) = {0, 0, M_cur};
        const MetalKernelInfo* km = (M_cur <= 4) ? kt.w_o_q8_sconv_decode_mr4
                                                 : ((M_cur <= 6) ? kt.w_o_q8_sconv_decode_mr6
                                                                 : kt.w_o_q8_sconv_decode_mr8);
        assert(burst.push_args(*km, static_cast<uint32_t>((N + 3) / 4), 1, 1, 128, 1, 1, true, err,
                               w_b.dev_ptr, x_b.dev_ptr, y_b.dev_ptr, wc4_b.dev_ptr, sp_b.dev_ptr, int32_t{1},
                               hlive_b.dev_ptr, static_cast<uint16_t*>(nullptr), int32_t{1}, int32_t{0},
                               M_cur, N, K, int32_t{0}));
        assert(burst.submit_and_wait(err));
        const auto* y = static_cast<const float*>(y_b.host_ptr);
        float em = 0.0f;
        const float inv5 = 0.4472135955f;
        for (int32_t c = 0; c < N; ++c) {
          float h0 = 0.0f, h1 = 0.0f, h2 = 0.0f;
          for (int32_t m = 0; m < M_cur; ++m) {
            const float xc = y_ref[m * N + c] - bias[c];
            const float conv = wc4[c * 4 + 0] * h0 + wc4[c * 4 + 1] * h1 +
                               wc4[c * 4 + 2] * h2 + wc4[c * 4 + 3] * xc + xc;
            em = std::max(em, std::fabs(y[m * N + c] - conv * inv5));
            h0 = h1; h1 = h2;
            const uint16_t bf = f32_to_bf16_rne(xc);
            uint32_t u = static_cast<uint32_t>(bf) << 16u;
            std::memcpy(&h2, &u, 4u);
          }
        }
        std::printf("[roofline_verify] w_o_q8_sconv_decode_mr M=%d max_err=%.6f\n", M_cur, em);
        assert(em < 1e-2f);
      }
      dev.free_shared(hlive_b); dev.free_shared(sp_b); dev.free_shared(wc4_b);
    }

    dev.free_shared(y_b); dev.free_shared(bias_b); dev.free_shared(x_b); dev.free_shared(w_b);
  }

  // =========================================================================
  // 2b. F32 Router BF16-WMMA GEMM (k_metal_f32_wmma_gemm, F32 & BF16 X)
  // =========================================================================
  {
    const int32_t M_f = 70, N_f = 210, K_f = 512;
    std::mt19937 rng(24680);
    std::uniform_real_distribution<float> dist(-0.25f, 0.25f);
    MetalUmaAlloc w_b{}, xf_b{}, xb_b{}, bias_b{}, y_b{};
    assert(dev.alloc_shared(static_cast<size_t>(N_f * K_f) * sizeof(float), w_b, err));
    assert(dev.alloc_shared(static_cast<size_t>(M_f * K_f) * sizeof(float), xf_b, err));
    assert(dev.alloc_shared(static_cast<size_t>(M_f * K_f) * sizeof(uint16_t), xb_b, err));
    assert(dev.alloc_shared(static_cast<size_t>(N_f) * sizeof(float), bias_b, err));
    assert(dev.alloc_shared(static_cast<size_t>(M_f * N_f) * sizeof(float), y_b, err));
    auto* wf = static_cast<float*>(w_b.host_ptr);
    auto* xf = static_cast<float*>(xf_b.host_ptr);
    auto* xb = static_cast<uint16_t*>(xb_b.host_ptr);
    auto* bf = static_cast<float*>(bias_b.host_ptr);
    for (int32_t i = 0; i < N_f * K_f; ++i) wf[i] = dist(rng);
    for (int32_t i = 0; i < M_f * K_f; ++i) {
      xf[i] = dist(rng);
      xb[i] = f32_to_bf16_rne(xf[i]);
    }
    for (int32_t i = 0; i < N_f; ++i) bf[i] = dist(rng);
    std::vector<float> ref(M_f * N_f);
    for (int32_t m = 0; m < M_f; ++m) {
      for (int32_t n = 0; n < N_f; ++n) {
        double acc = bf[n];
        for (int32_t k = 0; k < K_f; ++k) acc += static_cast<double>(wf[n * K_f + k]) * static_cast<double>(xf[m * K_f + k]);
        ref[m * N_f + n] = static_cast<float>(acc);
      }
    }
    for (int32_t x_is_bf16 : {0, 1}) {
      std::memset(y_b.host_ptr, 0, static_cast<size_t>(M_f * N_f) * sizeof(float));
      assert(burst.push_args(
          *kt.f32_wmma_gemm,
          static_cast<uint32_t>((N_f + 31) / 32), static_cast<uint32_t>((M_f + 63) / 64), 1, 128, 1, 1, true, err,
          w_b.dev_ptr, x_is_bf16 ? xb_b.dev_ptr : xf_b.dev_ptr, bias_b.dev_ptr, y_b.dev_ptr,
          M_f, N_f, K_f, x_is_bf16));
      assert(burst.submit_and_wait(err));
      const auto* y = static_cast<const float*>(y_b.host_ptr);
      float em = 0.0f;
      for (int32_t i = 0; i < M_f * N_f; ++i) em = std::max(em, std::fabs(y[i] - ref[i]));
      std::printf("[roofline_verify] f32_wmma_gemm (M=%d,N=%d,K=%d,x_bf16=%d) max_err=%.6f\n",
                  M_f, N_f, K_f, x_is_bf16, em);
      assert(em < 2e-2f);
    }
    dev.free_shared(y_b); dev.free_shared(bias_b); dev.free_shared(xb_b);
    dev.free_shared(xf_b); dev.free_shared(w_b);
  }

  // =========================================================================
  // 2d. BF16 GEMV multi-row (M=4,6,8) & Fused BF16 LoRA Up+Add (multi-slab)
  // =========================================================================
  {
    const int32_t K_a = 512, rank = 32, n0 = 260, n1 = 135;
    std::mt19937 rng(77123);
    std::uniform_real_distribution<float> dist(-0.25f, 0.25f);
    MetalUmaAlloc a0_b{}, a1_b{}, b0_b{}, b1_b{}, x_b{}, z_b{}, y0_b{}, y1_b{};
    assert(dev.alloc_shared(static_cast<size_t>(rank * K_a) * sizeof(uint16_t), a0_b, err));
    assert(dev.alloc_shared(static_cast<size_t>(rank * K_a) * sizeof(uint16_t), a1_b, err));
    assert(dev.alloc_shared(static_cast<size_t>(n0 * rank) * sizeof(uint16_t), b0_b, err));
    assert(dev.alloc_shared(static_cast<size_t>(n1 * rank) * sizeof(uint16_t), b1_b, err));
    assert(dev.alloc_shared(static_cast<size_t>(12 * K_a) * sizeof(float), x_b, err));
    assert(dev.alloc_shared(static_cast<size_t>(2 * 12 * rank) * sizeof(float), z_b, err));
    assert(dev.alloc_shared(static_cast<size_t>(12 * n0) * sizeof(float), y0_b, err));
    assert(dev.alloc_shared(static_cast<size_t>(12 * n1) * sizeof(float), y1_b, err));
    auto bf16_f = [](uint16_t b) { uint32_t u = uint32_t(b) << 16u; float f; std::memcpy(&f, &u, 4u); return f; };
    auto* a0 = static_cast<uint16_t*>(a0_b.host_ptr);
    auto* a1 = static_cast<uint16_t*>(a1_b.host_ptr);
    auto* b0 = static_cast<uint16_t*>(b0_b.host_ptr);
    auto* b1 = static_cast<uint16_t*>(b1_b.host_ptr);
    auto* xf = static_cast<float*>(x_b.host_ptr);
    for (int32_t i = 0; i < rank * K_a; ++i) { a0[i] = f32_to_bf16_rne(dist(rng)); a1[i] = f32_to_bf16_rne(dist(rng)); }
    for (int32_t i = 0; i < n0 * rank; ++i) b0[i] = f32_to_bf16_rne(dist(rng));
    for (int32_t i = 0; i < n1 * rank; ++i) b1[i] = f32_to_bf16_rne(dist(rng));
    for (int32_t i = 0; i < 12 * K_a; ++i) xf[i] = dist(rng);

    for (int32_t M_l : {4, 6, 8, 11}) {
      auto* y0 = static_cast<float*>(y0_b.host_ptr);
      auto* y1 = static_cast<float*>(y1_b.host_ptr);
      std::vector<float> y0_init(M_l * n0), y1_init(M_l * n1);
      for (int32_t i = 0; i < M_l * n0; ++i) y0[i] = y0_init[i] = dist(rng);
      for (int32_t i = 0; i < M_l * n1; ++i) y1[i] = y1_init[i] = dist(rng);

      kps::keel::hip_gemm_moe::hip_kernels::FusedGemvSlabs6 sl_dn{}, sl_up{};
      sl_dn.w[0] = static_cast<const uint16_t*>(a0_b.dev_ptr);
      sl_dn.w[1] = static_cast<const uint16_t*>(a1_b.dev_ptr);
      sl_dn.y[0] = static_cast<float*>(z_b.dev_ptr);
      sl_dn.y[1] = static_cast<float*>(z_b.dev_ptr) + static_cast<size_t>(M_l * rank);
      sl_dn.n[0] = rank; sl_dn.n[1] = rank;
      sl_dn.off[0] = 0; sl_dn.off[1] = rank; sl_dn.off[2] = 2 * rank;

      sl_up.w[0] = static_cast<const uint16_t*>(b0_b.dev_ptr);
      sl_up.w[1] = static_cast<const uint16_t*>(b1_b.dev_ptr);
      sl_up.y[0] = static_cast<float*>(y0_b.dev_ptr);
      sl_up.y[1] = static_cast<float*>(y1_b.dev_ptr);
      sl_up.n[0] = n0; sl_up.n[1] = n1;
      sl_up.off[0] = 0;
      sl_up.off[1] = (n0 + 127) / 128;
      sl_up.off[2] = sl_up.off[1] + (n1 + 127) / 128;

      assert(burst.push_args(*kt.bf16_gemv_fused6, static_cast<uint32_t>((sl_dn.off[2] + 3) / 4),
                             1, 1, 128, 1, 1, true, err,
                             sl_dn, x_b.dev_ptr, static_cast<const float*>(nullptr), M_l, K_a, int32_t{2}));
      assert(burst.push_args(*kt.bf16_lora_up_add_fused6, static_cast<uint32_t>(sl_up.off[2]),
                             1, 1, 128, 1, 1, true, err,
                             sl_up, z_b.dev_ptr, M_l, rank, int32_t{2}));
      assert(burst.submit_and_wait(err));

      float em = 0.0f;
      for (int32_t s = 0; s < 2; ++s) {
        const uint16_t* ap = (s == 0) ? a0 : a1;
        const uint16_t* bp = (s == 0) ? b0 : b1;
        const int32_t ns = (s == 0) ? n0 : n1;
        const float* yg = (s == 0) ? y0 : y1;
        const auto& yi = (s == 0) ? y0_init : y1_init;
        for (int32_t m = 0; m < M_l; ++m) {
          std::vector<float> zr(rank, 0.0f);
          for (int32_t r = 0; r < rank; ++r) {
            float acc = 0.0f;
            for (int32_t k = 0; k < K_a; ++k) acc += bf16_f(ap[r * K_a + k]) * xf[m * K_a + k];
            zr[r] = acc;
          }
          for (int32_t n = 0; n < ns; ++n) {
            float acc = yi[m * ns + n];
            for (int32_t r = 0; r < rank; ++r) acc += bf16_f(bp[n * rank + r]) * zr[r];
            em = std::max(em, std::fabs(yg[m * ns + n] - acc));
          }
        }
      }
      std::printf("[roofline_verify] bf16_lora_fused6 (M=%d,rank=%d) max_err=%.6f\n", M_l, rank, em);
      assert(em < 1e-4f);
    }
    dev.free_shared(y1_b); dev.free_shared(y0_b); dev.free_shared(z_b); dev.free_shared(x_b);
    dev.free_shared(b1_b); dev.free_shared(b0_b); dev.free_shared(a1_b); dev.free_shared(a0_b);
  }

  // =========================================================================
  // 3. MoE SOA IQ2_XXS W13 & IQ2_S W2 (Decode cnt=1,4,8 & Prefill 8-SG 64x64)
  // =========================================================================
  {
    using namespace kps::keel::inkwell_moe_soa;
    const int32_t D = 512, inter = 256, M_moe = 64;
    std::mt19937 rng(34567);
    std::uniform_int_distribution<uint32_t> bdist(0u, 255u);
    std::uniform_real_distribution<float> xdist(-0.5f, 0.5f);
    std::uniform_real_distribution<float> s13(0.0001f, 0.0005f);
    std::uniform_real_distribution<float> s2(0.00005f, 0.0002f);

    const size_t w13_bytes = iq2xxs_w13_soa_expert_bytes(D, inter);
    const size_t w2_bytes = iq2s_w2_soa_expert_bytes(D, inter);
    std::vector<uint8_t> raw_w13(w13_bytes), soa_w13(w13_bytes);
    std::vector<uint8_t> raw_w2(w2_bytes), soa_w2(w2_bytes);
    for (int32_t r = 0; r < 2 * inter; ++r) {
      for (int32_t b = 0; b < D / 256; ++b) {
        uint8_t* blk = raw_w13.data() + (static_cast<size_t>(r) * (D / 256) + b) * 66u;
        detail::host_store_u16(blk, detail::host_f32_to_f16_bits(s13(rng)));
        for (int32_t k = 2; k < 66; ++k) blk[k] = static_cast<uint8_t>(bdist(rng));
      }
    }
    for (int32_t r = 0; r < D; ++r) {
      for (int32_t b = 0; b < inter / 256; ++b) {
        uint8_t* blk = raw_w2.data() + (static_cast<size_t>(r) * (inter / 256) + b) * 82u;
        detail::host_store_u16(blk, detail::host_f32_to_f16_bits(s2(rng)));
        for (int32_t k = 2; k < 82; ++k) blk[k] = static_cast<uint8_t>(bdist(rng));
      }
    }
    assert(repack_iq2xxs_w13_expert_soa(raw_w13.data(), soa_w13.data(), D, inter));
    assert(repack_iq2s_w2_expert_soa(raw_w2.data(), soa_w2.data(), D, inter));

    MetalUmaAlloc gu_b{}, dn_b{}, x_b{}, mid_b{}, out_b{}, tk_b{}, btok_b{}, bslot_b{}, cb_b{};
    assert(dev.alloc_shared(w13_bytes, gu_b, err));
    assert(dev.alloc_shared(w2_bytes, dn_b, err));
    assert(dev.alloc_shared(static_cast<size_t>(M_moe * D) * sizeof(float), x_b, err));
    assert(dev.alloc_shared(static_cast<size_t>(M_moe * inter) * sizeof(float), mid_b, err));
    assert(dev.alloc_shared(static_cast<size_t>(M_moe * D) * sizeof(float), out_b, err));
    assert(dev.alloc_shared(sizeof(kps::keel::hip_gemm_moe::ExpertTileTicket), tk_b, err));
    assert(dev.alloc_shared(static_cast<size_t>(M_moe) * sizeof(int32_t), btok_b, err));
    assert(dev.alloc_shared(static_cast<size_t>(M_moe) * sizeof(int32_t), bslot_b, err));
    const auto& iq2s_cb = kps::keel::quant::gguf_iq2s_format_codebook();
    assert(dev.alloc_shared(iq2s_cb.size() * sizeof(uint64_t), cb_b, err));
    std::memcpy(gu_b.host_ptr, soa_w13.data(), w13_bytes);
    std::memcpy(dn_b.host_ptr, soa_w2.data(), w2_bytes);
    std::memcpy(cb_b.host_ptr, iq2s_cb.data(), iq2s_cb.size() * sizeof(uint64_t));

    auto* xp = static_cast<float*>(x_b.host_ptr);
    for (int32_t i = 0; i < M_moe * D; ++i) xp[i] = xdist(rng);
    auto* btok = static_cast<int32_t*>(btok_b.host_ptr);
    auto* bslot = static_cast<int32_t*>(bslot_b.host_ptr);
    for (int32_t i = 0; i < M_moe; ++i) { btok[i] = i; bslot[i] = i; }

    std::vector<float> mid_ref(M_moe * inter), out_ref(M_moe * D);
    for (int32_t m = 0; m < M_moe; ++m) {
      assert(host_w13_iq2xxs_soa_fdot2_ref(
          soa_w13.data(), xp + m * D, mid_ref.data() + m * inter, D, inter,
          kps::keel::hip_gemm_moe::kDefaultSituBeta, kps::keel::hip_gemm_moe::kDefaultSituLinearBeta));
      assert(host_w2_iq2s_soa_fdot2_ref(
          soa_w2.data(), mid_ref.data() + m * inter, out_ref.data() + m * D,
          D, inter, inter));
    }

    for (int32_t cnt : {1, 3, 4, 5, 6, 8, 10}) {
      *static_cast<kps::keel::hip_gemm_moe::ExpertTileTicket*>(tk_b.host_ptr) = {0, 0, cnt};
      const MetalKernelInfo* kw13 = (cnt == 1) ? kt.moe_w13_iq2xxs_soa_decode_mc1
                                               : ((cnt <= 4) ? kt.moe_w13_iq2xxs_soa_decode_mc4
                                                             : ((cnt <= 6) ? kt.moe_w13_iq2xxs_soa_decode_mc6
                                                                           : kt.moe_w13_iq2xxs_soa_decode_mc8));
      const MetalKernelInfo* kw2 = (cnt == 1) ? kt.moe_w2_iq2s_soa_decode_mc1
                                              : ((cnt <= 4) ? kt.moe_w2_iq2s_soa_decode_mc4
                                                            : ((cnt <= 6) ? kt.moe_w2_iq2s_soa_decode_mc6
                                                                          : kt.moe_w2_iq2s_soa_decode_mc8));
      assert(burst.push_args(*kw13, static_cast<uint32_t>((inter + 7) / 8), 1, 1, 128, 1, 1, true, err,
                             gu_b.dev_ptr, static_cast<uint64_t>(w13_bytes), x_b.dev_ptr, tk_b.dev_ptr,
                             btok_b.dev_ptr, bslot_b.dev_ptr, mid_b.dev_ptr, D, inter,
                             kps::keel::hip_gemm_moe::kDefaultSituBeta,
                             kps::keel::hip_gemm_moe::kDefaultSituLinearBeta));
      assert(burst.push_args(*kw2, static_cast<uint32_t>((D + 15) / 16), 1, 1, 128, 1, 1, true, err,
                             dn_b.dev_ptr, static_cast<uint64_t>(w2_bytes), mid_b.dev_ptr, tk_b.dev_ptr,
                             bslot_b.dev_ptr, cb_b.dev_ptr, out_b.dev_ptr, D, inter, inter));
      assert(burst.submit_and_wait(err));
      const auto* gm = static_cast<const float*>(mid_b.host_ptr);
      const auto* go = static_cast<const float*>(out_b.host_ptr);
      float em13 = 0.0f, em2 = 0.0f;
      for (int32_t i = 0; i < cnt * inter; ++i) em13 = std::max(em13, std::fabs(gm[i] - mid_ref[i]));
      for (int32_t i = 0; i < cnt * D; ++i) em2 = std::max(em2, std::fabs(go[i] - out_ref[i]));
      std::printf("[roofline_verify] moe_soa_decode cnt=%d w13_err=%.6f w2_err=%.6f\n", cnt, em13, em2);
      assert(em13 < 2e-2f);
      assert(em2 < 2e-2f);
    }

    // Prefill W13 & W2 (4-SG BK=64 W13 & uint4 s_blk W2: test small tail M=12, full M=32, multi-tile M=45, and FP16 d_mid!)
    for (int32_t m_test : {12, 32, 45}) {
      *static_cast<kps::keel::hip_gemm_moe::ExpertTileTicket*>(tk_b.host_ptr) = {0, 0, m_test};
      for (int32_t mid_fmt : {0, 2}) {
        std::memset(mid_b.host_ptr, 0, static_cast<size_t>(M_moe * inter) * sizeof(float));
        std::memset(out_b.host_ptr, 0, static_cast<size_t>(M_moe * D) * sizeof(float));
        assert(burst.push_args(*kt.moe_w13_iq2xxs_soa_prefill, static_cast<uint32_t>((inter + 31) / 32), 1, 1, 128, 1, 1, true, err,
                               gu_b.dev_ptr, static_cast<uint64_t>(w13_bytes), x_b.dev_ptr, tk_b.dev_ptr,
                               btok_b.dev_ptr, bslot_b.dev_ptr, mid_b.dev_ptr, D, inter,
                               kps::keel::hip_gemm_moe::kDefaultSituBeta,
                               kps::keel::hip_gemm_moe::kDefaultSituLinearBeta,
                               int32_t{0}, mid_fmt));
        assert(burst.push_args(*kt.moe_w2_iq2s_soa_prefill, static_cast<uint32_t>((D + 63) / 64), 1, 1, 128, 1, 1, true, err,
                               dn_b.dev_ptr, static_cast<uint64_t>(w2_bytes), mid_b.dev_ptr, tk_b.dev_ptr,
                               bslot_b.dev_ptr, cb_b.dev_ptr, out_b.dev_ptr, D, inter, inter,
                               mid_fmt, int32_t{0}));
        assert(burst.submit_and_wait(err));
        const auto* go = static_cast<const float*>(out_b.host_ptr);
        float em13 = 0.0f, em2 = 0.0f;
        if (mid_fmt == 0) {
          const auto* gm = static_cast<const float*>(mid_b.host_ptr);
          for (int32_t i = 0; i < m_test * inter; ++i) em13 = std::max(em13, std::fabs(gm[i] - mid_ref[i]));
        }
        for (int32_t i = 0; i < m_test * D; ++i) em2 = std::max(em2, std::fabs(go[i] - out_ref[i]));
        std::printf("[roofline_verify] moe_soa_prefill M=%d mid_fmt=%d w13_err=%.6f w2_err=%.6f\n", m_test, mid_fmt, em13, em2);
        assert(em13 < 2e-2f);
        assert(em2 < 2e-2f);
      }
    }

    dev.free_shared(cb_b); dev.free_shared(bslot_b); dev.free_shared(btok_b); dev.free_shared(tk_b);
    dev.free_shared(out_b); dev.free_shared(mid_b); dev.free_shared(x_b); dev.free_shared(dn_b); dev.free_shared(gu_b);
  }

  // =========================================================================
  // 4. Metal Ops: ShortConv4 Prefill, RelPos Bias Proj, Parallel Tickets
  // =========================================================================
  {
    // 4a. ShortConv4 prefill (static & dyn_w)
    const int32_t ch = 512, n_rows = 64, hd_dyn = 128, n_kv = ch / hd_dyn, rows_per_wg = 32;
    std::mt19937 rng(45678);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
    MetalUmaAlloc x_b{}, y_b{}, w_b{}, dw_b{}, sp_b{}, h_b{};
    assert(dev.alloc_shared(n_rows * ch * sizeof(float), x_b, err));
    assert(dev.alloc_shared(n_rows * ch * sizeof(float), y_b, err));
    assert(dev.alloc_shared(ch * 4 * sizeof(float), w_b, err));
    assert(dev.alloc_shared(n_rows * n_kv * 4 * sizeof(float), dw_b, err));
    assert(dev.alloc_shared(sizeof(kps::keel::hip_ops::ShortConvSpanDesc), sp_b, err));
    assert(dev.alloc_shared(3 * ch * sizeof(uint16_t), h_b, err));
    auto* xp = static_cast<float*>(x_b.host_ptr);
    auto* wp = static_cast<float*>(w_b.host_ptr);
    auto* dwp = static_cast<float*>(dw_b.host_ptr);
    auto* hp = static_cast<uint16_t*>(h_b.host_ptr);
    for (int32_t i = 0; i < n_rows * ch; ++i) xp[i] = dist(rng);
    for (int32_t i = 0; i < ch * 4; ++i) wp[i] = dist(rng);
    for (int32_t i = 0; i < n_rows * n_kv * 4; ++i) dwp[i] = dist(rng);
    for (int32_t i = 0; i < 3 * ch; ++i) hp[i] = f32_to_bf16_rne(dist(rng));
    *static_cast<kps::keel::hip_ops::ShortConvSpanDesc*>(sp_b.host_ptr) = {0, 0, n_rows};

    for (int use_dyn : {0, 1}) {
      assert(burst.push_args(*kt.shortconv4_prefill_f32,
                             static_cast<uint32_t>((ch + 255) / 256),
                             static_cast<uint32_t>((n_rows + rows_per_wg - 1) / rows_per_wg), 1, 256, 1, 1, true, err,
                             x_b.dev_ptr, y_b.dev_ptr, w_b.dev_ptr,
                             use_dyn ? dw_b.dev_ptr : static_cast<const float*>(nullptr),
                             use_dyn ? hd_dyn : int32_t{0},
                             sp_b.dev_ptr, int32_t{1}, h_b.dev_ptr, h_b.dev_ptr,
                             int32_t{1}, int32_t{0}, ch, int32_t{0}, rows_per_wg));
      assert(burst.submit_and_wait(err));
      const auto* yp = static_cast<const float*>(y_b.host_ptr);
      float em = 0.0f;
      const float inv_n = use_dyn ? (1.0f / 3.0f) : 0.4472135955f;
      for (int32_t c = 0; c < ch; ++c) {
        auto h_val = [&](int idx) {
          uint32_t u = static_cast<uint32_t>(hp[idx * ch + c]) << 16u;
          float f; std::memcpy(&f, &u, 4u); return f;
        };
        float x0 = h_val(0), x1 = h_val(1), x2 = h_val(2);
        const int32_t kvh = c / hd_dyn;
        for (int32_t r = 0; r < n_rows; ++r) {
          const float x3 = xp[r * ch + c];
          float w0 = wp[c * 4 + 0], w1 = wp[c * 4 + 1], w2 = wp[c * 4 + 2], w3 = wp[c * 4 + 3];
          if (use_dyn) {
            const float* dw = dwp + (r * n_kv + kvh) * 4;
            w3 += dw[0]; w2 += dw[1]; w1 += dw[2]; w0 += dw[3];
          }
          const float ref = (w0 * x0 + w1 * x1 + w2 * x2 + w3 * x3 + x3) * inv_n;
          em = std::max(em, std::fabs(yp[r * ch + c] - ref));
          x0 = x1; x1 = x2; x2 = x3;
        }
      }
      std::printf("[roofline_verify] shortconv4_prefill dyn=%d max_err=%.6f\n", use_dyn, em);
      assert(em < 1e-4f);
    }
    dev.free_shared(h_b); dev.free_shared(sp_b); dev.free_shared(dw_b);
    dev.free_shared(w_b); dev.free_shared(y_b); dev.free_shared(x_b);

    // 4b. RelPos bias projection (+ optional tiled16 & bounded)
    {
      const int32_t M_r = 4, H_r = 24, d_rel = 16, rel_ext = 512, active_ext = 192;
      MetalUmaAlloc rc_b{}, rw_b{}, ro_b{}, ro2_b{};
      assert(dev.alloc_shared(M_r * H_r * d_rel * sizeof(float), rc_b, err));
      assert(dev.alloc_shared(rel_ext * d_rel * sizeof(float), rw_b, err));
      assert(dev.alloc_shared(M_r * H_r * rel_ext * sizeof(float), ro_b, err));
      assert(dev.alloc_shared(M_r * H_r * rel_ext * sizeof(float), ro2_b, err));
      auto* rc = static_cast<float*>(rc_b.host_ptr);
      auto* rw = static_cast<float*>(rw_b.host_ptr);
      for (int32_t i = 0; i < M_r * H_r * d_rel; ++i) rc[i] = dist(rng);
      for (int32_t i = 0; i < rel_ext * d_rel; ++i) rw[i] = dist(rng);

      assert(burst.push_args(*kt.relpos_bias_proj_f32,
                             static_cast<uint32_t>((rel_ext + 255) / 256),
                             static_cast<uint32_t>(H_r), static_cast<uint32_t>(M_r), 256, 1, 1, true, err,
                             rc_b.dev_ptr, rw_b.dev_ptr, ro_b.dev_ptr, M_r, H_r, d_rel, rel_ext));
      assert(burst.submit_and_wait(err));
      const auto* ro = static_cast<const float*>(ro_b.host_ptr);
      float em = 0.0f;
      for (int32_t rh = 0; rh < M_r * H_r; ++rh) {
        for (int32_t d = 0; d < rel_ext; ++d) {
          float acc = 0.0f;
          for (int32_t k = 0; k < d_rel; ++k) acc += rc[rh * d_rel + k] * rw[d * d_rel + k];
          em = std::max(em, std::fabs(ro[rh * rel_ext + d] - acc));
        }
      }
      assert(em < 1e-4f);

      const MetalKernelInfo* k_tiled = nullptr;
      if (mod.resolve("k_metal_relpos_bias_proj_tiled16_f32", k_tiled, err)) {
        const int32_t total_rh = M_r * H_r;
        assert(burst.push_args(*k_tiled, static_cast<uint32_t>((rel_ext + 63) / 64),
                               static_cast<uint32_t>((total_rh + 31) / 32), 1, 256, 1, 1, true, err,
                               rc_b.dev_ptr, rw_b.dev_ptr, ro2_b.dev_ptr, total_rh, rel_ext));
        assert(burst.submit_and_wait(err));
        const auto* ro2 = static_cast<const float*>(ro2_b.host_ptr);
        float em2 = 0.0f;
        for (int32_t i = 0; i < total_rh * rel_ext; ++i) em2 = std::max(em2, std::fabs(ro2[i] - ro[i]));
        std::printf("[roofline_verify] relpos_bias_proj_tiled16 max_err=%.6f\n", em2);
        assert(em2 < 1e-4f);
      }

      const MetalKernelInfo* k_bounded = nullptr;
      if (mod.resolve("k_metal_relpos_bias_proj_tiled16_bounded_f32", k_bounded, err)) {
        std::memset(ro2_b.host_ptr, 0, M_r * H_r * rel_ext * sizeof(float));
        const int32_t total_rh = M_r * H_r;
        assert(burst.push_args(*k_bounded, static_cast<uint32_t>((active_ext + 63) / 64),
                               static_cast<uint32_t>((total_rh + 31) / 32), 1, 256, 1, 1, true, err,
                               rc_b.dev_ptr, rw_b.dev_ptr, ro2_b.dev_ptr, total_rh, rel_ext, active_ext));
        assert(burst.submit_and_wait(err));
        const auto* ro2 = static_cast<const float*>(ro2_b.host_ptr);
        float em2 = 0.0f;
        for (int32_t rh = 0; rh < total_rh; ++rh) {
          for (int32_t d = 0; d < active_ext; ++d) {
            em2 = std::max(em2, std::fabs(ro2[rh * rel_ext + d] - ro[rh * rel_ext + d]));
          }
        }
        std::printf("[roofline_verify] relpos_bias_proj_tiled16_bounded max_err=%.6f\n", em2);
        assert(em2 < 1e-4f);
      }
      dev.free_shared(ro2_b); dev.free_shared(ro_b); dev.free_shared(rw_b); dev.free_shared(rc_b);
    }

    // 4c. Parallel moe_build_tickets parity (when present)
    {
      const MetalKernelInfo *k_hist = nullptr, *k_scan = nullptr, *k_scat = nullptr;
      if (mod.resolve("k_metal_moe_hist_blocks", k_hist, err) &&
          mod.resolve("k_metal_moe_scan_tickets", k_scan, err) &&
          mod.resolve("k_metal_moe_scatter_slots", k_scat, err)) {
        const int32_t M_t = 512, n_exp = 128, top_k = 8, total = M_t * top_k, tile_rows = 64, max_tk = 256;
        MetalUmaAlloc ids_b{}, blk_b{}, eoff1_b{}, eoff2_b{}, btok1_b{}, btok2_b{}, bsl1_b{}, bsl2_b{};
        MetalUmaAlloc tk1_b{}, tk2_b{}, nt1_b{}, nt2_b{}, s2b1_b{}, s2b2_b{};
        assert(dev.alloc_shared(total * sizeof(int32_t), ids_b, err));
        assert(dev.alloc_shared(40 * 256 * sizeof(int32_t), blk_b, err));
        assert(dev.alloc_shared((n_exp + 1) * sizeof(int32_t), eoff1_b, err));
        assert(dev.alloc_shared((n_exp + 1) * sizeof(int32_t), eoff2_b, err));
        assert(dev.alloc_shared(total * sizeof(int32_t), btok1_b, err));
        assert(dev.alloc_shared(total * sizeof(int32_t), btok2_b, err));
        assert(dev.alloc_shared(total * sizeof(int32_t), bsl1_b, err));
        assert(dev.alloc_shared(total * sizeof(int32_t), bsl2_b, err));
        assert(dev.alloc_shared(max_tk * sizeof(kps::keel::hip_gemm_moe::ExpertTileTicket), tk1_b, err));
        assert(dev.alloc_shared(max_tk * sizeof(kps::keel::hip_gemm_moe::ExpertTileTicket), tk2_b, err));
        assert(dev.alloc_shared(sizeof(int32_t), nt1_b, err));
        assert(dev.alloc_shared(sizeof(int32_t), nt2_b, err));
        assert(dev.alloc_shared(total * sizeof(int32_t), s2b1_b, err));
        assert(dev.alloc_shared(total * sizeof(int32_t), s2b2_b, err));

        auto* ids = static_cast<int32_t*>(ids_b.host_ptr);
        for (int32_t i = 0; i < total; ++i) ids[i] = static_cast<int32_t>(rng() % n_exp);

        assert(burst.push_args(*kt.moe_build_tickets, 1, 1, 1, 256, 1, 1, true, err,
                               ids_b.dev_ptr, M_t, n_exp, top_k, tile_rows, max_tk,
                               eoff1_b.dev_ptr, btok1_b.dev_ptr, bsl1_b.dev_ptr,
                               tk1_b.dev_ptr, nt1_b.dev_ptr, s2b1_b.dev_ptr));
        assert(burst.push_args(*k_hist, 40, 1, 1, 256, 1, 1, true, err,
                               ids_b.dev_ptr, total, n_exp, blk_b.dev_ptr));
        assert(burst.push_args(*k_scan, 1, 1, 1, 256, 1, 1, true, err,
                               blk_b.dev_ptr, n_exp, tile_rows, max_tk,
                               eoff2_b.dev_ptr, tk2_b.dev_ptr, nt2_b.dev_ptr));
        assert(burst.push_args(*k_scat, 40, 1, 1, 256, 1, 1, true, err,
                               ids_b.dev_ptr, total, n_exp, top_k, blk_b.dev_ptr,
                               btok2_b.dev_ptr, bsl2_b.dev_ptr, s2b2_b.dev_ptr));
        assert(burst.submit_and_wait(err));

        const int32_t nt1 = *static_cast<const int32_t*>(nt1_b.host_ptr);
        const int32_t nt2 = *static_cast<const int32_t*>(nt2_b.host_ptr);
        assert(nt1 == nt2 && nt1 > 0);
        assert(std::memcmp(eoff1_b.host_ptr, eoff2_b.host_ptr, (n_exp + 1) * sizeof(int32_t)) == 0);
        assert(std::memcmp(tk1_b.host_ptr, tk2_b.host_ptr, max_tk * sizeof(kps::keel::hip_gemm_moe::ExpertTileTicket)) == 0);
        // Verify every slot mapped into its expert's exact bucket range uniquely.
        const auto* eoff = static_cast<const int32_t*>(eoff2_b.host_ptr);
        const auto* btok2 = static_cast<const int32_t*>(btok2_b.host_ptr);
        const auto* bsl2 = static_cast<const int32_t*>(bsl2_b.host_ptr);
        const auto* s2b2 = static_cast<const int32_t*>(s2b2_b.host_ptr);
        std::vector<uint8_t> seen(total, 0u);
        for (int32_t s = 0; s < total; ++s) {
          const int32_t dst = s2b2[s];
          const int32_t e = ids[s];
          assert(dst >= eoff[e] && dst < eoff[e + 1]);
          assert(seen[dst] == 0u);
          seen[dst] = 1u;
          assert(bsl2[dst] == s && btok2[dst] == s / top_k);
        }
        std::printf("[roofline_verify] parallel moe_hist/scan/scatter tickets=%d exact parity OK\n", nt2);

        dev.free_shared(s2b2_b); dev.free_shared(s2b1_b);
        dev.free_shared(nt2_b); dev.free_shared(nt1_b);
        dev.free_shared(tk2_b); dev.free_shared(tk1_b);
        dev.free_shared(bsl2_b); dev.free_shared(bsl1_b);
        dev.free_shared(btok2_b); dev.free_shared(btok1_b);
        dev.free_shared(eoff2_b); dev.free_shared(eoff1_b);
        dev.free_shared(blk_b); dev.free_shared(ids_b);
      }
    }
  }

  // =========================================================================
  // 5. Realistic Inkling-2 Microbenchmarks (enabled via ANNUL_METAL_BENCH=1)
  // =========================================================================
  if (run_bench) {
    std::printf("\n=== APPLE SILICON METAL 3.1 ROOFLINE MICROBENCH (%s) ===\n", dev.device_name().c_str());

    // 5a. FlashAttention Prefill (H=24, KV=8, seq=512, hd=128, swa_win=512, rel_extent=512)
    {
      const int32_t H = 24, KV = 8, hd = 128, seq = 512, pt_tok = 64, max_pages = 16, rel_ext = 512;
      MetalUmaAlloc rows_b{}, q_b{}, pt_b{}, pk16_b{}, pv16_b{}, pk4_b{}, pv4_b{}, sk_b{}, sv_b{};
      MetalUmaAlloc rclip_b{}, rbw_b{}, sink_b{}, gate_b{}, out_b{};
      assert(dev.alloc_shared(seq * sizeof(kps::keel::hip_ops::QrkvRowMeta), rows_b, err));
      assert(dev.alloc_shared(seq * H * hd * sizeof(float), q_b, err));
      assert(dev.alloc_shared(max_pages * sizeof(int32_t), pt_b, err));
      assert(dev.alloc_shared(max_pages * pt_tok * KV * hd * sizeof(uint16_t), pk16_b, err));
      assert(dev.alloc_shared(max_pages * pt_tok * KV * hd * sizeof(uint16_t), pv16_b, err));
      assert(dev.alloc_shared(max_pages * pt_tok * KV * 64, pk4_b, err));
      assert(dev.alloc_shared(max_pages * pt_tok * KV * 64, pv4_b, err));
      assert(dev.alloc_shared(max_pages * pt_tok * KV * sizeof(uint16_t), sk_b, err));
      assert(dev.alloc_shared(max_pages * pt_tok * KV * sizeof(uint16_t), sv_b, err));
      assert(dev.alloc_shared(seq * H * 16 * sizeof(float), rclip_b, err));
      assert(dev.alloc_shared(rel_ext * 16 * sizeof(float), rbw_b, err));
      assert(dev.alloc_shared(seq * H * sizeof(float), sink_b, err));
      assert(dev.alloc_shared(seq * H * hd * sizeof(float), gate_b, err));
      assert(dev.alloc_shared(seq * H * hd * sizeof(float), out_b, err));
      auto* rows = static_cast<kps::keel::hip_ops::QrkvRowMeta*>(rows_b.host_ptr);
      for (int32_t i = 0; i < seq; ++i) rows[i] = {0, i};
      auto* pt = static_cast<int32_t*>(pt_b.host_ptr);
      for (int32_t p = 0; p < max_pages; ++p) pt[p] = p;
      // Fill with realistic non-zero random activations so online softmax rescale triggers realistically!
      {
        std::mt19937 brng(999);
        std::uniform_real_distribution<float> bdist(-0.5f, 0.5f);
        auto* qp = static_cast<float*>(q_b.host_ptr);
        for (int32_t i = 0; i < seq * H * hd; ++i) qp[i] = bdist(brng);
        auto* pk16 = static_cast<uint16_t*>(pk16_b.host_ptr);
        auto* pv16 = static_cast<uint16_t*>(pv16_b.host_ptr);
        for (int32_t i = 0; i < seq * KV * hd; ++i) {
          pk16[i] = f32_to_f16_simple(bdist(brng));
          pv16[i] = f32_to_f16_simple(bdist(brng));
        }
        auto* rcp = static_cast<float*>(rclip_b.host_ptr);
        for (int32_t i = 0; i < seq * H * 16; ++i) rcp[i] = bdist(brng);
        auto* rwp = static_cast<float*>(rbw_b.host_ptr);
        for (int32_t i = 0; i < rel_ext * 16; ++i) rwp[i] = bdist(brng);
      }
      const uint32_t gy = static_cast<uint32_t>((seq + 31) / 32);

      const double us_swa = bench_gpu_batched_us(burst, err, 2, 6, 4, [&] {
        assert(burst.push_args(*kt.flash_attn_prefill_swa_f16, static_cast<uint32_t>(H), gy, 1, 128, 1, 1, true, err,
                               rows_b.dev_ptr, int32_t{0}, seq, q_b.dev_ptr, pt_b.dev_ptr, max_pages,
                               pk16_b.dev_ptr, pv16_b.dev_ptr, static_cast<const float*>(nullptr),
                               sink_b.dev_ptr, gate_b.dev_ptr, out_b.dev_ptr,
                               H, KV, hd, pt_tok, int32_t{512}, int32_t{512}, rel_ext, true,
                               rclip_b.dev_ptr, rbw_b.dev_ptr, static_cast<uint16_t*>(nullptr)));
      });
      const double us_tq4 = bench_gpu_batched_us(burst, err, 2, 6, 4, [&] {
        assert(burst.push_args(*kt.flash_attn_prefill_global_tq4, static_cast<uint32_t>(H), gy, 1, 128, 1, 1, true, err,
                               rows_b.dev_ptr, int32_t{0}, seq, q_b.dev_ptr, pt_b.dev_ptr, max_pages,
                               pk4_b.dev_ptr, pv4_b.dev_ptr, sk_b.dev_ptr, sv_b.dev_ptr,
                               static_cast<const float*>(nullptr),
                               sink_b.dev_ptr, gate_b.dev_ptr, out_b.dev_ptr,
                               H, KV, hd, pt_tok, int32_t{512}, int32_t{0}, rel_ext, false,
                               rclip_b.dev_ptr, rbw_b.dev_ptr, static_cast<uint16_t*>(nullptr)));
      });
      std::printf("[BENCH] flash_attn_prefill (H=24,KV=8,seq=512,maxThr=%u/%u): swa_f16=%.1f us | global_tq4=%.1f us\n",
                  kt.flash_attn_prefill_swa_f16->max_threads_per_threadgroup,
                  kt.flash_attn_prefill_global_tq4->max_threads_per_threadgroup,
                  us_swa, us_tq4);

      const MetalKernelInfo *k_d8_swa = nullptr, *k_d8_tq4 = nullptr;
      if (mod.resolve("k_metal_flash_attn_prefill_dsplit8_swa_f16", k_d8_swa, err) &&
          mod.resolve("k_metal_flash_attn_prefill_dsplit8_global_tq4", k_d8_tq4, err)) {
        const uint32_t d8_gy = static_cast<uint32_t>((seq + 31) / 32);
        const double us_d8_swa = bench_gpu_batched_us(burst, err, 2, 6, 4, [&] {
          assert(burst.push_args(*k_d8_swa, static_cast<uint32_t>(H), d8_gy, 1, 256, 1, 1, true, err,
                                 rows_b.dev_ptr, int32_t{0}, seq, q_b.dev_ptr, pt_b.dev_ptr, max_pages,
                                 pk16_b.dev_ptr, pv16_b.dev_ptr, static_cast<const float*>(nullptr),
                                 sink_b.dev_ptr, gate_b.dev_ptr, out_b.dev_ptr,
                                 H, KV, hd, pt_tok, int32_t{512}, int32_t{512}, rel_ext, true,
                                 rclip_b.dev_ptr, rbw_b.dev_ptr, static_cast<uint16_t*>(nullptr)));
        });
        const double us_d8_tq4 = bench_gpu_batched_us(burst, err, 2, 6, 4, [&] {
          assert(burst.push_args(*k_d8_tq4, static_cast<uint32_t>(H), d8_gy, 1, 256, 1, 1, true, err,
                                 rows_b.dev_ptr, int32_t{0}, seq, q_b.dev_ptr, pt_b.dev_ptr, max_pages,
                                 pk4_b.dev_ptr, pv4_b.dev_ptr, sk_b.dev_ptr, sv_b.dev_ptr,
                                 static_cast<const float*>(nullptr),
                                 sink_b.dev_ptr, gate_b.dev_ptr, out_b.dev_ptr,
                                 H, KV, hd, pt_tok, int32_t{512}, int32_t{0}, rel_ext, false,
                                 rclip_b.dev_ptr, rbw_b.dev_ptr, static_cast<uint16_t*>(nullptr)));
        });
        std::printf("[BENCH] flash_attn_prefill_dsplit8 (H=24,KV=8,seq=512,maxThr=%u/%u): swa_f16=%.1f us | global_tq4=%.1f us\n",
                    k_d8_swa->max_threads_per_threadgroup, k_d8_tq4->max_threads_per_threadgroup,
                    us_d8_swa, us_d8_tq4);
      }

      const MetalKernelInfo *k_gqa_swa = nullptr, *k_gqa_tq4 = nullptr;
      if (mod.resolve("k_metal_flash_attn_prefill_gqa_swa_f16", k_gqa_swa, err) &&
          mod.resolve("k_metal_flash_attn_prefill_gqa_global_tq4", k_gqa_tq4, err)) {
        const uint32_t gqa_gy = static_cast<uint32_t>((seq + 15) / 16);
        const double us_gqa_swa = bench_gpu_us(4, 15, [&] {
          assert(burst.push_args(*k_gqa_swa, static_cast<uint32_t>(KV), gqa_gy, 1, 128, 1, 1, false, err,
                                 rows_b.dev_ptr, int32_t{0}, seq, q_b.dev_ptr, pt_b.dev_ptr, max_pages,
                                 pk16_b.dev_ptr, pv16_b.dev_ptr, static_cast<const float*>(nullptr),
                                 sink_b.dev_ptr, gate_b.dev_ptr, out_b.dev_ptr,
                                 H, KV, hd, pt_tok, int32_t{512}, int32_t{512}, rel_ext, true,
                                 rclip_b.dev_ptr, rbw_b.dev_ptr, static_cast<uint16_t*>(nullptr)));
          assert(burst.submit_and_wait(err));
        });
        const double us_gqa_tq4 = bench_gpu_us(4, 15, [&] {
          assert(burst.push_args(*k_gqa_tq4, static_cast<uint32_t>(KV), gqa_gy, 1, 128, 1, 1, false, err,
                                 rows_b.dev_ptr, int32_t{0}, seq, q_b.dev_ptr, pt_b.dev_ptr, max_pages,
                                 pk4_b.dev_ptr, pv4_b.dev_ptr, sk_b.dev_ptr, sv_b.dev_ptr,
                                 static_cast<const float*>(nullptr),
                                 sink_b.dev_ptr, gate_b.dev_ptr, out_b.dev_ptr,
                                 H, KV, hd, pt_tok, int32_t{512}, int32_t{0}, rel_ext, false,
                                 rclip_b.dev_ptr, rbw_b.dev_ptr, static_cast<uint16_t*>(nullptr)));
          assert(burst.submit_and_wait(err));
        });
        std::printf("[BENCH] flash_attn_prefill_gqa (H=24,KV=8,seq=512): swa_f16=%.1f us | global_tq4=%.1f us\n",
                    us_gqa_swa, us_gqa_tq4);
      }

      dev.free_shared(out_b); dev.free_shared(gate_b); dev.free_shared(sink_b);
      dev.free_shared(rbw_b); dev.free_shared(rclip_b);
      dev.free_shared(sv_b); dev.free_shared(sk_b);
      dev.free_shared(pv4_b); dev.free_shared(pk4_b);
      dev.free_shared(pv16_b); dev.free_shared(pk16_b);
      dev.free_shared(pt_b); dev.free_shared(q_b); dev.free_shared(rows_b);
    }

    // 5b. Q8_0 Dense GEMV/WMMA (K=2880, N=3072, M=1,4,8,16,64,256) + W_o SConv + Unembed (V=32768)
    {
      const int32_t K = 2880, N = 3072, M_max = 256;
      const size_t row_bytes = static_cast<size_t>(K / 32) * 34u;
      MetalUmaAlloc w_b{}, x_b{}, y_b{}, wc4_b{}, sp_b{}, hlive_b{};
      assert(dev.alloc_shared(static_cast<size_t>(N) * row_bytes, w_b, err));
      assert(dev.alloc_shared(static_cast<size_t>(M_max * K) * sizeof(float), x_b, err));
      assert(dev.alloc_shared(static_cast<size_t>(M_max * N) * sizeof(float), y_b, err));
      assert(dev.alloc_shared(static_cast<size_t>(N * 4) * sizeof(float), wc4_b, err));
      assert(dev.alloc_shared(sizeof(kps::keel::hip_ops::ShortConvSpanDesc), sp_b, err));
      assert(dev.alloc_shared(static_cast<size_t>(3 * N) * sizeof(uint16_t), hlive_b, err));

      // M=1 GEMV
      FusedQ8Slabs6 sl1{};
      sl1.w[0] = static_cast<const uint8_t*>(w_b.dev_ptr);
      sl1.y[0] = static_cast<float*>(y_b.dev_ptr);
      sl1.n[0] = N; sl1.off[0] = 0; sl1.off[1] = N;
      const double us_m1 = bench_gpu_us(4, 20, [&] {
        assert(burst.push_args(*kt.q8_0_gemv_fused6, static_cast<uint32_t>((N + 3) / 4), 1, 1, 128, 1, 1, false, err,
                               sl1, x_b.dev_ptr, static_cast<const float*>(nullptr), int32_t{1}, K, int32_t{1}));
        assert(burst.submit_and_wait(err));
      });
      std::printf("[BENCH] q8_0_gemv_fused6 (K=2880,N=3072) M=1: %.1f us\n", us_m1);

      for (int32_t M_cur : {4, 6, 8}) {
        const MetalKernelInfo* km = (M_cur <= 4) ? kt.q8_0_gemv_fused6_mr4
                                                 : ((M_cur <= 6) ? kt.q8_0_gemv_fused6_mr6
                                                                 : kt.q8_0_gemv_fused6_mr8);
        const double us_mr = bench_gpu_us(4, 20, [&] {
          assert(burst.push_args(*km, static_cast<uint32_t>((N + 3) / 4), 1, 1, 128, 1, 1, false, err,
                                 sl1, x_b.dev_ptr, static_cast<const float*>(nullptr), M_cur, K, int32_t{1}));
          assert(burst.submit_and_wait(err));
        });
        std::printf("[BENCH] q8_0_gemv_fused6_mr (K=2880,N=3072) M=%d: %.1f us\n", M_cur, us_mr);
      }

      FusedQ8Slabs6 slw8{};
      slw8.w[0] = static_cast<const uint8_t*>(w_b.dev_ptr);
      slw8.y[0] = static_cast<float*>(y_b.dev_ptr);
      slw8.n[0] = N; slw8.off[0] = 0; slw8.off[1] = (N + 31) / 32;
      for (int32_t M_cur : {4, 6, 8}) {
        const double us_w8 = bench_gpu_batched_us(burst, err, 2, 10, 16, [&] {
          assert(burst.push_args(*kt.q8_0_wmma8_fused6, static_cast<uint32_t>(slw8.off[1]),
                                 1, 1, 128, 1, 1, true, err,
                                 slw8, x_b.dev_ptr, static_cast<const float*>(nullptr), M_cur, K, int32_t{1}, int32_t{0}));
        });
        const double us_w64 = bench_gpu_batched_us(burst, err, 2, 10, 16, [&] {
          FusedQ8Slabs6 slw64{};
          slw64.w[0] = static_cast<const uint8_t*>(w_b.dev_ptr);
          slw64.y[0] = static_cast<float*>(y_b.dev_ptr);
          slw64.n[0] = N; slw64.off[0] = 0; slw64.off[1] = (N + 63) / 64;
          assert(burst.push_args(*kt.q8_0_wmma_fused6, static_cast<uint32_t>(slw64.off[1]),
                                 1, 1, 128, 1, 1, true, err,
                                 slw64, x_b.dev_ptr, static_cast<const float*>(nullptr), M_cur, K, int32_t{1}, int32_t{0}));
        });
        const MetalKernelInfo* km = (M_cur <= 4) ? kt.q8_0_gemv_fused6_mr4
                                                 : ((M_cur <= 6) ? kt.q8_0_gemv_fused6_mr6
                                                                 : kt.q8_0_gemv_fused6_mr8);
        const double us_mr = bench_gpu_batched_us(burst, err, 2, 10, 16, [&] {
          assert(burst.push_args(*km, static_cast<uint32_t>((N + 3) / 4), 1, 1, 128, 1, 1, true, err,
                                 sl1, x_b.dev_ptr, static_cast<const float*>(nullptr), M_cur, K, int32_t{1}));
        });
        std::printf("[BENCH_BATCHED] Q8 (K=2880,N=3072) M=%d: wmma8_32=%.1f us | wmma16_64=%.1f us | gemv_mr=%.1f us\n",
                    M_cur, us_w8, us_w64, us_mr);
      }

      FusedQ8Slabs6 slw{};
      slw.w[0] = static_cast<const uint8_t*>(w_b.dev_ptr);
      slw.y[0] = static_cast<float*>(y_b.dev_ptr);
      slw.n[0] = N; slw.off[0] = 0; slw.off[1] = (N + 63) / 64;
      for (int32_t M_cur : {4, 8, 16, 64, 256}) {
        const double us_w = bench_gpu_us(4, 15, [&] {
          assert(burst.push_args(*kt.q8_0_wmma_fused6, static_cast<uint32_t>(slw.off[1]),
                                 static_cast<uint32_t>((M_cur + 31) / 32), 1, 128, 1, 1, false, err,
                                 slw, x_b.dev_ptr, static_cast<const float*>(nullptr), M_cur, K, int32_t{1}, int32_t{0}));
          assert(burst.submit_and_wait(err));
        });
        std::printf("[BENCH] q8_0_wmma_fused6 (K=2880,N=3072) M=%d: %.1f us\n", M_cur, us_w);
      }

      const MetalKernelInfo* k_q8_64 = nullptr;
      if (mod.resolve("k_metal_q8_0_wmma64_fused6", k_q8_64, err)) {
        for (int32_t M_cur : {64, 256}) {
          const double us_w = bench_gpu_us(4, 15, [&] {
            assert(burst.push_args(*k_q8_64, static_cast<uint32_t>(slw.off[1]),
                                   static_cast<uint32_t>((M_cur + 63) / 64), 1, 256, 1, 1, false, err,
                                   slw, x_b.dev_ptr, static_cast<const float*>(nullptr), M_cur, K, int32_t{1}, int32_t{0}));
            assert(burst.submit_and_wait(err));
          });
          std::printf("[BENCH] q8_0_wmma64_fused6 (K=2880,N=3072) M=%d: %.1f us\n", M_cur, us_w);
        }
      }

      for (int32_t M_cur : {4, 8, 16}) {
        *static_cast<kps::keel::hip_ops::ShortConvSpanDesc*>(sp_b.host_ptr) = {0, 0, M_cur};
        const double us_wo = bench_gpu_us(4, 15, [&] {
          assert(burst.push_args(*kt.w_o_q8_wmma_sconv_decode, static_cast<uint32_t>((N + 31) / 32), 1, 1, 128, 1, 1, false, err,
                                 w_b.dev_ptr, x_b.dev_ptr, y_b.dev_ptr, wc4_b.dev_ptr, sp_b.dev_ptr, int32_t{1},
                                 hlive_b.dev_ptr, static_cast<uint16_t*>(nullptr), int32_t{1}, int32_t{0},
                                 M_cur, N, K, int32_t{0}));
          assert(burst.submit_and_wait(err));
        });
        std::printf("[BENCH] w_o_q8_wmma_sconv_decode (K=2880,D=3072) M=%d: %.1f us\n", M_cur, us_wo);
      }

      for (int32_t M_cur : {4, 6, 8}) {
        *static_cast<kps::keel::hip_ops::ShortConvSpanDesc*>(sp_b.host_ptr) = {0, 0, M_cur};
        const MetalKernelInfo* km = (M_cur <= 4) ? kt.w_o_q8_sconv_decode_mr4
                                                 : ((M_cur <= 6) ? kt.w_o_q8_sconv_decode_mr6
                                                                 : kt.w_o_q8_sconv_decode_mr8);
        const double us_wo = bench_gpu_us(4, 15, [&] {
          assert(burst.push_args(*km, static_cast<uint32_t>((N + 3) / 4), 1, 1, 128, 1, 1, false, err,
                                 w_b.dev_ptr, x_b.dev_ptr, y_b.dev_ptr, wc4_b.dev_ptr, sp_b.dev_ptr, int32_t{1},
                                 hlive_b.dev_ptr, static_cast<uint16_t*>(nullptr), int32_t{1}, int32_t{0},
                                 M_cur, N, K, int32_t{0}));
          assert(burst.submit_and_wait(err));
        });
        std::printf("[BENCH] w_o_q8_sconv_decode_mr (K=2880,D=3072) M=%d: %.1f us\n", M_cur, us_wo);
      }

      // Unembed Q8_0 M=1 (V=32768, K=2880)
      {
        const int32_t V = 32768;
        MetalUmaAlloc wu_b{}, lo_b{};
        assert(dev.alloc_shared(static_cast<size_t>(V) * row_bytes, wu_b, err));
        assert(dev.alloc_shared(static_cast<size_t>(V) * sizeof(float), lo_b, err));
        const double us_un = bench_gpu_us(4, 15, [&] {
          assert(burst.push_args(*kt.unembed_softcap_q8_0, static_cast<uint32_t>((V + 3) / 4), 1, 1, 128, 1, 1, false, err,
                                 x_b.dev_ptr, wu_b.dev_ptr, lo_b.dev_ptr, int32_t{1}, K, V, 30.0f));
          assert(burst.submit_and_wait(err));
        });
        std::printf("[BENCH] unembed_softcap_q8_0 (V=32768,K=2880) M=1: %.1f us\n", us_un);
        dev.free_shared(lo_b); dev.free_shared(wu_b);
      }

      dev.free_shared(hlive_b); dev.free_shared(sp_b); dev.free_shared(wc4_b);
      dev.free_shared(y_b); dev.free_shared(x_b); dev.free_shared(w_b);
    }

    // 5c. MoE SOA IQ2_XXS W13 & IQ2_S W2 (D=4608, inter=2304, 8 experts/tickets)
    {
      using namespace kps::keel::inkwell_moe_soa;
      const int32_t D = 4608, inter = 2304, n_tk = 8, max_cnt = 64;
      const size_t w13_bytes = iq2xxs_w13_soa_expert_bytes(D, inter);
      const size_t w2_bytes = iq2s_w2_soa_expert_bytes(D, inter);
      MetalUmaAlloc gu_b{}, dn_b{}, x_b{}, mid_b{}, out_b{}, tk_b{}, btok_b{}, bslot_b{}, cb_b{};
      assert(dev.alloc_shared(w13_bytes * n_tk, gu_b, err));
      assert(dev.alloc_shared(w2_bytes * n_tk, dn_b, err));
      assert(dev.alloc_shared(static_cast<size_t>(max_cnt * D) * sizeof(float), x_b, err));
      assert(dev.alloc_shared(static_cast<size_t>(n_tk * max_cnt * inter) * sizeof(float), mid_b, err));
      assert(dev.alloc_shared(static_cast<size_t>(n_tk * max_cnt * D) * sizeof(float), out_b, err));
      assert(dev.alloc_shared(n_tk * sizeof(kps::keel::hip_gemm_moe::ExpertTileTicket), tk_b, err));
      assert(dev.alloc_shared(n_tk * max_cnt * sizeof(int32_t), btok_b, err));
      assert(dev.alloc_shared(n_tk * max_cnt * sizeof(int32_t), bslot_b, err));
      const auto& iq2s_cb = kps::keel::quant::gguf_iq2s_format_codebook();
      assert(dev.alloc_shared(iq2s_cb.size() * sizeof(uint64_t), cb_b, err));
      std::memcpy(cb_b.host_ptr, iq2s_cb.data(), iq2s_cb.size() * sizeof(uint64_t));
      auto* btok = static_cast<int32_t*>(btok_b.host_ptr);
      auto* bslot = static_cast<int32_t*>(bslot_b.host_ptr);
      for (int32_t i = 0; i < n_tk * max_cnt; ++i) { btok[i] = i % max_cnt; bslot[i] = i; }

      for (int32_t cnt : {1, 4, 6, 8}) {
        auto* tks = static_cast<kps::keel::hip_gemm_moe::ExpertTileTicket*>(tk_b.host_ptr);
        for (int32_t e = 0; e < n_tk; ++e) tks[e] = {e, e * max_cnt, cnt};
        const MetalKernelInfo* kw13 = (cnt == 1) ? kt.moe_w13_iq2xxs_soa_decode_mc1
                                                 : ((cnt <= 4) ? kt.moe_w13_iq2xxs_soa_decode_mc4
                                                               : ((cnt <= 6) ? kt.moe_w13_iq2xxs_soa_decode_mc6
                                                                             : kt.moe_w13_iq2xxs_soa_decode_mc8));
        const MetalKernelInfo* kw2 = (cnt == 1) ? kt.moe_w2_iq2s_soa_decode_mc1
                                                : ((cnt <= 4) ? kt.moe_w2_iq2s_soa_decode_mc4
                                                              : ((cnt <= 6) ? kt.moe_w2_iq2s_soa_decode_mc6
                                                                            : kt.moe_w2_iq2s_soa_decode_mc8));
        const double us13 = bench_gpu_us(4, 15, [&] {
          assert(burst.push_args(*kw13, static_cast<uint32_t>((inter + 7) / 8), static_cast<uint32_t>(n_tk), 1, 128, 1, 1, false, err,
                                 gu_b.dev_ptr, static_cast<uint64_t>(w13_bytes), x_b.dev_ptr, tk_b.dev_ptr,
                                 btok_b.dev_ptr, bslot_b.dev_ptr, mid_b.dev_ptr, D, inter,
                                 kps::keel::hip_gemm_moe::kDefaultSituBeta,
                                 kps::keel::hip_gemm_moe::kDefaultSituLinearBeta));
          assert(burst.submit_and_wait(err));
        });
        const double us2 = bench_gpu_us(4, 15, [&] {
          assert(burst.push_args(*kw2, static_cast<uint32_t>((D + 15) / 16), static_cast<uint32_t>(n_tk), 1, 128, 1, 1, false, err,
                                 dn_b.dev_ptr, static_cast<uint64_t>(w2_bytes), mid_b.dev_ptr, tk_b.dev_ptr,
                                 bslot_b.dev_ptr, cb_b.dev_ptr, out_b.dev_ptr, D, inter, inter));
          assert(burst.submit_and_wait(err));
        });
        std::printf("[BENCH] moe_soa_decode (D=4608,inter=2304,8exp) cnt=%d: w13=%.1f us | w2=%.1f us\n",
                    cnt, us13, us2);
      }

      // Prefill (cnt=32 per expert x 8 experts, 4-SG BK=64 W13 & uint4 s_blk W2)
      {
        auto* tks = static_cast<kps::keel::hip_gemm_moe::ExpertTileTicket*>(tk_b.host_ptr);
        for (int32_t e = 0; e < n_tk; ++e) tks[e] = {e, e * max_cnt, 32};
        const double us13 = bench_gpu_us(4, 15, [&] {
          assert(burst.push_args(*kt.moe_w13_iq2xxs_soa_prefill, static_cast<uint32_t>((inter + 31) / 32),
                                 static_cast<uint32_t>(n_tk), 1, 128, 1, 1, false, err,
                                 gu_b.dev_ptr, static_cast<uint64_t>(w13_bytes), x_b.dev_ptr, tk_b.dev_ptr,
                                 btok_b.dev_ptr, bslot_b.dev_ptr, mid_b.dev_ptr, D, inter,
                                 kps::keel::hip_gemm_moe::kDefaultSituBeta,
                                 kps::keel::hip_gemm_moe::kDefaultSituLinearBeta,
                                 int32_t{0}, int32_t{2}));
          assert(burst.submit_and_wait(err));
        });
        const double us2 = bench_gpu_us(4, 15, [&] {
          assert(burst.push_args(*kt.moe_w2_iq2s_soa_prefill, static_cast<uint32_t>((D + 63) / 64),
                                 static_cast<uint32_t>(n_tk), 1, 128, 1, 1, false, err,
                                 dn_b.dev_ptr, static_cast<uint64_t>(w2_bytes), mid_b.dev_ptr, tk_b.dev_ptr,
                                 bslot_b.dev_ptr, cb_b.dev_ptr, out_b.dev_ptr, D, inter, inter,
                                 int32_t{2}, int32_t{0}));
          assert(burst.submit_and_wait(err));
        });
        std::printf("[BENCH] moe_soa_prefill 4-SG (D=4608,inter=2304,8exp,cnt=32): w13=%.1f us | w2=%.1f us\n",
                    us13, us2);
      }

      dev.free_shared(cb_b); dev.free_shared(bslot_b); dev.free_shared(btok_b); dev.free_shared(tk_b);
      dev.free_shared(out_b); dev.free_shared(mid_b); dev.free_shared(x_b); dev.free_shared(dn_b); dev.free_shared(gu_b);
    }

    // 5d. Metal Ops Bench (batched GPU kernel time, amortizing command-buffer submit overhead!):
    {
      const int32_t ch = 4608, n_rows = 512, rows_per_wg = 32;
      MetalUmaAlloc x_b{}, y_b{}, w_b{}, sp_b{}, h_b{};
      assert(dev.alloc_shared(n_rows * ch * sizeof(float), x_b, err));
      assert(dev.alloc_shared(n_rows * ch * sizeof(float), y_b, err));
      assert(dev.alloc_shared(ch * 4 * sizeof(float), w_b, err));
      assert(dev.alloc_shared(sizeof(kps::keel::hip_ops::ShortConvSpanDesc), sp_b, err));
      assert(dev.alloc_shared(3 * ch * sizeof(uint16_t), h_b, err));
      *static_cast<kps::keel::hip_ops::ShortConvSpanDesc*>(sp_b.host_ptr) = {0, 0, n_rows};
      const double us_sc = bench_gpu_batched_us(burst, err, 2, 10, 16, [&] {
        assert(burst.push_args(*kt.shortconv4_prefill_f32,
                               static_cast<uint32_t>(((ch / 4) + 255) / 256),
                               static_cast<uint32_t>((n_rows + rows_per_wg - 1) / rows_per_wg), 1, 256, 1, 1, true, err,
                               x_b.dev_ptr, y_b.dev_ptr, w_b.dev_ptr,
                               static_cast<const float*>(nullptr), int32_t{0},
                               sp_b.dev_ptr, int32_t{1}, h_b.dev_ptr, h_b.dev_ptr,
                               int32_t{1}, int32_t{0}, ch, int32_t{0}, rows_per_wg));
      });
      std::printf("[BENCH] shortconv4_prefill float4 (ch=4608,rows=512,batched): %.1f us\n", us_sc);
      dev.free_shared(h_b); dev.free_shared(sp_b); dev.free_shared(w_b); dev.free_shared(y_b); dev.free_shared(x_b);

      const int32_t M_r = 8, H_r = 24, d_rel = 16, rel_ext = 4096, active_ext = 256;
      MetalUmaAlloc rc_b{}, rw_b{}, ro_b{};
      assert(dev.alloc_shared(M_r * H_r * d_rel * sizeof(float), rc_b, err));
      assert(dev.alloc_shared(rel_ext * d_rel * sizeof(float), rw_b, err));
      assert(dev.alloc_shared(M_r * H_r * rel_ext * sizeof(float), ro_b, err));
      const double us_rp = bench_gpu_batched_us(burst, err, 2, 10, 16, [&] {
        assert(burst.push_args(*kt.relpos_bias_proj_f32,
                               static_cast<uint32_t>((rel_ext + 255) / 256),
                               static_cast<uint32_t>(H_r), static_cast<uint32_t>(M_r), 256, 1, 1, true, err,
                               rc_b.dev_ptr, rw_b.dev_ptr, ro_b.dev_ptr, M_r, H_r, d_rel, rel_ext));
      });
      std::printf("[BENCH] relpos_bias_proj_f32 (M=8,H=24,ext=4096,batched): %.1f us\n", us_rp);
      const MetalKernelInfo *k_tiled = nullptr, *k_bounded = nullptr;
      if (mod.resolve("k_metal_relpos_bias_proj_tiled16_f32", k_tiled, err)) {
        const int32_t total_rh = M_r * H_r;
        const double us_t = bench_gpu_batched_us(burst, err, 2, 10, 16, [&] {
          assert(burst.push_args(*k_tiled, static_cast<uint32_t>((rel_ext + 63) / 64),
                                 static_cast<uint32_t>((total_rh + 31) / 32), 1, 256, 1, 1, true, err,
                                 rc_b.dev_ptr, rw_b.dev_ptr, ro_b.dev_ptr, total_rh, rel_ext));
        });
        std::printf("[BENCH] relpos_bias_proj_tiled16_f32 (M=8,H=24,ext=4096,batched): %.1f us\n", us_t);
      }
      if (mod.resolve("k_metal_relpos_bias_proj_tiled16_bounded_f32", k_bounded, err)) {
        const int32_t total_rh = M_r * H_r;
        const double us_b = bench_gpu_batched_us(burst, err, 2, 10, 16, [&] {
          assert(burst.push_args(*k_bounded, static_cast<uint32_t>((active_ext + 63) / 64),
                                 static_cast<uint32_t>((total_rh + 31) / 32), 1, 256, 1, 1, true, err,
                                 rc_b.dev_ptr, rw_b.dev_ptr, ro_b.dev_ptr, total_rh, rel_ext, active_ext));
        });
        std::printf("[BENCH] relpos_bias_proj_tiled16_bounded_f32 (active=256/4096,batched): %.1f us\n", us_b);
      }
      dev.free_shared(ro_b); dev.free_shared(rw_b); dev.free_shared(rc_b);

      // Parallel moe_build_tickets bench (M=2048, top_k=8 -> 16384 slots)
      const int32_t M_t = 2048, n_exp = 128, top_k = 8, total = M_t * top_k, tile_rows = 64, max_tk = 512;
      MetalUmaAlloc ids_b{}, blk_b{}, eoff_b{}, btok_b{}, bsl_b{}, tk_b{}, nt_b{}, s2b_b{};
      assert(dev.alloc_shared(total * sizeof(int32_t), ids_b, err));
      assert(dev.alloc_shared(40 * 256 * sizeof(int32_t), blk_b, err));
      assert(dev.alloc_shared((n_exp + 1) * sizeof(int32_t), eoff_b, err));
      assert(dev.alloc_shared(total * sizeof(int32_t), btok_b, err));
      assert(dev.alloc_shared(total * sizeof(int32_t), bsl_b, err));
      assert(dev.alloc_shared(max_tk * sizeof(kps::keel::hip_gemm_moe::ExpertTileTicket), tk_b, err));
      assert(dev.alloc_shared(sizeof(int32_t), nt_b, err));
      assert(dev.alloc_shared(total * sizeof(int32_t), s2b_b, err));
      auto* ids = static_cast<int32_t*>(ids_b.host_ptr);
      for (int32_t i = 0; i < total; ++i) ids[i] = (i * 37) % n_exp;

      const double us_tk1 = bench_gpu_batched_us(burst, err, 2, 10, 16, [&] {
        assert(burst.push_args(*kt.moe_build_tickets, 1, 1, 1, 256, 1, 1, true, err,
                               ids_b.dev_ptr, M_t, n_exp, top_k, tile_rows, max_tk,
                               eoff_b.dev_ptr, btok_b.dev_ptr, bsl_b.dev_ptr,
                               tk_b.dev_ptr, nt_b.dev_ptr, s2b_b.dev_ptr));
      });
      std::printf("[BENCH] moe_build_tickets 1-WG (M=2048,top8=16384,batched): %.1f us\n", us_tk1);

      const MetalKernelInfo *k_hist = nullptr, *k_scan = nullptr, *k_scat = nullptr;
      if (mod.resolve("k_metal_moe_hist_blocks", k_hist, err) &&
          mod.resolve("k_metal_moe_scan_tickets", k_scan, err) &&
          mod.resolve("k_metal_moe_scatter_slots", k_scat, err)) {
        const double us_tkp = bench_gpu_batched_us(burst, err, 2, 10, 16, [&] {
          assert(burst.push_args(*k_hist, 40, 1, 1, 256, 1, 1, true, err,
                                 ids_b.dev_ptr, total, n_exp, blk_b.dev_ptr));
          assert(burst.push_args(*k_scan, 1, 1, 1, 256, 1, 1, true, err,
                                 blk_b.dev_ptr, n_exp, tile_rows, max_tk,
                                 eoff_b.dev_ptr, tk_b.dev_ptr, nt_b.dev_ptr));
          assert(burst.push_args(*k_scat, 40, 1, 1, 256, 1, 1, true, err,
                                 ids_b.dev_ptr, total, n_exp, top_k, blk_b.dev_ptr,
                                 btok_b.dev_ptr, bsl_b.dev_ptr, s2b_b.dev_ptr));
        });
        std::printf("[BENCH] moe_hist+scan+scatter 40-WG (M=2048,top8=16384,batched): %.1f us\n", us_tkp);
      }
      dev.free_shared(s2b_b); dev.free_shared(nt_b); dev.free_shared(tk_b);
      dev.free_shared(bsl_b); dev.free_shared(btok_b); dev.free_shared(eoff_b);
      dev.free_shared(blk_b); dev.free_shared(ids_b);
    }
  }

  dev.shutdown();
}

}  // namespace

int main() {
  test_packer_layout();
  test_device_arena_burst_and_simdgroup();
  test_roofline_kernels_correctness_and_bench();
  return 0;
}
