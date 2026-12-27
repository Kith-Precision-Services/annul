// SPDX-License-Identifier: Apache-2.0
// The drafter's look-back: k_muse_dflash_bidir_attn_shared_tq4 against k_muse_dflash_bidir_attn_tiled_tq4 on the same made-up
// callers, for each block length and number of callers. Prints how far the outputs are apart and what a launch takes. AMD only.
//
//   look_bench <hsaco> [callers=1,4,8] [guesses=16,8] [launches=50]
//
// Same rules as kernel_bench: sized first, one launch alone, guards read after every burst, never on a card someone else holds.
#include "guarded.hpp"

#include <chrono>
#include <cmath>

using namespace kps::kernel_bench;

int main(int argc, char** argv) {
  finish_the_burst_when_asked_to_stop();
  if (argc < 2) die("usage: look_bench <hsaco> [callers] [guesses] [launches]");
  constexpr int32_t kHeads = 32, kKv = 8, kDim = 128, kWindow = 2048, kRing = 2304, kRowBytes = kKv * 66;
  constexpr size_t kGuard = size_t{8} << 20;
  const auto callers = split_list(argc > 2 ? argv[2] : "1,4,8"), guesses = split_list(argc > 3 ? argv[3] : "16,8");
  const int launches = argc > 4 ? std::atoi(argv[4]) : 50;
  if (launches < 1 || launches > 1000) die("launches 1..1000");
  int32_t most = 1;
  for (const auto& c : callers) most = std::max(most, std::atoi(c.c_str()));
  if (most > 64) die("at most 64 callers");
  refuse_a_held_gpu();

  std::string err;
  KfdRuntime rt{KfdRuntimeConfig{}};
  if (!rt.init(err)) die(err);
  const size_t C = static_cast<size_t>(most), rows = C * 16;
  const auto gaussian = [](const Guarded& g, uint64_t seed, size_t n, float sigma, bool half) {
    std::mt19937_64 gen(seed);
    std::normal_distribution<float> d(0.0f, sigma);
    for (size_t i = 0; i < n; ++i) {
      if (half) g.as<_Float16>()[i] = static_cast<_Float16>(d(gen));
      else g.as<float>()[i] = d(gen);
    }
  };
  const Guarded q = alloc(rt, rows * kHeads * kDim * 4, kGuard), bk = alloc(rt, rows * kKv * kDim * 2, kGuard),
                bv = alloc(rt, rows * kKv * kDim * 2, kGuard), k = alloc(rt, C * kRing * kRowBytes, kGuard),
                v = alloc(rt, C * kRing * kRowBytes, kGuard), kp = alloc(rt, C * 8, kGuard), vp = alloc(rt, C * 8, kGuard),
                len = alloc(rt, C * 4, kGuard), out = alloc(rt, rows * kHeads * kDim * 4, kGuard),
                half = alloc(rt, rows * kHeads * kDim * 2, kGuard), args = alloc(rt, static_cast<size_t>(launches) * 512, kGuard);
  gaussian(q, 1, rows * kHeads * kDim, 1.0f, false);
  gaussian(bk, 2, rows * kKv * kDim, 2.0f, true);
  gaussian(bv, 3, rows * kKv * kDim, 1.0f, true);
  noise(k, 4, C * kRing * kRowBytes);
  noise(v, 5, C * kRing * kRowBytes);
  std::mt19937 gen(6);
  std::uniform_real_distribution<float> u(1.5f, 3.0f);  // wide enough that a few words carry most of the weight
  for (size_t r = 0; r < C * kRing; ++r) {
    for (int32_t h = 0; h < kKv; ++h) {
      for (const Guarded* g : {&k, &v}) {
        const auto sc = static_cast<_Float16>(g == &k ? u(gen) : u(gen) * 0.5f);
        std::memcpy(g->mem.cpu_bytes() + r * kRowBytes + kKv * 64 + h * 2, &sc, 2);
      }
    }
  }
  // Long walks, one just past its window, one shorter than it, one of a few words, one new.
  constexpr int32_t kLens[8] = {32000, 2050, 31987, 900, 5, 40001, 0, 2047};
  for (size_t c = 0; c < C; ++c) {
    kp.as<uint64_t>()[c] = k.mem.va + c * kRing * kRowBytes;
    vp.as<uint64_t>()[c] = v.mem.va + c * kRing * kRowBytes;
    len.as<int32_t>()[c] = kLens[c % 8];
  }

  HsacoModule mod;
  if (!rt.load_hsaco_file(argv[1], mod, err)) die(err);
  bool good = true;
  for (const auto& gs : guesses) {
    for (const auto& cs : callers) {
      const int32_t B = std::atoi(gs.c_str()), n = std::atoi(cs.c_str());
      if (B < 1 || B > 16 || n < 1) die("guesses 1..16, callers from 1");
      const size_t items = static_cast<size_t>(n) * B * kHeads * kDim;
      std::vector<float> ref;
      double old_us = 0.0;
      for (const bool shared : {false, true}) {
        const std::string name = shared ? "k_muse_dflash_bidir_attn_shared_tq4" : "k_muse_dflash_bidir_attn_tiled_tq4";
        const AqlKernelInfo* ki = mod.find_kernel(name);
        if (ki == nullptr || ki->max_flat_workgroup_size != 128 || ki->kernarg_segment_size > 512) die("no usable " + name);
        const uint32_t gy = static_cast<uint32_t>(shared ? n : n * B);
        std::vector<AqlKernelDispatchPacket> pk(static_cast<size_t>(launches));
        for (int i = 0; i < launches; ++i) {
          const size_t off = static_cast<size_t>(i) * 512;
          KernargPacker p(*ki, std::span<uint8_t>(args.mem.cpu_bytes() + off, ki->kernarg_segment_size));
          bool ok = true;
          for (const Guarded* g : {&q, &kp, &vp, &len, &bk, &bv, &out, &half}) ok = ok && p.push_ptr(g->mem.va, err);
          for (const int32_t a : {B, kHeads, kKv, kDim, kWindow, kRing, kRowBytes}) ok = ok && p.push<int32_t>(a, err);
          if (!ok || !p.finalize(kKv, gy, 1, 128, 1, 1, err, rt.hidden_kernarg_context()) ||
              !rt.make_dispatch_packet(mod, *ki, args.mem.va + off, kKv, gy, 1, 128, 1, 1, pk[static_cast<size_t>(i)], err)) die(err);
        }
        // Everything past this shape's own rows must still hold the guard byte afterwards.
        std::memset(out.mem.cpu_ptr, kGuardByte, out.used);
        std::memset(half.mem.cpu_ptr, kGuardByte, half.used);
        const auto look = [&] {
          guard_holds(name, "output", out);
          guard_holds(name, "FP16 output", half);
          for (const auto& [g, used] : {std::pair{&out, items * 4}, std::pair{&half, items * 2}}) {
            if (first_broken({g->mem.cpu_bytes() + used, g->used - used}) >= 0) die(name + " wrote rows that are not its own");
          }
          if (asked_to_stop) die("stopped when asked, between bursts");
        };
        if (!rt.submit_raw_burst(std::span<AqlKernelDispatchPacket>(pk.data(), 1), true, err)) die(err);
        look();
        const std::vector<float> got(out.as<float>(), out.as<float>() + items);
        double best = 1e30;
        for (int rd = 0; rd < 3; ++rd) {
          const auto t0 = std::chrono::steady_clock::now();
          if (!rt.submit_raw_burst(pk, true, err)) die(err);
          best = std::min(best, std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / launches);
          look();
        }
        if (!shared) { ref = got; old_us = best; continue; }
        double num = 0.0, den = 0.0, worst = 0.0;
        for (size_t row = 0; row < items / kDim; ++row) {  // one guess and head at a time, so that a single bad row shows
          double a = 0.0, b = 0.0;
          for (size_t i = row * kDim; i < (row + 1) * kDim; ++i) {
            const double d = static_cast<double>(got[i]) - ref[i];
            a += d * d;
            b += static_cast<double>(ref[i]) * ref[i];
          }
          num += a;
          den += b;
          const double rel = std::sqrt(a / std::max(b, 1e-30));
          worst = std::isfinite(rel) ? std::max(worst, rel) : 1e30;
        }
        const double rel = std::sqrt(num / den);
        good = good && std::isfinite(rel) && worst < 0.02;
        std::printf("%2d guesses, %2d callers: tiled %7.1f us  shared %7.1f us  apart %.1e, worst guess and head %.1e\n", B, n, old_us, best, rel, worst);
      }
    }
  }
  std::printf("%s\n", good ? "[PASS] look_bench" : "[FAIL] look_bench");
  return good ? 0 : 1;
}
