// SPDX-License-Identifier: Apache-2.0
// Times single FITQ2 kernels on random weights and compares their outputs bit for bit. No model, no server. AMD (AQL) only.
//
//   kernel_bench <a.hsaco[,b.hsaco]> <mlp|mlp4|w|w4|lm|pair> <kernel:threads:rows:cols:splits[,...]> [M=32] [launches=20]
//   Widths and weights: NN, KK, CID (FITQ2 code), COPIES (weight sets, so no launch finds its weights cached), ROUNDS.
//
// A kernel that leaves its buffers resets the whole card and kills every serve on it, and those serves keep answering /health.
// So: every shape is stated, buffers are sized from the launches and refused before the GPU is opened, each output is followed by
// a guard that is checked after every launch, and the bench will not start while another process holds the GPU. A process whose
// owner agreed to the risk is named by its exact PID in KERNEL_BENCH_BESIDE_PID (comma separated); any other still stops it.
#include "guarded.hpp"

#include <chrono>
#include <cmath>

using namespace kps::keel::catalyst;
using namespace kps::kernel_bench;

namespace {

struct Row {
  std::string name;
  double best = 1e30, sum = 0.0, rel = 0.0;
  int n = 0;
  bool same = false;
};

}  // namespace

int main(int argc, char** argv) {
  finish_the_burst_when_asked_to_stop();
  if (argc < 4) die("usage: kernel_bench <hsaco[,hsaco]> <mlp|mlp4|w|w4|lm|pair> <kernel:threads:rows:cols:splits[,...]> [M] [launches]");
  const auto files = split_list(argv[1]);
  const std::string cs = argv[2];
  if (cs != "mlp" && cs != "mlp4" && cs != "w" && cs != "w4" && cs != "lm" && cs != "pair") die("unknown case " + cs);
  const bool mlp = cs.starts_with("mlp"), s4 = cs.ends_with("4"), lm = cs == "lm", pair = cs == "pair";
  const int launches = argc > 5 ? std::atoi(argv[5]) : 20;
  const int copies = env_int("COPIES", 3), rounds = env_int("ROUNDS", 3);
  if (launches < 1 || launches > 1000 || copies < 1 || copies > 16 || rounds < 1) die("launches 1..1000, COPIES 1..16, ROUNDS >= 1");

  // Everything is decided before the GPU is opened.
  std::string err;
  std::vector<Launch> plan;
  Bytes need{};
  size_t guard = 0;
  for (const auto& spec : split_list(argv[3])) {
    Launch l;
    l.shape = lm ? Case::Score : pair ? Case::Pair : mlp ? Case::Mlp : Case::Weights;
    l.s4 = s4;
    l.code = env_int("CID", 3);
    l.M = argc > 4 ? std::atoi(argv[4]) : 32;
    l.N = env_int("NN", lm ? 202048 : pair ? 4096 : mlp ? 19968 : 6656);
    l.K = env_int("KK", mlp || lm || pair ? 6656 : 19968);
    if (!parse_shape(spec, l, err) || !sane(l, err)) die(err);
    need = at_least(need, bytes_needed(l));
    guard = std::max(guard, guard_bytes(l));
    plan.push_back(l);
  }
  if (plan.empty() || files.empty()) die("nothing to run");
  refuse_a_held_gpu();

  KfdRuntime rt{KfdRuntimeConfig{}};
  if (!rt.init(err)) die(err);
  const Launch& first = plan.front();
  const size_t M = static_cast<size_t>(first.M), N = static_cast<size_t>(first.N), K = static_cast<size_t>(first.K);
  std::vector<Guarded> tiles_a, tiles_b;
  for (int c = 0; c < copies; ++c) {
    tiles_a.push_back(alloc(rt, need.tiles, guard));
    noise(tiles_a.back(), 11 + c, need.tiles);
    if (mlp || lm || pair) { tiles_b.push_back(alloc(rt, need.tiles, guard)); noise(tiles_b.back(), 77 + c, need.tiles); }
  }
  const Guarded scale_a = alloc(rt, need.scale, guard), scale_b = alloc(rt, need.scale, guard), x = alloc(rt, need.x, guard),
                xs = alloc(rt, need.x_scale, guard), signs = alloc(rt, need.signs, guard), y = alloc(rt, need.y, guard),
                ys = alloc(rt, need.y_scale, guard);
  uniform(scale_a, 1, N, 0.0005f, 0.002f);
  uniform(scale_b, 2, N, 0.0005f, 0.002f);
  noise(x, 3, need.x);
  noise(signs, 5, need.signs);
  if (lm) {  // plausible FP16: any sign, sizes 2^-3 to 2^1
    for (size_t i = 0; i < M * K; ++i) x.as<uint16_t>()[i] = static_cast<uint16_t>((x.as<uint16_t>()[i] & 0x8FFFu) % 0x8000u % 0x1000u + 0x3000u + (x.as<uint16_t>()[i] & 0x8000u));
    for (size_t i = 0; i < N; ++i) scale_a.as<uint16_t>()[i] = static_cast<uint16_t>(0x2C00u + (i * 37u) % 0x300u);
  } else {
    std::mt19937 gen(9);
    std::uniform_real_distribution<float> u(0.001f, 0.01f);
    for (size_t m = 0; m < M; ++m) {
      for (size_t k = 0; k < K / 128; ++k) {
        const size_t at = m * K + k * 128;
        int sum = 0;
        for (size_t j = 0; j < 128; ++j) {
          const uint8_t b = x.as<uint8_t>()[s4 ? (at + j) / 2 : at + j];
          sum += s4 ? ((static_cast<int>((j & 1) ? b >> 4 : b & 15) ^ 8) - 8) : static_cast<int8_t>(b);
        }
        const float sc = u(gen);
        xs.as<float>()[2 * (m * (K / 128) + k)] = sc;
        xs.as<float>()[2 * (m * (K / 128) + k) + 1] = sc * static_cast<float>(sum);
      }
    }
  }
  const Guarded args = alloc(rt, static_cast<size_t>(launches) * 1024, 4096);
  std::vector<HsacoModule> mods(files.size());
  for (size_t f = 0; f < files.size(); ++f) {
    if (!rt.load_hsaco_file(files[f], mods[f], err)) die(err);
  }

  std::vector<Row> rows;
  std::vector<uint8_t> ref;
  const auto guards_hold = [&](const Row& r) {
    guard_holds(r.name, "output", y);
    guard_holds(r.name, "output scales", ys);
  };
  for (int rd = 0; rd < rounds; ++rd) {
    size_t at = 0;
    for (size_t f = 0; f < files.size(); ++f) {
      for (const Launch& l : plan) {
        const AqlKernelInfo* k = mods[f].find_kernel(l.kernel);
        if (k == nullptr) { if (rd == 0) std::printf("%s has no %s\n", files[f].c_str(), l.kernel.c_str()); continue; }
        if (rd == 0) rows.push_back({files[f] + ":" + l.kernel + "/" + std::to_string(l.splits)});
        Row& row = rows[at++];
        // The allocations as they really are, not as they were meant to be.
        const Bytes have{tiles_a[0].used, scale_a.used, x.used, xs.used, signs.used, y.used, ys.used};
        if (!fits(l, have, err)) die(err);
        if (k->max_flat_workgroup_size != static_cast<uint32_t>(l.threads)) {
          die("refusing " + l.kernel + ": built for " + std::to_string(k->max_flat_workgroup_size) + " threads a group, asked for " + std::to_string(l.threads));
        }
        const uint32_t gx = static_cast<uint32_t>((l.N + l.cols - 1) / l.cols) * (pair ? 2u : 1u), gy = static_cast<uint32_t>((l.M + l.rows - 1) / l.rows);
        const uint32_t gz = static_cast<uint32_t>(l.splits);
        const uint16_t bx = static_cast<uint16_t>(l.threads);
        if (k->kernarg_segment_size > 1024) die(l.kernel + " takes more argument bytes than the bench holds");
        std::vector<AqlKernelDispatchPacket> pk(static_cast<size_t>(launches));
        for (int i = 0; i < launches; ++i) {
          const size_t off = static_cast<size_t>(i) * 1024, c = static_cast<size_t>(i % copies);
          KernargPacker p(*k, std::span<uint8_t>(args.mem.cpu_bytes() + off, k->kernarg_segment_size));
          bool ok = p.push_ptr(tiles_a[c].mem.va, err);
          if (lm) {
            ok = ok && p.push_ptr(tiles_b[c].mem.va, err) && p.push_ptr(scale_a.mem.va, err) && p.push<int32_t>(l.K / 32, err) &&
                 p.push_ptr(x.mem.va, err) && p.push_ptr(y.mem.va, err) && p.push<int32_t>(l.M, err) && p.push<int32_t>(l.N, err);
          } else if (pair) {  // N columns of t3p5, then N of t2, side by side in one output
            ok = ok && p.push_ptr(scale_a.mem.va, err) && p.push_ptr(tiles_b[c].mem.va, err) && p.push_ptr(scale_b.mem.va, err) &&
                 p.push_ptr(x.mem.va, err) && p.push_ptr(xs.mem.va, err) && p.push_ptr(y.mem.va, err) && p.push<int32_t>(l.M, err) &&
                 p.push<int32_t>(l.N, err) && p.push<int32_t>(l.N, err) && p.push<int32_t>(l.K, err) && p.push<int32_t>(0, err) &&
                 p.push<int32_t>(l.N, err) && p.push<int32_t>(2 * l.N, err) && p.push<int32_t>(3, err) && p.push<int32_t>(0, err);
          } else if (mlp) {
            ok = ok && p.push_ptr(scale_a.mem.va, err);
            ok = ok && p.push_ptr(tiles_b[c].mem.va, err) && p.push_ptr(scale_b.mem.va, err) && p.push_ptr(x.mem.va, err) &&
                 p.push_ptr(xs.mem.va, err) && p.push_ptr(signs.mem.va, err) && p.push_ptr(y.mem.va, err) && p.push_ptr(ys.mem.va, err) &&
                 p.push<int32_t>(l.M, err) && p.push<int32_t>(l.N, err) && p.push<int32_t>(l.K, err) && (!s4 || p.push<float>(0.9f, err));
          } else {
            ok = ok && p.push_ptr(scale_a.mem.va, err) && p.push_ptr(x.mem.va, err) && p.push_ptr(xs.mem.va, err) && p.push_ptr(y.mem.va, err) &&
                 p.push<int32_t>(l.M, err) && p.push<int32_t>(l.N, err) && p.push<int32_t>(l.K, err) && p.push<int32_t>(0, err) &&
                 p.push<int32_t>(l.N, err) && p.push<int32_t>(l.code, err) && p.push<int32_t>(0, err);
          }
          if (!ok || !p.finalize(gx, gy, gz, bx, 1, 1, err, rt.hidden_kernarg_context()) ||
              !rt.make_dispatch_packet(mods[f], *k, args.mem.va + off, gx, gy, gz, bx, 1, 1, pk[static_cast<size_t>(i)], err)) die(err);
        }
        // One launch alone first: a kernel that strays meets the guard before it is run in a burst.
        std::memset(y.mem.cpu_ptr, 0, y.used);
        if (!rt.submit_raw_burst(std::span<AqlKernelDispatchPacket>(pk.data(), 1), true, err)) die(err);
        guards_hold(row);
        if (asked_to_stop) die("stopped when asked, between bursts");
        if (rd == 0) {
          std::vector<uint8_t> out;
          if (mlp) {
            const Bytes b = bytes_needed(l);
            out.assign(y.as<uint8_t>(), y.as<uint8_t>() + b.y);
            out.insert(out.end(), ys.as<uint8_t>(), ys.as<uint8_t>() + b.y_scale);
          } else {
            std::vector<float> sum(M * N * (pair ? 2 : 1), 0.0f);
            for (int32_t z = 0; z < l.splits; ++z) {
              for (size_t i = 0; i < sum.size(); ++i) {
                const float v = y.as<float>()[static_cast<size_t>(z) * sum.size() + i];
                sum[i] += (l.splits > 1) ? v * scale_a.as<float>()[i % N] : v;
              }
            }
            out.resize(sum.size() * 4);
            std::memcpy(out.data(), sum.data(), out.size());
          }
          if (ref.empty()) ref = out;
          row.same = (out == ref);
          const size_t from = mlp ? bytes_needed(l).y : 0;
          double num = 0.0, den = 0.0;
          for (size_t i = from; i + 4 <= out.size(); i += 4) {
            float a = 0.f, b = 0.f;
            std::memcpy(&a, ref.data() + i, 4);
            std::memcpy(&b, out.data() + i, 4);
            num += static_cast<double>(a - b) * (a - b);
            den += static_cast<double>(a) * a;
          }
          row.rel = std::sqrt(num / std::max(den, 1e-300));
        }
        const auto t0 = std::chrono::steady_clock::now();
        if (!rt.submit_raw_burst(pk, true, err)) die(err);
        const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / launches;
        guards_hold(row);
        if (asked_to_stop) die("stopped when asked, between bursts");
        row.best = std::min(row.best, us);
        row.sum += us;
        ++row.n;
      }
    }
  }
  for (const Row& r : rows) {
    std::printf("%-64s best %8.1f us  mean %8.1f  %6.1f GB/s  %s  rel %.1e\n", r.name.c_str(), r.best, r.sum / r.n,
                (mlp || lm ? 2.0 : 1.0) * static_cast<double>(bytes_needed(first).tiles) / r.best / 1e3, r.same ? "same bits" : "DIFFERS  ", r.rel);
  }
  return 0;
}
