// SPDX-License-Identifier: Apache-2.0
// CPU test of the bench's refusals. The first case is a launch that once reset a gfx1151 GPU.
#include "plan.hpp"

#include <cstdio>

using namespace kps::kernel_bench;

static int failed = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAILED line %d: %s\n", __LINE__, #c); ++failed; } } while (0)

static Launch weights(int32_t splits) {
  Launch l;
  l.kernel = "k"; l.shape = Case::Weights; l.code = 3; l.M = 32; l.N = 6656; l.K = 19968;
  l.threads = 128; l.rows = 32; l.cols = 64; l.splits = splits;
  return l;
}

int main() {
  std::string err;
  // Six splits into an output made for four: refused, and the refusal says why.
  const Bytes four = bytes_needed(weights(4));
  CHECK(fits(weights(4), four, err));
  CHECK(!fits(weights(5), four, err));
  CHECK(!fits(weights(6), four, err));
  CHECK(err.find("output needs") != std::string::npos);
  CHECK(bytes_needed(weights(6)).y == size_t{32} * 6656 * 4 * 6);
  // Sizing from the largest launch in the list makes room for all of them.
  const Bytes all = at_least(four, bytes_needed(weights(6)));
  CHECK(fits(weights(4), all, err) && fits(weights(5), all, err) && fits(weights(6), all, err));
  // More rows, a wider N, a wider K, a fatter code.
  { Launch l = weights(4); l.M = 64; CHECK(!fits(l, four, err)); }
  { Launch l = weights(4); l.N = 8192; CHECK(!fits(l, four, err)); }
  { Launch l = weights(1); l.K = 26624; CHECK(!fits(l, four, err)); }
  { Launch l = weights(4); l.code = 2; const Bytes t3 = bytes_needed(l); CHECK(!fits(weights(4), t3, err)); }
  // Shapes no kernel has.
  { Launch l = weights(0); CHECK(!sane(l, err)); }
  { Launch l = weights(1); l.M = 0; CHECK(!sane(l, err)); }
  { Launch l = weights(1); l.K = 100; CHECK(!sane(l, err)); }
  { Launch l = weights(1); l.code = 9; CHECK(!sane(l, err)); }
  { Launch l = weights(2); l.shape = Case::Mlp; l.N = 19968; l.K = 6656; CHECK(!sane(l, err)); l.splits = 1; CHECK(sane(l, err)); }
  // Word scoring: planes for every word, and no more rows than its kernels take.
  { Launch l = weights(1); l.shape = Case::Score; l.N = 202048; l.K = 6656; CHECK(sane(l, err)); const Bytes b = bytes_needed(l);
    CHECK(b.tiles == size_t{202048} * 832 && b.y == size_t{32} * 202048 * 4); l.M = 64; CHECK(!sane(l, err)); CHECK(!fits(l, b, err)); }
  // Two matrices in one launch write two outputs side by side.
  { Launch l = weights(1); l.shape = Case::Pair; l.N = 4096; l.K = 6656; CHECK(sane(l, err)); CHECK(bytes_needed(l).y == size_t{32} * 4096 * 4 * 2);
    l.splits = 2; CHECK(!sane(l, err)); }
  // A shape is stated in full or not taken at all.
  { Launch l; CHECK(parse_shape("k_x:128:32:64:3", l, err) && l.splits == 3 && l.cols == 64 && l.kernel == "k_x"); }
  { Launch l; CHECK(!parse_shape("k_x", l, err)); CHECK(!parse_shape("k_x:128:32:64", l, err)); CHECK(!parse_shape("k_x:128:32:64:3:9", l, err)); }
  // The guard holds one split too many, and says where the write landed.
  {
    const Launch l = weights(4);
    const size_t slice = size_t{32} * 6656 * 4;
    CHECK(guard_bytes(l) >= 2 * slice);
    std::vector<uint8_t> buf(four.y + guard_bytes(l));
    const std::span<uint8_t> guard(buf.data() + four.y, guard_bytes(l));
    fill_guard(guard);
    CHECK(first_broken(guard) == -1);
    std::memset(buf.data(), 0, four.y);
    CHECK(first_broken(guard) == -1);
    buf[four.y + 12345] = 0;
    CHECK(first_broken(guard) == 12345);
  }
  std::printf(failed ? "%d checks failed\n" : "kernel bench refusals: all checks passed\n", failed);
  return failed ? 1 : 0;
}
