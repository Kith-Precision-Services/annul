// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// Unit, exactness, edge-case, Metal parity, and Metal microbenchmark test for
// Zero-Scale Split Bit-Plane 2-Bit lm_head Shortlist (k_muse_lm_head_*).

#include "kps/keel/muse_glimmer_engine.hpp"
#include "kps/keel/muse_lm_head_shortlist.hpp"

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
#include <limits>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <unistd.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unordered_set>
#include <vector>

using namespace kps::keel;
using namespace kps::keel::lm_head_sl;

namespace {

struct DetRng {
  uint64_t state;
  explicit DetRng(uint64_t seed) : state(seed) {}
  uint64_t next_u64() {
    uint64_t z = (state += 0x9e3779b97f4a7c15ull);
    z = (z ^ (z >> 30u)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27u)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31u);
  }
  float next_normal(float scale = 1.0f) {
    const double u1 = std::max(1e-12, static_cast<double>(next_u64() >> 11u) * (1.0 / 9007199254740992.0));
    const double u2 = static_cast<double>(next_u64() >> 11u) * (1.0 / 9007199254740992.0);
    return static_cast<float>(std::sqrt(-2.0 * std::log(u1)) * std::cos(6.283185307179586 * u2)) * scale;
  }
};

uint16_t f32_to_bf16(float f) {
  uint32_t x = 0;
  std::memcpy(&x, &f, 4);
  const uint32_t lsb = (x >> 16u) & 1u;
  x += 0x7FFFu + lsb;
  return static_cast<uint16_t>(x >> 16u);
}

void quant_matrix_q8_soa(
    const std::vector<float>& w_f32,
    int32_t V,
    int32_t D,
    int32_t d_stride,
    std::vector<int8_t>& w_qs,
    std::vector<uint16_t>& w_d) {
  const int32_t nblk = D / 32;
  w_qs.assign(static_cast<size_t>(V) * D, 0);
  w_d.assign(static_cast<size_t>(V) * d_stride, 0u);
  const unsigned nt = std::min<unsigned>(16u, std::max<unsigned>(1u, std::thread::hardware_concurrency()));
  auto worker = [&](int32_t r0, int32_t r1) {
    for (int32_t r = r0; r < r1; ++r) {
      const float* src = w_f32.data() + static_cast<size_t>(r) * D;
      int8_t* qdst = w_qs.data() + static_cast<size_t>(r) * D;
      uint16_t* ddst = w_d.data() + static_cast<size_t>(r) * d_stride;
      for (int32_t b = 0; b < nblk; ++b) {
        const float* blk = src + static_cast<size_t>(b) * 32u;
        float amax = 0.0f;
        for (int32_t i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(blk[i]));
        const float d = amax * (1.0f / 127.0f);
        const float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        ddst[b] = f32_to_f16(d);
        for (int32_t i = 0; i < 32; ++i) {
          qdst[b * 32 + i] = static_cast<int8_t>(std::clamp(static_cast<int32_t>(std::lround(blk[i] * id)), -127, 127));
        }
      }
    }
  };
  if (V >= 1024 && nt > 1u) {
    std::vector<std::thread> ths;
    const int32_t chunk = (V + static_cast<int32_t>(nt) - 1) / static_cast<int32_t>(nt);
    for (unsigned t = 0; t < nt; ++t) {
      const int32_t rb = static_cast<int32_t>(t) * chunk;
      const int32_t re = std::min(V, rb + chunk);
      if (rb < re) ths.emplace_back(worker, rb, re);
    }
    for (auto& th : ths) th.join();
  } else {
    worker(0, V);
  }
}

void build_unit_sphere_q8_parallel(
    int32_t V,
    int32_t D,
    int32_t d_stride,
    uint64_t seed,
    std::vector<int8_t>& w_qs,
    std::vector<uint16_t>& w_d) {
  const int32_t nblk = D / 32;
  w_qs.assign(static_cast<size_t>(V) * D, 0);
  w_d.assign(static_cast<size_t>(V) * d_stride, 0u);
  const float target_norm = std::sqrt(static_cast<float>(D)) * (1.0f / 16.0f);  // std = 1/16
  const unsigned nt = std::min<unsigned>(16u, std::max<unsigned>(1u, std::thread::hardware_concurrency()));
  auto worker = [&](int32_t r0, int32_t r1) {
    std::vector<float> row(static_cast<size_t>(D));
    for (int32_t r = r0; r < r1; ++r) {
      DetRng rng(seed ^ (static_cast<uint64_t>(r) * 0x9e3779b97f4a7c15ull));
      double sq = 0.0;
      for (int32_t c = 0; c < D; ++c) {
        const float v = rng.next_normal(1.0f);
        row[static_cast<size_t>(c)] = v;
        sq += static_cast<double>(v) * static_cast<double>(v);
      }
      const float sc = target_norm / static_cast<float>(std::sqrt(sq));
      int8_t* qdst = w_qs.data() + static_cast<size_t>(r) * D;
      uint16_t* ddst = w_d.data() + static_cast<size_t>(r) * d_stride;
      for (int32_t b = 0; b < nblk; ++b) {
        float amax = 0.0f;
        for (int32_t i = 0; i < 32; ++i) {
          const float v = row[static_cast<size_t>(b * 32 + i)] * sc;
          row[static_cast<size_t>(b * 32 + i)] = v;
          amax = std::max(amax, std::fabs(v));
        }
        const float d = amax * (1.0f / 127.0f);
        const float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        ddst[b] = f32_to_f16(d);
        for (int32_t i = 0; i < 32; ++i) {
          qdst[b * 32 + i] = static_cast<int8_t>(std::clamp(
              static_cast<int32_t>(std::lround(row[static_cast<size_t>(b * 32 + i)] * id)), -127, 127));
        }
      }
    }
  };
  std::vector<std::thread> ths;
  const int32_t chunk = (V + static_cast<int32_t>(nt) - 1) / static_cast<int32_t>(nt);
  for (unsigned t = 0; t < nt; ++t) {
    const int32_t rb = static_cast<int32_t>(t) * chunk;
    const int32_t re = std::min(V, rb + chunk);
    if (rb < re) ths.emplace_back(worker, rb, re);
  }
  for (auto& th : ths) th.join();
}

void make_planted_hidden_state(
    const int8_t* w_qs,
    const uint16_t* w_d,
    int32_t V,
    int32_t D,
    int32_t d_stride,
    DetRng& rng,
    std::vector<float>& out_x) {
  // Construct a realistic RMS-normed final hidden state aligned with ~8 active vocab directions
  // (strong top-1 plus realistic top-64 tail competing over Gaussian background).
  out_x.assign(static_cast<size_t>(D), 0.0f);
  const int32_t nblk = D / 32;
  for (int32_t c = 0; c < D; ++c) out_x[static_cast<size_t>(c)] = rng.next_normal(0.08f);
  const int32_t n_sig = 12;
  for (int32_t k = 0; k < n_sig; ++k) {
    const int32_t tok = static_cast<int32_t>(rng.next_u64() % static_cast<uint64_t>(V));
    const float w = (k == 0) ? 0.90f : (0.55f * std::pow(0.86f, static_cast<float>(k)));
    const int8_t* qr = w_qs + static_cast<size_t>(tok) * D;
    const uint16_t* dr = w_d + static_cast<size_t>(tok) * d_stride;
    for (int32_t b = 0; b < nblk; ++b) {
      const float d = f16_to_f32(dr[b]);
      for (int32_t i = 0; i < 32; ++i) {
        out_x[static_cast<size_t>(b * 32 + i)] += w * d * static_cast<float>(qr[b * 32 + i]);
      }
    }
  }
  double sq = 0.0;
  for (float v : out_x) sq += static_cast<double>(v) * static_cast<double>(v);
  const float inv = static_cast<float>(std::sqrt(static_cast<double>(D) / std::max(1e-12, sq)));
  for (float& v : out_x) v *= inv;
}

void test_bit_helpers() {
  for (uint32_t s4 = 0; s4 < 16u; ++s4) {
    const uint32_t p = unpack_1b_nibble_i8x4(s4);
    for (int32_t b = 0; b < 4; ++b) {
      const int32_t got = static_cast<int8_t>((p >> (b * 8)) & 0xFFu);
      const int32_t exp = ((s4 >> b) & 1u) ? 1 : -1;
      assert(got == exp);
    }
  }
  for (uint32_t m4 = 0; m4 < 16u; ++m4) {
    for (uint32_t s4 = 0; s4 < 16u; ++s4) {
      const uint32_t p = unpack_2b_nibble_i8x4(s4, m4);
      for (int32_t b = 0; b < 4; ++b) {
        const int32_t got = static_cast<int8_t>((p >> (b * 8)) & 0xFFu);
        const int32_t mag = ((m4 >> b) & 1u) ? 10 : 3;
        const int32_t exp = ((s4 >> b) & 1u) ? mag : -mag;
        assert(got == exp);
      }
    }
  }
  const float vals[] = {-1e10f, -3.5f, -1e-6f, -0.0f, 0.0f, 1e-6f, 3.5f, 1e10f};
  uint32_t prev = 0u;
  for (size_t i = 0; i < sizeof(vals) / sizeof(vals[0]); ++i) {
    const uint32_t k = float_to_ordered_u32(vals[i]);
    if (i > 0) assert(k > prev);
    const float rt = ordered_u32_to_float(k);
    assert(rt == vals[i]);
    prev = k;
  }
  assert(float_to_ordered_u32(std::numeric_limits<float>::quiet_NaN()) == 0u);
  assert(float_to_ordered_u32(std::numeric_limits<float>::infinity()) == 0u);
  std::printf("[PASS] test_bit_helpers\n");
}

void test_pack_and_host_edge_cases() {
  DetRng rng(42);
  const int32_t V = 512, D = 128, d_stride = 16;
  std::vector<float> w_f32(static_cast<size_t>(V) * D);
  for (int32_t r = 0; r < V; ++r) {
    const float row_gain = 0.05f + 0.002f * static_cast<float>(r % 17);
    for (int32_t c = 0; c < D; ++c) w_f32[static_cast<size_t>(r) * D + c] = rng.next_normal(row_gain);
  }
  std::vector<int8_t> w_qs;
  std::vector<uint16_t> w_d;
  quant_matrix_q8_soa(w_f32, V, D, d_stride, w_qs, w_d);

  std::vector<uint16_t> w_bf16(w_f32.size());
  for (size_t i = 0; i < w_f32.size(); ++i) w_bf16[i] = f32_to_bf16(w_f32[i]);

  const BitPlaneLayout L = compute_bitplane_layout(V, D);
  std::vector<uint8_t> bp_q8(L.total_bytes, 0u), bp_bf16(L.total_bytes, 0u);
  pack_bitplanes_from_q8_soa(w_qs.data(), w_d.data(), V, D, d_stride, bp_q8.data(), 2u);
  pack_bitplanes_from_bf16(w_bf16.data(), V, D, bp_bf16.data(), 2u);
  const uint16_t* rs_q8 = reinterpret_cast<const uint16_t*>(bp_q8.data() + L.row_scale_off);
  const uint16_t* rs_bf16 = reinterpret_cast<const uint16_t*>(bp_bf16.data() + L.row_scale_off);
  for (int32_t r = 0; r < V; ++r) {
    const float s1 = f16_to_f32(rs_q8[r]);
    const float s2 = f16_to_f32(rs_bf16[r]);
    assert(std::fabs(s1 - s2) < 0.005f);
  }

  // Test forced IDs (duplicates + out-of-range + valid), sentinel values, and exactness.
  std::vector<float> x(static_cast<size_t>(D));
  for (float& v : x) v = rng.next_normal(1.0f);
  std::vector<float> full(static_cast<size_t>(V)), sl(static_cast<size_t>(V));
  auto r_full = run_host_shortlist_q8(
      bp_q8.data(), w_qs.data(), w_d.data(), d_stride, x.data(), 1, V, D,
      MuseLmHeadShortlistMode::Off, 256, 64, 0.0f, 0.5f, 30.0f, nullptr, 0, full.data());
  assert(r_full.fell_back_full);

  const int32_t raw_force[6] = {7, 7, -1, 99999, 123, 511};
  auto r_sl = run_host_shortlist_q8(
      bp_q8.data(), w_qs.data(), w_d.data(), d_stride, x.data(), 1, V, D,
      MuseLmHeadShortlistMode::OneTwoBit, 256, 64, 0.0f, 0.5f, 30.0f, raw_force, 6, sl.data());
  assert(!r_sl.fell_back_full);
  int32_t n_exact = 0, n_sent = 0;
  for (int32_t r = 0; r < V; ++r) {
    if (sl[r] == kLmHeadShortlistSentinel) {
      ++n_sent;
    } else {
      assert(sl[r] == full[r]);  // bit-identical exact Q8_0 logit
      ++n_exact;
    }
  }
  assert(n_exact >= 64 && n_exact <= 67 && n_exact + n_sent == V);
  assert(sl[7] == full[7] && sl[123] == full[123] && sl[511] == full[511]);

  // Margin guard fallback triggers exact full Q8_0 output.
  auto r_fb = run_host_shortlist_q8(
      bp_q8.data(), w_qs.data(), w_d.data(), d_stride, x.data(), 1, V, D,
      MuseLmHeadShortlistMode::OneTwoBit, 256, 64, 1e6f, 0.5f, 30.0f, nullptr, 0, sl.data());
  assert(r_fb.fell_back_full);
  assert(r_fb.argmax == r_full.argmax);
  for (int32_t r = 0; r < V; ++r) assert(sl[r] == full[r]);

  // N_in <= K edge case + all-tie edge case.
  std::vector<float> zero_x(static_cast<size_t>(D), 0.0f);
  auto r_tie = run_host_shortlist_q8(
      bp_q8.data(), w_qs.data(), w_d.data(), d_stride, zero_x.data(), 1, V, D,
      MuseLmHeadShortlistMode::TwoBit, 512, 512, 0.0f, 1.0f, 0.0f, nullptr, 0, sl.data());
  assert(!r_tie.fell_back_full && r_tie.margins[0] > 1e20f);
  for (int32_t r = 0; r < V; ++r) assert(sl[r] == 0.0f);

  std::printf("[PASS] test_pack_and_host_edge_cases\n");
}

void test_host_recall_and_exactness(int32_t V, int32_t D, int32_t n_toks, int32_t k1, int32_t k2) {
  const int32_t nblk = D / 32;
  const int32_t d_stride = static_cast<int32_t>(align_up(static_cast<size_t>(nblk), 16u));
  std::vector<int8_t> w_qs;
  std::vector<uint16_t> w_d;
  build_unit_sphere_q8_parallel(V, D, d_stride, 0xA11CE5EEDULL, w_qs, w_d);
  const BitPlaneLayout L = compute_bitplane_layout(V, D);
  std::vector<uint8_t> bp(L.total_bytes, 0u);
  pack_bitplanes_from_q8_soa(w_qs.data(), w_d.data(), V, D, d_stride, bp.data());

  DetRng rng(0xBEEFC0DEULL);
  int32_t top1_hits_1b2b = 0, top1_hits_2b = 0;
  int64_t top64_hits_1b2b = 0, top64_hits_2b = 0;
  std::vector<float> full(static_cast<size_t>(V)), sl(static_cast<size_t>(V));
  for (int32_t t = 0; t < n_toks; ++t) {
    std::vector<float> x;
    make_planted_hidden_state(w_qs.data(), w_d.data(), V, D, d_stride, rng, x);
    auto rf = run_host_shortlist_q8(
        bp.data(), w_qs.data(), w_d.data(), d_stride, x.data(), 1, V, D,
        MuseLmHeadShortlistMode::Off, k1, k2, 0.0f, 0.5f, 30.0f, nullptr, 0, full.data());
    std::vector<std::pair<float, int32_t>> top64;
    top64.reserve(static_cast<size_t>(V));
    for (int32_t r = 0; r < V; ++r) top64.emplace_back(full[r], r);
    std::partial_sort(top64.begin(), top64.begin() + 64, top64.end(),
                      [](const auto& a, const auto& b) {
                        return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
                      });

    auto r1 = run_host_shortlist_q8(
        bp.data(), w_qs.data(), w_d.data(), d_stride, x.data(), 1, V, D,
        MuseLmHeadShortlistMode::OneTwoBit, k1, k2, 0.0f, 0.5f, 30.0f, nullptr, 0, sl.data());
    if (r1.argmax[0] == rf.argmax[0]) ++top1_hits_1b2b;
    for (int32_t i = 0; i < 64; ++i) {
      const int32_t id = top64[static_cast<size_t>(i)].second;
      if (sl[id] != kLmHeadShortlistSentinel) {
        assert(sl[id] == full[id]);
        ++top64_hits_1b2b;
      }
    }

    auto r2 = run_host_shortlist_q8(
        bp.data(), w_qs.data(), w_d.data(), d_stride, x.data(), 1, V, D,
        MuseLmHeadShortlistMode::TwoBit, k1, k2, 0.0f, 0.5f, 30.0f, nullptr, 0, sl.data());
    if (r2.argmax[0] == rf.argmax[0]) ++top1_hits_2b;
    for (int32_t i = 0; i < 64; ++i) {
      const int32_t id = top64[static_cast<size_t>(i)].second;
      if (sl[id] != kLmHeadShortlistSentinel) {
        assert(sl[id] == full[id]);
        ++top64_hits_2b;
      }
    }
  }
  const double t1_1b2b = 100.0 * top1_hits_1b2b / n_toks;
  const double t64_1b2b = 100.0 * top64_hits_1b2b / (n_toks * 64.0);
  const double t1_2b = 100.0 * top1_hits_2b / n_toks;
  const double t64_2b = 100.0 * top64_hits_2b / (n_toks * 64.0);
  std::printf("[PASS] host_recall [V=%d,D=%d,n=%d,K1=%d,K2=%d]: 1b2b t1=%.2f%% t64=%.2f%% | 2b t1=%.2f%% t64=%.2f%%\n",
              V, D, n_toks, k1, k2, t1_1b2b, t64_1b2b, t1_2b, t64_2b);
  assert(top1_hits_1b2b == n_toks);
  assert(top1_hits_2b == n_toks);
  assert(t64_1b2b >= 95.0);
  assert(t64_2b >= 98.0);
}

#if (defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL) || \
    (defined(ANNUL_HAS_CATALYST_CUDA) && ANNUL_HAS_CATALYST_CUDA) || \
    (defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL)
struct StTensor {
  std::string name;
  std::vector<int64_t> shape;
  std::vector<uint8_t> bytes;
};

StTensor make_bf16_rand(const std::string& name, std::vector<int64_t> shape, DetRng& rng, float scale) {
  size_t n = 1;
  for (int64_t d : shape) n *= static_cast<size_t>(d);
  StTensor t{name, std::move(shape), std::vector<uint8_t>(n * 2u)};
  uint16_t* dst = reinterpret_cast<uint16_t*>(t.bytes.data());
  for (size_t i = 0; i < n; ++i) dst[i] = f32_to_bf16(rng.next_normal(scale));
  return t;
}

StTensor make_bf16_const(const std::string& name, std::vector<int64_t> shape, float val) {
  size_t n = 1;
  for (int64_t d : shape) n *= static_cast<size_t>(d);
  StTensor t{name, std::move(shape), std::vector<uint8_t>(n * 2u)};
  uint16_t* dst = reinterpret_cast<uint16_t*>(t.bytes.data());
  const uint16_t bv = f32_to_bf16(val);
  for (size_t i = 0; i < n; ++i) dst[i] = bv;
  return t;
}

std::vector<uint8_t> serialize_safetensors(const std::vector<StTensor>& ts) {
  std::ostringstream hdr;
  hdr << "{";
  size_t off = 0;
  for (size_t i = 0; i < ts.size(); ++i) {
    if (i > 0) hdr << ",";
    const auto& t = ts[i];
    hdr << "\"" << t.name << "\":{\"dtype\":\"BF16\",\"shape\":[";
    for (size_t j = 0; j < t.shape.size(); ++j) {
      if (j > 0) hdr << ",";
      hdr << t.shape[j];
    }
    hdr << "],\"data_offsets\":[" << off << "," << (off + t.bytes.size()) << "]}";
    off += t.bytes.size();
  }
  hdr << "}";
  std::string hs = hdr.str();
  while ((hs.size() + 8u) % 8u != 0u) hs.push_back(' ');
  const uint64_t hlen = hs.size();
  std::vector<uint8_t> blob;
  blob.reserve(8u + hlen + off);
  blob.insert(blob.end(), reinterpret_cast<const uint8_t*>(&hlen),
              reinterpret_cast<const uint8_t*>(&hlen) + 8u);
  blob.insert(blob.end(), hs.begin(), hs.end());
  for (const auto& t : ts) blob.insert(blob.end(), t.bytes.begin(), t.bytes.end());
  return blob;
}

struct TempDirGuard {
  std::filesystem::path dir;
  explicit TempDirGuard(const char* prefix) {
    std::string pattern = (std::filesystem::temp_directory_path() /
                           (std::string(prefix) + "_XXXXXX")).string();
    const char* created = ::mkdtemp(pattern.data());
    if (!created) throw std::runtime_error("cannot create private Muse test directory");
    dir = created;
  }
  ~TempDirGuard() {
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
  }
};

void write_text_file(const std::filesystem::path& p, const std::string& content) {
  std::ofstream out(p, std::ios::binary | std::ios::trunc);
  assert(out.good());
  out.write(content.data(), static_cast<std::streamsize>(content.size()));
  assert(out.good());
}

void write_bin_file(const std::filesystem::path& p, const std::vector<uint8_t>& bytes) {
  std::ofstream out(p, std::ios::binary | std::ios::trunc);
  assert(out.good());
  out.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
  assert(out.good());
}

void build_solospec_adapter_dir(const std::filesystem::path& dir, const MuseGlimmerArchConfig& arch) {
  write_text_file(
      dir / "adapter_config.json",
      "{\"peft_type\":\"LORA\",\"r\":4,\"lora_alpha\":8.0,"
      "\"target_modules\":[\"q_proj\",\"k_proj\",\"v_proj\",\"o_proj\",\"gate_proj\"]}");
  write_text_file(
      dir / "solospec_config.json",
      "{\"block_size\":4,\"verify_nodes\":4,\"mask_token_id\":126,"
      "\"carry_top_k\":4,\"draft_layer_ids\":[0,1]}");
  const int32_t r = 4;
  const int64_t D = arch.dim;
  const int64_t qdim = arch.n_heads * arch.head_dim;
  const int64_t kvdim = arch.n_kv_heads * arch.head_dim;
  DetRng rng(123456789ull);
  std::vector<StTensor> ts;
  auto push_pair = [&](int32_t l, const char* mod, int64_t in_d, int64_t out_d) {
    const std::string base = "base_model.model.model.language_model.layers." +
                             std::to_string(l) + ".self_attn." + mod + ".";
    ts.push_back(make_bf16_rand(base + "lora_A.weight", {r, in_d}, rng, 0.1f));
    ts.push_back(make_bf16_rand(base + "lora_B.weight", {out_d, r}, rng, 0.08f));
  };
  for (int32_t l = 0; l < arch.n_layers; ++l) {
    push_pair(l, "q_proj", D, qdim);
    push_pair(l, "k_proj", D, kvdim);
    push_pair(l, "v_proj", D, kvdim);
    push_pair(l, "o_proj", qdim, D);
    push_pair(l, "gate_proj", D, qdim);
  }
  write_bin_file(dir / "adapter_model.safetensors", serialize_safetensors(ts));
}

int32_t argmax_span(const float* p, int32_t n) {
  int32_t best = 0;
  float bv = p[0];
  for (int32_t i = 1; i < n; ++i) {
    if (p[i] > bv) {
      bv = p[i];
      best = i;
    }
  }
  return best;
}

void assert_sparse_matches_dense(
    const MuseGlimmerEngine::SparseLogitsBatch& sp,
    const std::vector<float>& dense,
    int32_t n_rows,
    int32_t vocab_size,
    int32_t min_count,
    float tol,
    bool check_argmax,
    const std::vector<int32_t>* must_contain = nullptr) {
  assert(sp.valid() && sp.n_rows == n_rows);
  for (int32_t m = 0; m < n_rows; ++m) {
    const auto rw = sp.row(m);
    assert(rw.count >= min_count);
    const size_t base = static_cast<size_t>(m) * static_cast<size_t>(vocab_size);
    int32_t sp_best_id = rw.ids[0];
    float sp_best_v = rw.logits[0];
    for (int32_t i = 0; i < rw.count; ++i) {
      const int32_t id = rw.ids[i];
      assert(id >= 0 && id < vocab_size);
      assert(std::fabs(rw.logits[i] - dense[base + static_cast<size_t>(id)]) < tol);
      if (rw.logits[i] > sp_best_v || (rw.logits[i] == sp_best_v && id < sp_best_id)) {
        sp_best_v = rw.logits[i];
        sp_best_id = id;
      }
    }
    if (must_contain) {
      for (int32_t fid : *must_contain) {
        bool found = false;
        for (int32_t i = 0; i < rw.count; ++i) {
          if (rw.ids[i] == fid) {
            found = true;
            break;
          }
        }
        assert(found);
      }
    }
    if (check_argmax) {
      const int32_t dense_best = argmax_span(dense.data() + base, vocab_size);
      if (sp_best_id != dense_best) {
        // wmma64 (dense) vs q8_gemv_gather (shortlist) can flip near-ties within tol.
        assert(std::fabs(sp_best_v - dense[base + dense_best]) <= tol);
        assert(std::fabs(dense[base + sp_best_id] - dense[base + dense_best]) <= tol);
      }
    }
  }
}

template <typename T> void write_pod_vec(const std::filesystem::path& p, const std::vector<T>& v) {
  std::ofstream out(p, std::ios::binary | std::ios::trunc);
  assert(out.good());
  const uint64_t n = static_cast<uint64_t>(v.size());
  out.write(reinterpret_cast<const char*>(&n), sizeof(n));
  if (n > 0) out.write(reinterpret_cast<const char*>(v.data()), static_cast<std::streamsize>(n * sizeof(T)));
  assert(out.good());
  out.close();
  assert(out.good());
}
template <typename T> std::vector<T> read_pod_vec(const std::filesystem::path& p) {
  std::ifstream in(p, std::ios::binary);
  assert(in.good());
  uint64_t n = 0;
  in.read(reinterpret_cast<char*>(&n), sizeof(n));
  assert(in.good());
  assert(n && n <= (std::filesystem::file_size(p) - sizeof(n)) / sizeof(T));
  std::vector<T> v(static_cast<size_t>(n));
  if (n > 0) in.read(reinterpret_cast<char*>(v.data()), static_cast<std::streamsize>(n * sizeof(T)));
  assert(in.good());
  return v;
}
template <typename Fn> void run_isolated(Fn&& fn) {
#if defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL
  std::fflush(nullptr);
  const pid_t pid = ::fork();
  assert(pid >= 0);
  if (pid == 0) { fn(); std::fflush(nullptr); ::_exit(0); }
  int status = 0;
  assert(::waitpid(pid, &status, 0) == pid);
  assert(WIFEXITED(status) && WEXITSTATUS(status) == 0);
#else
  fn();
#endif
}
MuseGlimmerArchConfig make_test_arch() {
  MuseGlimmerArchConfig arch{};
  arch.dim = 128;
  arch.intermediate_size = 256;
  arch.n_layers = 2;
  arch.n_heads = 16;
  arch.n_kv_heads = 1;
  arch.head_dim = 128;
  arch.vocab_size = 512;
  arch.sliding_window = 16;
  arch.qk_scale_factor = 1.0f;
  arch.output_multiplier = 0.5f;
  arch.final_logit_softcapping = 30.0f;
  arch.rms_norm_eps = 1e-6f;
  arch.post_norm_eps = 1e-6f;
  arch.is_sliding = {true, false};
  arch.layer_rope_theta = {10000.0f, 0.0f};
  return arch;
}
std::vector<uint8_t> make_test_blob(const MuseGlimmerArchConfig& arch, DetRng& rng, std::vector<StTensor>& ts) {
  ts.clear();
  ts.push_back(make_bf16_rand("model.language_model.embed_tokens.weight", {arch.vocab_size, arch.dim}, rng, 0.2f));
  ts.push_back(make_bf16_const("model.language_model.norm.weight", {arch.dim}, 1.0f));
  ts.push_back(make_bf16_rand("lm_head.weight", {arch.vocab_size, arch.dim}, rng, 0.1f));
  for (int32_t l = 0; l < arch.n_layers; ++l) {
    const std::string p = "model.language_model.layers." + std::to_string(l);
    ts.push_back(make_bf16_const(p + ".input_layernorm.weight", {arch.dim}, 0.0f));
    ts.push_back(make_bf16_const(p + ".post_attention_layernorm.weight", {arch.dim}, 0.0f));
    ts.push_back(make_bf16_const(p + ".pre_feedforward_layernorm.weight", {arch.dim}, 0.0f));
    ts.push_back(make_bf16_const(p + ".post_feedforward_layernorm.weight", {arch.dim}, 0.0f));
    ts.push_back(make_bf16_rand(p + ".self_attn.q_proj.weight", {arch.n_heads * arch.head_dim, arch.dim}, rng, 0.05f));
    ts.push_back(make_bf16_rand(p + ".self_attn.gate_proj.weight", {arch.n_heads * arch.head_dim, arch.dim}, rng, 0.05f));
    ts.push_back(make_bf16_rand(p + ".self_attn.k_proj.weight", {arch.n_kv_heads * arch.head_dim, arch.dim}, rng, 0.05f));
    ts.push_back(make_bf16_rand(p + ".self_attn.v_proj.weight", {arch.n_kv_heads * arch.head_dim, arch.dim}, rng, 0.05f));
    ts.push_back(make_bf16_rand(p + ".self_attn.o_proj.weight", {arch.dim, arch.n_heads * arch.head_dim}, rng, 0.05f));
    ts.push_back(make_bf16_rand(p + ".mlp.gate_proj.weight", {arch.intermediate_size, arch.dim}, rng, 0.05f));
    ts.push_back(make_bf16_rand(p + ".mlp.up_proj.weight", {arch.intermediate_size, arch.dim}, rng, 0.05f));
    ts.push_back(make_bf16_rand(p + ".mlp.down_proj.weight", {arch.dim, arch.intermediate_size}, rng, 0.05f));
  }
  return serialize_safetensors(ts);
}
MuseInitOptions make_test_opts(MuseLmHeadShortlistMode mode, int32_t k, float margin, bool graphs, const char* metal_dir) {
  MuseInitOptions o{};
  o.max_ctx = 256;
  o.max_batch = 160;
  o.max_logit_rows = 128;
  o.max_slots = 4;
  o.elastic_kv = false;
  o.use_graphs = graphs;
  o.weight_mode = MuseWeightMode::Mxfp4;
  o.kv_quant = tq_kv::VellumKvQuantMode::FP16;
  o.lm_head_shortlist_mode = mode;
  o.lm_head_shortlist_k = k;
  o.lm_head_shortlist_k1 = 256;
  o.lm_head_shortlist_min_vocab = 0;
  o.lm_head_shortlist_margin_min = margin;
  if (metal_dir) o.hsaco_path = metal_dir;
  return o;
}

solospec::VellumTreePlan make_test_tree_plan(int32_t base_pos, int32_t last) {
  solospec::VellumTreePlan plan{};
  plan.base_pos = base_pos;
  plan.n_nodes = 4;
  plan.token_ids[0] = 9; plan.token_ids[1] = 111; plan.token_ids[2] = 222; plan.token_ids[3] = last;
  plan.parent_idx[0] = -1; plan.parent_idx[1] = 0; plan.parent_idx[2] = 0; plan.parent_idx[3] = 1;
  assert(plan.rebuild_metadata() && plan.validate());
  return plan;
}
MuseGlimmerEngine::TreeVerifyCarrySpec make_test_carry_spec(const solospec::VellumTreePlan& plan) {
  MuseGlimmerEngine::TreeVerifyCarrySpec vc{};
  vc.n_nodes = 4;
  vc.apply_lora = true;
  for (int32_t c = 0; c < vc.n_nodes; ++c) {
    vc.token_ids[static_cast<size_t>(c)] = (c == 0) ? -1 : 126;
    vc.logical_pos[static_cast<size_t>(c)] = plan.base_pos + 1 + c;
    vc.ancestry_mask[static_cast<size_t>(c)] = 1u | (((1u << (c + 1)) - 1u) << 4u);
  }
  return vc;
}
constexpr int32_t kPrompt[] = {1, 7, 13, 42};
constexpr int32_t kDecodeSlots[] = {0, 1, 2, 3};
constexpr int32_t kDecodeTokens[] = {3, 11, 29, 47};

std::vector<int32_t> linear_tokens(int32_t n, int32_t vocab_size) {
  std::vector<int32_t> tokens(static_cast<size_t>(n));
  for (int32_t i = 0; i < n; ++i) tokens[static_cast<size_t>(i)] = (i * 19 + 5) % vocab_size;
  return tokens;
}
void run_dense_child(const std::filesystem::path& out_dir, const char* metal_dir) {
  const MuseGlimmerArchConfig arch = make_test_arch();
  DetRng rng(0xD35E7ULL);
  std::vector<StTensor> ts;
  const auto blob = make_test_blob(arch, rng, ts);
  std::string err;
  MuseGlimmerEngine eng;
  assert(eng.init(make_test_opts(MuseLmHeadShortlistMode::Off, 64, 0.0f, true, metal_dir), err));
  assert(eng.load_from_memory(blob, arch, err));
  assert(!eng.lm_head_shortlist_active());
  const auto& prompt = kPrompt;
  std::vector<float> l;
  int32_t t = -1;
  assert(eng.prefill_slot(0, prompt, t, &l, err));
  write_pod_vec(out_dir / "dense_prefill_prompt.bin", l);
  write_pod_vec(out_dir / "dense_t_prefill_prompt.bin", std::vector<int32_t>{t});
  const int32_t one[1] = {5};
  assert(eng.prefill_slot(0, one, t, &l, err));
  write_pod_vec(out_dir / "dense_prefill_one.bin", l);
  auto plan = make_test_tree_plan(eng.slot_pos(0), 511);
  std::vector<float> tv;
  assert(eng.forward_tree_verify(0, plan, tv, err));
  write_pod_vec(out_dir / "dense_tree_verify.bin", tv);
  plan.token_ids[3] = 333;
  assert(eng.forward_tree_verify(0, plan, tv, err));
  write_pod_vec(out_dir / "dense_tree_verify_333.bin", tv);
  for (int32_t L : {16, 48, 64, 96, 128}) {
    eng.reset_all_slots();
    assert(eng.prefill_slot(0, prompt, t, &l, err));
    const auto lin = linear_tokens(L, arch.vocab_size);
    std::vector<float> lv;
    std::vector<int32_t> am;
    assert(eng.forward_linear_verify(0, lin, &lv, &am, err));
    write_pod_vec(out_dir / ("dense_linear_" + std::to_string(L) + ".bin"), lv);
    write_pod_vec(out_dir / ("dense_linear_" + std::to_string(L) + "_argmax.bin"), am);
  }
  {
    eng.reset_all_slots();
    assert(eng.prefill_slot(0, prompt, t, &l, err));
    std::vector<int32_t> arg4;
    std::vector<float> l4;
    assert(eng.decode_slots_batch(kDecodeSlots, kDecodeTokens, arg4, &l4, err));
    write_pod_vec(out_dir / "dense_decode_batch.bin", l4);
  }
  {
    TempDirGuard ss_dir("muse_sl_solospec");
    build_solospec_adapter_dir(ss_dir.dir, arch);
    assert(eng.load_solospec_adapter(ss_dir.dir, err));
    eng.reset_all_slots();
    assert(eng.prefill_slot(0, prompt, t, &l, err));
    solospec::SoloSpecCarryState carry{};
    carry.block_size = 4; carry.carry_top_k = 4; carry.valid_len = 0;
    for (int32_t anchor_tok : {17, 18}) {
      std::vector<float> d_full, h_full;
      assert(eng.forward_solospec_draft(0, anchor_tok, 0, &carry, d_full, &h_full, err));
      write_pod_vec(out_dir / ("dense_solo_draft_" + std::to_string(anchor_tok) + ".bin"), d_full);
      write_pod_vec(out_dir / ("dense_solo_hidden_" + std::to_string(anchor_tok) + ".bin"), h_full);
    }
    for (int rep = 0; rep < 2; ++rep) {
      const auto plan = make_test_tree_plan(eng.slot_pos(0), (rep == 0) ? 511 : 333);
      std::vector<float> tv;
      assert(eng.forward_tree_verify(0, plan, tv, err));
      write_pod_vec(out_dir / ("dense_adapter_tree_verify_" + std::to_string(rep) + ".bin"), tv);
      const auto vc = make_test_carry_spec(plan);
      std::vector<float> tvc;
      assert(eng.forward_tree_verify_with_carry(0, plan, vc, tvc, err));
      write_pod_vec(out_dir / ("dense_adapter_carry_" + std::to_string(rep) + ".bin"), tvc);
    }
  }
}

void run_shortlist_child(const std::filesystem::path& out_dir, const char* metal_dir) {
  const MuseGlimmerArchConfig arch = make_test_arch();
  DetRng rng(0xD35E7ULL);
  std::vector<StTensor> ts;
  const auto blob = make_test_blob(arch, rng, ts);
  std::string err;
  MuseGlimmerEngine eng;
  assert(eng.init(make_test_opts(MuseLmHeadShortlistMode::Auto, 64, 0.0f, true, metal_dir), err));
  assert(eng.load_from_memory(blob, arch, err));
  assert(eng.lm_head_shortlist_active());
  assert(eng.lm_head_shortlist_bytes() > 0u);
  const std::vector<float> dense_prefill_prompt = read_pod_vec<float>(out_dir / "dense_prefill_prompt.bin");
  const std::vector<float> dense_prefill_one = read_pod_vec<float>(out_dir / "dense_prefill_one.bin");
  const std::vector<float> dense_tree_verify = read_pod_vec<float>(out_dir / "dense_tree_verify.bin");
  const std::vector<float> dense_tree_verify_333 = read_pod_vec<float>(out_dir / "dense_tree_verify_333.bin");
  const std::vector<float> dense_decode_batch = read_pod_vec<float>(out_dir / "dense_decode_batch.bin");
  const std::vector<int32_t> dense_t_prefill_prompt = read_pod_vec<int32_t>(out_dir / "dense_t_prefill_prompt.bin");
  const auto& prompt = kPrompt;
  const int32_t one[1] = {5};
  int32_t t = -1;
  std::vector<float> l;
  // Shortlist prefill: dense vs shortlist, exact count == 64.
  assert(eng.prefill_slot(0, prompt, t, &l, err));
  assert(t == dense_t_prefill_prompt[0]);
  int32_t n_exact_cnt = 0;
  for (int32_t r = 0; r < arch.vocab_size; ++r) {
    if (l[r] != kLmHeadShortlistSentinel) {
      assert(std::fabs(l[r] - dense_prefill_prompt[static_cast<size_t>(r)]) < 1e-4f);
      ++n_exact_cnt;
    }
  }
  assert(n_exact_cnt == 64);
  // ScopedExact returns full exact logits on shortlist-enabled engine.
  eng.reset_slot(0);
  int32_t t_exact = -1;
  std::vector<float> l_exact;
  {
    MuseGlimmerEngine::ScopedExactLmHead guard(eng);
    assert(eng.prefill_slot(0, prompt, t_exact, &l_exact, err));
  }
  assert(t_exact == dense_t_prefill_prompt[0]);
  for (int32_t r = 0; r < arch.vocab_size; ++r)
    assert(std::fabs(l_exact[static_cast<size_t>(r)] - dense_prefill_prompt[static_cast<size_t>(r)]) < 1e-5f);
  // Decode M=1 graph record + replay.
  assert(eng.slot_pos(0) == static_cast<int32_t>(std::size(kPrompt)));
  assert(eng.prefill_slot(0, one, t, &l, err));
  for (int32_t r = 0; r < arch.vocab_size; ++r) {
    if (l[r] != kLmHeadShortlistSentinel)
      assert(std::fabs(l[r] - dense_prefill_one[static_cast<size_t>(r)]) < 1e-4f);
  }
  // Tree verify with forced IDs, and replay with new ID 333.
  auto make_plan = [&](int32_t last) { return make_test_tree_plan(eng.slot_pos(0), last); };
  {
    const auto plan = make_plan(511);
    std::vector<float> tv_sl;
    assert(eng.forward_tree_verify(0, plan, tv_sl, err));
    for (int32_t m = 0; m < plan.n_nodes; ++m) {
      const size_t base = static_cast<size_t>(m) * arch.vocab_size;
      for (int32_t j = 0; j < plan.n_nodes; ++j) {
        const int32_t fid = plan.token_ids[static_cast<size_t>(j)];
        assert(tv_sl[base + fid] != kLmHeadShortlistSentinel);
        assert(std::fabs(tv_sl[base + fid] - dense_tree_verify[base + fid]) < 2e-2f);
      }
    }
  }
  {
    const auto plan = make_plan(333);
    std::vector<float> tv_sl;
    assert(eng.forward_tree_verify(0, plan, tv_sl, err));
    for (int32_t m = 0; m < plan.n_nodes; ++m) {
      const size_t base = static_cast<size_t>(m) * arch.vocab_size;
      assert(tv_sl[base + 333] != kLmHeadShortlistSentinel);
      assert(std::fabs(tv_sl[base + 333] - dense_tree_verify_333[base + 333]) < 2e-2f);
    }
  }
  // Compact sparse prefill + ScopedExact sparse fallback.
  MuseGlimmerEngine::SparseLogitsBatch sp{};
  bool used_sp = false;
  std::vector<float> fb_sp;
  int32_t t_sp = -1;
  eng.reset_all_slots();
  assert(eng.prefill_slot_sparse(0, prompt, t_sp, sp, &fb_sp, used_sp, err));
  assert(used_sp && sp.valid() && sp.n_rows == 1);
  assert(t_sp == dense_t_prefill_prompt[0]);
  {
    const auto rw = sp.row(0);
    assert(rw.count == 64);
    for (int32_t i = 0; i < rw.count; ++i)
      assert(std::fabs(rw.logits[i] - dense_prefill_prompt[rw.ids[i]]) < 1e-4f);
  }
  // Batched B=4 sparse decode (replay-safe).
  std::vector<int32_t> arg4_sp;
  assert(eng.decode_slots_batch_sparse(kDecodeSlots, kDecodeTokens, arg4_sp, sp, &fb_sp, used_sp, err));
  assert(used_sp && sp.valid() && sp.n_rows == 4);
  for (int32_t b = 0; b < 4; ++b) {
    const auto rw = sp.row(b);
    assert(rw.count == 64);
    const size_t base = static_cast<size_t>(b) * arch.vocab_size;
    for (int32_t i = 0; i < rw.count; ++i)
      assert(std::fabs(rw.logits[i] - dense_decode_batch[base + rw.ids[i]]) < 2e-2f);
  }
  // ScopedExact forces clean full fallback on sparse API.
  {
    MuseGlimmerEngine::ScopedExactLmHead guard(eng);
    assert(eng.decode_slots_batch_sparse(kDecodeSlots, kDecodeTokens, arg4_sp, sp, &fb_sp, used_sp, err));
    assert(!used_sp && fb_sp.size() == 4u * static_cast<size_t>(arch.vocab_size));
  }
  // Fused sparse verify: unfused vs fused, then 20-step latency sweep.
  if (eng.gpu_fused_verify_available()) {
    eng.reset_all_slots();
    assert(eng.prefill_slot(0, prompt, t, nullptr, err));
    assert(eng.prefill_slot(1, prompt, t, nullptr, err));
    solospec::VellumTreePlan fplan{};
    fplan.base_pos = static_cast<int32_t>(std::size(prompt));
    fplan.n_nodes = 4;
    fplan.token_ids[0] = 9; fplan.token_ids[1] = 111; fplan.token_ids[2] = 222; fplan.token_ids[3] = 511;
    fplan.parent_idx[0] = -1; fplan.parent_idx[1] = 0; fplan.parent_idx[2] = 0; fplan.parent_idx[3] = 1;
    assert(fplan.rebuild_metadata() && fplan.validate());
    for (int32_t i = 0; i < fplan.n_nodes; ++i)
      fplan.logical_pos[static_cast<size_t>(i)] = fplan.base_pos + fplan.depth[static_cast<size_t>(i)];
    auto run_unfused = [&](int32_t sid, const solospec::VellumTreePlan& vp,
                           std::vector<int32_t>& path, std::vector<int32_t>& toks) {
      MuseGlimmerEngine::TreeVerifyCarrySpec empty_c{};
      MuseGlimmerEngine::SparseLogitsBatch sb;
      std::vector<float> fb;
      bool usp = false;
      assert(eng.forward_tree_verify_with_carry_sparse(sid, vp, empty_c, sb, &fb, usp, err));
      assert(usp && sb.valid());
      path = {0};
      toks.clear();
      int32_t cur = 0;
      while (true) {
        const auto rw = sb.row(cur);
        int32_t best = 0; bool have = false; float max_l = -1e30f;
        for (int32_t i = 0; i < rw.count; ++i) {
          if (std::isfinite(rw.logits[i]) && (!have || rw.logits[i] > max_l || (rw.logits[i] == max_l && rw.ids[i] < best))) {
            max_l = rw.logits[i]; best = rw.ids[i]; have = true;
          }
        }
        toks.push_back(best);
        if (best == arch.eos_token_id || best == arch.eot_token_id) break;
        const int32_t ch = vp.find_child_by_token(cur, best);
        if (ch >= 0) { path.push_back(ch); cur = ch; } else break;
      }
      assert(eng.compact_tree_kv(sid, vp, path, err));
    };
    MuseGlimmerEngine::SparseVerifySampling svs{};
    svs.eos_token_id = arch.eos_token_id;
    svs.eot_token_id = arch.eot_token_id;
    svs.greedy = true;
    svs.max_accept = 16;
    std::vector<int32_t> ref_path, ref_toks;
    MuseGlimmerEngine::SparseVerifySummary sum{};
    run_unfused(0, fplan, ref_path, ref_toks);
    assert(eng.forward_tree_verify_and_compact_sparse(1, fplan, svs, sum, err));
    assert(eng.slot_pos(0) == eng.slot_pos(1));
    assert(static_cast<size_t>(sum.keep_count) == ref_path.size());
    assert(static_cast<size_t>(sum.n_sampled) == ref_toks.size());
    for (size_t i = 0; i < ref_path.size(); ++i) assert(sum.accepted_path[i] == ref_path[i]);
    for (size_t i = 0; i < ref_toks.size(); ++i) assert(sum.emitted_tokens[i] == ref_toks[i]);
    const int32_t next_tok[1] = {17};
    int32_t ta = -1, tb = -1;
    std::vector<float> la, lb;
    assert(eng.prefill_slot(0, next_tok, ta, &la, err));
    assert(eng.prefill_slot(1, next_tok, tb, &lb, err));
    assert(ta == tb);
    float post_md = 0.0f;
    for (size_t i = 0; i < la.size(); ++i) post_md = std::max(post_md, std::fabs(la[i] - lb[i]));
    assert(post_md <= 1e-5f);
    double unf_ms = 0.0, fus_ms = 0.0;
    for (int it = -3; it < 20; ++it) {
      eng.reset_slot(0);
      eng.reset_slot(1);
      int32_t tf0 = -1, tf1 = -1;
      assert(eng.prefill_slot(0, prompt, tf0, nullptr, err));
      assert(eng.prefill_slot(1, prompt, tf1, nullptr, err));
      const auto a0 = std::chrono::steady_clock::now();
      run_unfused(0, fplan, ref_path, ref_toks);
      const auto a1 = std::chrono::steady_clock::now();
      assert(eng.forward_tree_verify_and_compact_sparse(1, fplan, svs, sum, err));
      const auto a2 = std::chrono::steady_clock::now();
      if (it >= 0) {
        unf_ms += std::chrono::duration<double, std::milli>(a1 - a0).count();
        fus_ms += std::chrono::duration<double, std::milli>(a2 - a1).count();
      }
    }
    std::printf("[PASS] gpu_fused_sparse_verify_and_compact (post_md=%.2e, keep=%d, unfused=%.3fms, fused=%.3fms, saved=%.3fms/step)\n",
                post_md, sum.keep_count, unf_ms / 20.0, fus_ms / 20.0, (unf_ms - fus_ms) / 20.0);
  }
  // SoloSpec draft + tree verify + tree verify with carry sparse parity.
  {
    TempDirGuard ss_dir("muse_sl_solospec");
    build_solospec_adapter_dir(ss_dir.dir, arch);
    assert(eng.load_solospec_adapter(ss_dir.dir, err));
    eng.reset_all_slots();
    assert(eng.prefill_slot(0, prompt, t, &l, err));
    solospec::SoloSpecCarryState carry{};
    carry.block_size = 4;
    carry.carry_top_k = 4;
    carry.valid_len = 0;
    for (int rep = 0; rep < 2; ++rep) {
      std::vector<float> d_fb, h_sp;
      assert(eng.forward_solospec_draft_sparse(0, 17 + rep, 0, &carry, sp, &d_fb, &h_sp, used_sp, err));
      assert(used_sp && sp.valid() && sp.n_rows == 4);
      assert(d_fb.empty());
      const std::vector<float> dense_solo_draft =
          read_pod_vec<float>(out_dir / ("dense_solo_draft_" + std::to_string(17 + rep) + ".bin"));
      const std::vector<float> dense_solo_hidden =
          read_pod_vec<float>(out_dir / ("dense_solo_hidden_" + std::to_string(17 + rep) + ".bin"));
      assert_sparse_matches_dense(sp, dense_solo_draft, 4, arch.vocab_size, 64, 2e-2f, true);
      assert(h_sp.size() == dense_solo_hidden.size());
      for (size_t i = 0; i < dense_solo_hidden.size(); ++i)
        assert(std::fabs(h_sp[i] - dense_solo_hidden[i]) < 2e-2f);
    }
    solospec::VellumTreePlan plan{};
    MuseGlimmerEngine::TreeVerifyCarrySpec vc{};
    for (int rep = 0; rep < 2; ++rep) {
      plan = make_plan((rep == 0) ? 511 : 333);
      const std::vector<int32_t> must_ids = {
          plan.token_ids[0], plan.token_ids[1], plan.token_ids[2], plan.token_ids[3]};
      std::vector<float> tv_fb;
      assert(eng.forward_tree_verify_sparse(0, plan, sp, &tv_fb, used_sp, err));
      assert(used_sp && sp.valid() && sp.n_rows == 4);
      assert(tv_fb.empty());
      const std::vector<float> dense_adapter_tv =
          read_pod_vec<float>(out_dir / ("dense_adapter_tree_verify_" + std::to_string(rep) + ".bin"));
      assert_sparse_matches_dense(sp, dense_adapter_tv, 4, arch.vocab_size, 64, 2e-2f, true, &must_ids);
    }
    for (int rep = 0; rep < 2; ++rep) {
      plan = make_plan((rep == 0) ? 511 : 333);
      vc = make_test_carry_spec(plan);
      std::vector<float> tvc_fb;
      assert(eng.forward_tree_verify_with_carry_sparse(0, plan, vc, sp, &tvc_fb, used_sp, err));
      assert(used_sp && sp.valid() && sp.n_rows == 8);
      assert(tvc_fb.empty());
      const std::vector<float> dense_adapter_carry =
          read_pod_vec<float>(out_dir / ("dense_adapter_carry_" + std::to_string(rep) + ".bin"));
      assert_sparse_matches_dense(sp, dense_adapter_carry, 8, arch.vocab_size, 64, 2e-2f, true);
    }
    {
      MuseGlimmerEngine::ScopedExactLmHead guard(eng);
      std::vector<float> d_fb, tvc_exact_fb;
      assert(eng.forward_solospec_draft_sparse(0, 19, 0, &carry, sp, &d_fb, nullptr, used_sp, err));
      assert(!used_sp && d_fb.size() == 4u * static_cast<size_t>(arch.vocab_size));
      assert(eng.forward_tree_verify_with_carry_sparse(0, plan, vc, sp, &tvc_exact_fb, used_sp, err));
      assert(!used_sp && tvc_exact_fb.size() == 8u * static_cast<size_t>(arch.vocab_size));
    }
  }
  // Linear verify sparse: L=16, 48, 64, 96, 128 (all <= min(max_batch=160, 256) sparse shortlist cap!).
  assert(eng.max_logit_rows() == 128);
  assert(eng.lm_head_shortlist_max_sparse_rows() == 160);
  for (int32_t L : {16, 48, 64, 96, 128}) {
    eng.reset_all_slots();
    assert(eng.prefill_slot(0, prompt, t, &l, err));
    const auto lin = linear_tokens(L, arch.vocab_size);
    const std::vector<float> lv_full = read_pod_vec<float>(out_dir / ("dense_linear_" + std::to_string(L) + ".bin"));
    const std::vector<int32_t> am_full = read_pod_vec<int32_t>(out_dir / ("dense_linear_" + std::to_string(L) + "_argmax.bin"));
    std::vector<float> lv_fb;
    std::vector<int32_t> am_sl, am_greedy;
    assert(eng.forward_linear_verify_sparse(0, lin, sp, &lv_fb, &am_sl, used_sp, err));
    if (L <= eng.lm_head_shortlist_max_sparse_rows()) {
      assert(used_sp && sp.valid() && sp.n_rows == L);
      assert(lv_fb.empty());
      assert_sparse_matches_dense(sp, lv_full, L, arch.vocab_size, 64, 2e-2f, true);
    } else {
      assert(!used_sp && lv_fb.size() == static_cast<size_t>(L) * static_cast<size_t>(arch.vocab_size));
      for (size_t i = 0; i < lv_full.size(); ++i) assert(std::fabs(lv_fb[i] - lv_full[i]) < 2e-2f);
    }
    for (int32_t m = 0; m < L; ++m) {
      if (am_sl[static_cast<size_t>(m)] != am_full[static_cast<size_t>(m)]) {
        const size_t base = static_cast<size_t>(m) * static_cast<size_t>(arch.vocab_size);
        assert(std::fabs(lv_full[base + am_sl[static_cast<size_t>(m)]] - lv_full[base + am_full[static_cast<size_t>(m)]]) <= 2e-2f);
      }
    }
    assert(eng.forward_linear_verify_sparse(0, lin, sp, nullptr, &am_greedy, used_sp, err));
    assert(am_greedy == am_sl);
    const int32_t base_pos = eng.slot_pos(0);
    const int32_t keep = std::min(L, 37);
    assert(eng.commit_linear_verify(0, base_pos, L, std::span<const int32_t>(lin.data(), static_cast<size_t>(keep)), err));
    assert(eng.slot_pos(0) == base_pos + keep);
  }
}

void run_margin_child(const std::filesystem::path& out_dir, const char* metal_dir) {
  const MuseGlimmerArchConfig arch = make_test_arch();
  DetRng rng(0xD35E7ULL);
  std::vector<StTensor> ts;
  const auto blob = make_test_blob(arch, rng, ts);
  std::string err;
  MuseGlimmerEngine eng;
  assert(eng.init(make_test_opts(MuseLmHeadShortlistMode::Auto, 64, 1e6f, true, metal_dir), err));
  assert(eng.load_from_memory(blob, arch, err));
  assert(eng.lm_head_shortlist_active());
  const auto& prompt = kPrompt;
  const std::vector<float> dense_prefill_prompt = read_pod_vec<float>(out_dir / "dense_prefill_prompt.bin");
  const std::vector<int32_t> dense_t_prefill_prompt = read_pod_vec<int32_t>(out_dir / "dense_t_prefill_prompt.bin");
  int32_t t_mg = -1;
  std::vector<float> l_mg;
  assert(eng.prefill_slot(0, prompt, t_mg, &l_mg, err));
  assert(eng.last_lm_head_fell_back());
  assert(t_mg == dense_t_prefill_prompt[0]);
  for (int32_t r = 0; r < arch.vocab_size; ++r)
    assert(std::fabs(l_mg[static_cast<size_t>(r)] - dense_prefill_prompt[static_cast<size_t>(r)]) < 1e-4f);
  write_pod_vec(out_dir / "margin_prefill_prompt.bin", l_mg);
}

void test_metal_engine_integration(const char* metal_dir) {
  TempDirGuard workspace("muse_sl_case");
  const auto& out_dir = workspace.dir;
  run_isolated([&]() { run_dense_child(out_dir, metal_dir); });
  run_isolated([&]() { run_shortlist_child(out_dir, metal_dir); });
  run_isolated([&]() { run_margin_child(out_dir, metal_dir); });
  assert(std::filesystem::exists(out_dir / "dense_prefill_prompt.bin"));
  assert(std::filesystem::exists(out_dir / "margin_prefill_prompt.bin"));
  std::printf("[PASS] test_metal_engine_integration (Auto, ScopedExact, TreeVerify force_ids replay, margin fallback, Sparse top-K, SoloSpec draft/verify/carry sparse, LinearVerify 16..128)\n");
}

#endif

#if defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL
void test_metal_parity_and_bench(const char* metal_dir, int32_t V, int32_t D, int32_t k1, int32_t k2) {
  using namespace catalyst_metal;
  MetalDevice dev;
  std::string err;
  assert(dev.init(0, err));
  MetalModule mod;
  assert(mod.load_default_directory(dev, err, metal_dir ? metal_dir : ""));

  const MetalKernelInfo* k_fill = nullptr;
  const MetalKernelInfo* k_1b = nullptr;
  const MetalKernelInfo* k_2bg = nullptr;
  const MetalKernelInfo* k_2bb = nullptr;
  const MetalKernelInfo* k_2bb32 = nullptr;
  const MetalKernelInfo* k_topk = nullptr;
  const MetalKernelInfo* k_q8g = nullptr;
  const MetalKernelInfo* k_q8m1 = nullptr;
  const MetalKernelInfo* k_q8w16 = nullptr;
  const MetalKernelInfo* k_sc = nullptr;
  assert(mod.resolve("k_muse_fill_f32", k_fill, err));
  assert(mod.resolve("k_muse_lm_head_1b_score", k_1b, err));
  assert(mod.resolve("k_muse_lm_head_2b_score_gather", k_2bg, err));
  assert(mod.resolve("k_muse_lm_head_2b_score_batch", k_2bb, err));
  assert(mod.resolve("k_muse_lm_head_2b_score_batch_m32", k_2bb32, err));
  assert(mod.resolve("k_muse_lm_head_topk_radix", k_topk, err));
  assert(mod.resolve("k_muse_q8_0_gemv_gather", k_q8g, err));
  assert(mod.resolve("k_muse_q8_0_gemv_m1", k_q8m1, err));
  assert(mod.resolve("k_muse_q8_0_wmma16", k_q8w16, err));
  assert(mod.resolve("k_muse_logit_softcap", k_sc, err));

  const int32_t nblk = D / 32;
  const int32_t d_stride = static_cast<int32_t>(align_up(static_cast<size_t>(nblk), 16u));
  const BitPlaneLayout L = compute_bitplane_layout(V, D);
  const int32_t id_stride = k2 + kLmHeadMaxForceIds;
  const int32_t max_m = 32;

  MetalUmaAlloc w_qs_b{}, w_d_b{}, bp_b{}, x_qs_b{}, x_qd_b{}, x_f16_b{};
  MetalUmaAlloc scores_b{}, scores_k1_b{}, cand1_b{}, out_ids_b{}, out_cnt_b{}, out_mg_b{};
  MetalUmaAlloc force_b{}, logits_sl_b{}, logits_full_b{};
  assert(dev.alloc_shared(static_cast<size_t>(V) * D, w_qs_b, err));
  assert(dev.alloc_shared(static_cast<size_t>(V) * d_stride * sizeof(uint16_t), w_d_b, err));
  assert(dev.alloc_shared(L.total_bytes, bp_b, err));
  assert(dev.alloc_shared(static_cast<size_t>(max_m) * D, x_qs_b, err));
  assert(dev.alloc_shared(static_cast<size_t>(max_m) * nblk * sizeof(float), x_qd_b, err));
  assert(dev.alloc_shared(static_cast<size_t>(max_m) * D * sizeof(uint16_t), x_f16_b, err));
  assert(dev.alloc_shared(static_cast<size_t>(max_m) * V * sizeof(float), scores_b, err));
  assert(dev.alloc_shared(static_cast<size_t>(k1) * sizeof(float), scores_k1_b, err));
  assert(dev.alloc_shared(static_cast<size_t>(k1) * sizeof(int32_t), cand1_b, err));
  assert(dev.alloc_shared(static_cast<size_t>(max_m) * id_stride * sizeof(int32_t), out_ids_b, err));
  assert(dev.alloc_shared(static_cast<size_t>(max_m) * sizeof(int32_t), out_cnt_b, err));
  assert(dev.alloc_shared(static_cast<size_t>(max_m) * sizeof(float), out_mg_b, err));
  assert(dev.alloc_shared(kLmHeadMaxForceIds * sizeof(int32_t), force_b, err));
  assert(dev.alloc_shared(static_cast<size_t>(max_m) * V * sizeof(float), logits_sl_b, err));
  assert(dev.alloc_shared(static_cast<size_t>(max_m) * V * sizeof(float), logits_full_b, err));

  // Populate unit-sphere weights directly in shared UMA buffers.
  std::vector<int8_t> tmp_qs;
  std::vector<uint16_t> tmp_d;
  build_unit_sphere_q8_parallel(V, D, d_stride, 0x51515151ULL, tmp_qs, tmp_d);
  std::memcpy(w_qs_b.host_ptr, tmp_qs.data(), tmp_qs.size());
  std::memcpy(w_d_b.host_ptr, tmp_d.data(), tmp_d.size() * sizeof(uint16_t));
  pack_bitplanes_from_q8_soa(tmp_qs.data(), tmp_d.data(), V, D, d_stride, bp_b.host_bytes());

  DetRng rng(0x77771234ULL);
  std::vector<float> x_all(static_cast<size_t>(max_m) * D);
  for (int32_t m = 0; m < max_m; ++m) {
    std::vector<float> xm;
    make_planted_hidden_state(tmp_qs.data(), tmp_d.data(), V, D, d_stride, rng, xm);
    std::memcpy(x_all.data() + static_cast<size_t>(m) * D, xm.data(), static_cast<size_t>(D) * sizeof(float));
    quant_x_q8_1_host(xm.data(), D,
                      static_cast<int8_t*>(x_qs_b.host_ptr) + static_cast<size_t>(m) * D,
                      static_cast<float*>(x_qd_b.host_ptr) + static_cast<size_t>(m) * nblk);
    uint16_t* xf = static_cast<uint16_t*>(x_f16_b.host_ptr) + static_cast<size_t>(m) * D;
    for (int32_t c = 0; c < D; ++c) xf[c] = f32_to_f16(xm[static_cast<size_t>(c)]);
  }
  const int32_t force_host[4] = {0, 17, V / 2, V - 1};
  std::memcpy(force_b.host_ptr, force_host, sizeof(force_host));

  const uint64_t p0_va = bp_b.gpu_addr + L.plane0_off;
  const uint64_t p1_va = bp_b.gpu_addr + L.plane1_off;
  const uint64_t rs_va = bp_b.gpu_addr + L.row_scale_off;
  const float out_mult = 0.5f, softcap = 30.0f;

  // 1. Exact Metal vs Host parity on 1b scores, 2b scores, topk, and Q8_0 logits (M=1).
  auto run_full = [&](int32_t M) {
    MetalBurstBuilder mb(dev);
    assert(mb.begin(err));
    MetalArgPacker p;
    if (M == 1) {
      p.pack_all(w_qs_b.gpu_addr, w_d_b.gpu_addr, d_stride, 0ull,
                 x_qs_b.gpu_addr, x_qd_b.gpu_addr, logits_full_b.gpu_addr, V, D, 0);
      assert(mb.push(*k_q8m1, static_cast<uint32_t>((V + 15) / 16), 1, 1, 128, 1, 1, p.data(), p.size(), true, err));
    } else {
      p.pack_all(w_qs_b.gpu_addr, w_d_b.gpu_addr, d_stride,
                 x_f16_b.gpu_addr, logits_full_b.gpu_addr, M, V, D, 0);
      assert(mb.push(*k_q8w16, static_cast<uint32_t>((V + 63) / 64), 1, 1, 128, 1, 1, p.data(), p.size(), true, err));
    }
    p.pack_all(logits_full_b.gpu_addr, M, V, out_mult, softcap);
    assert(mb.push(*k_sc, static_cast<uint32_t>((V + 255) / 256), static_cast<uint32_t>(M), 1, 256, 1, 1,
                   p.data(), p.size(), true, err));
    assert(mb.submit_and_wait(err));
  };

  auto run_shortlist = [&](int32_t M, bool use_1b2b, bool with_force) {
    MetalBurstBuilder mb(dev);
    assert(mb.begin(err));
    MetalArgPacker p;
    const int32_t total = M * V;
    p.pack_all(logits_sl_b.gpu_addr, total, kLmHeadShortlistSentinel);
    assert(mb.push(*k_fill, static_cast<uint32_t>((total + 1023) / 1024), 1, 1, 256, 1, 1,
                   p.data(), p.size(), true, err));
    const uint64_t f_va = with_force ? force_b.gpu_addr : 0ull;
    const int32_t f_n = with_force ? 4 : 0;
    if (use_1b2b && M == 1) {
      p.pack_all(p0_va, rs_va, nblk, x_f16_b.gpu_addr, scores_b.gpu_addr, V);
      assert(mb.push(*k_1b, static_cast<uint32_t>((V + 15) / 16), 1, 1, 128, 1, 1, p.data(), p.size(), true, err));
      p.pack_all(scores_b.gpu_addr, 0ull, 0ull, 0ull, 0, cand1_b.gpu_addr, 0ull, 0ull, 1, V, k1, k1, V);
      assert(mb.push(*k_topk, 1, 1, 1, 256, 1, 1, p.data(), p.size(), true, err));
      p.pack_all(p0_va, p1_va, rs_va, nblk, cand1_b.gpu_addr, x_f16_b.gpu_addr, scores_k1_b.gpu_addr, k1);
      assert(mb.push(*k_2bg, static_cast<uint32_t>((k1 + 3) / 4), 1, 1, 128, 1, 1, p.data(), p.size(), true, err));
      p.pack_all(scores_k1_b.gpu_addr, cand1_b.gpu_addr, f_va, 0ull, f_n,
                 out_ids_b.gpu_addr, out_cnt_b.gpu_addr, out_mg_b.gpu_addr, 1, k1, k2, id_stride, V);
      assert(mb.push(*k_topk, 1, 1, 1, 256, 1, 1, p.data(), p.size(), true, err));
    } else {
      p.pack_all(p0_va, p1_va, rs_va, nblk, x_f16_b.gpu_addr, scores_b.gpu_addr, M, V);
      assert(mb.push(*k_2bb, static_cast<uint32_t>((V + 63) / 64), 1, 1, 128, 1, 1, p.data(), p.size(), true, err));
      p.pack_all(scores_b.gpu_addr, 0ull, f_va, 0ull, f_n,
                 out_ids_b.gpu_addr, out_cnt_b.gpu_addr, out_mg_b.gpu_addr, M, V, k2, id_stride, V);
      assert(mb.push(*k_topk, static_cast<uint32_t>(M), 1, 1, 256, 1, 1, p.data(), p.size(), true, err));
    }
    p.pack_all(w_qs_b.gpu_addr, w_d_b.gpu_addr, d_stride, out_ids_b.gpu_addr, out_cnt_b.gpu_addr,
               id_stride, x_qs_b.gpu_addr, x_qd_b.gpu_addr, logits_sl_b.gpu_addr, 0ull,
               M, V, D, 1, out_mult, softcap);
    assert(mb.push(*k_q8g, static_cast<uint32_t>((id_stride + 3) / 4), static_cast<uint32_t>(M), 1,
                   128, 1, 1, p.data(), p.size(), true, err));
    assert(mb.submit_and_wait(err));
  };

  auto run_shortlist_sparse = [&](int32_t M, bool use_1b2b) {
    MetalBurstBuilder mb(dev);
    assert(mb.begin(err));
    MetalArgPacker p;
    if (use_1b2b && M == 1) {
      p.pack_all(p0_va, rs_va, nblk, x_f16_b.gpu_addr, scores_b.gpu_addr, V);
      assert(mb.push(*k_1b, static_cast<uint32_t>((V + 15) / 16), 1, 1, 128, 1, 1, p.data(), p.size(), true, err));
      p.pack_all(scores_b.gpu_addr, 0ull, 0ull, 0ull, 0, cand1_b.gpu_addr, 0ull, 0ull, 1, V, k1, k1, V);
      assert(mb.push(*k_topk, 1, 1, 1, 256, 1, 1, p.data(), p.size(), true, err));
      p.pack_all(p0_va, p1_va, rs_va, nblk, cand1_b.gpu_addr, x_f16_b.gpu_addr, scores_k1_b.gpu_addr, k1);
      assert(mb.push(*k_2bg, static_cast<uint32_t>((k1 + 3) / 4), 1, 1, 128, 1, 1, p.data(), p.size(), true, err));
      p.pack_all(scores_k1_b.gpu_addr, cand1_b.gpu_addr, 0ull, 0ull, 0,
                 out_ids_b.gpu_addr, out_cnt_b.gpu_addr, out_mg_b.gpu_addr, 1, k1, k2, id_stride, V);
      assert(mb.push(*k_topk, 1, 1, 1, 256, 1, 1, p.data(), p.size(), true, err));
    } else {
      p.pack_all(p0_va, p1_va, rs_va, nblk, x_f16_b.gpu_addr, scores_b.gpu_addr, M, V);
      assert(mb.push(*k_2bb, static_cast<uint32_t>((V + 63) / 64), 1, 1, 128, 1, 1, p.data(), p.size(), true, err));
      p.pack_all(scores_b.gpu_addr, 0ull, 0ull, 0ull, 0,
                 out_ids_b.gpu_addr, out_cnt_b.gpu_addr, out_mg_b.gpu_addr, M, V, k2, id_stride, V);
      assert(mb.push(*k_topk, static_cast<uint32_t>(M), 1, 1, 256, 1, 1, p.data(), p.size(), true, err));
    }
    p.pack_all(w_qs_b.gpu_addr, w_d_b.gpu_addr, d_stride, out_ids_b.gpu_addr, out_cnt_b.gpu_addr,
               id_stride, x_qs_b.gpu_addr, x_qd_b.gpu_addr, 0ull, logits_sl_b.gpu_addr,
               M, V, D, 1, out_mult, softcap);
    assert(mb.push(*k_q8g, static_cast<uint32_t>((id_stride + 3) / 4), static_cast<uint32_t>(M), 1,
                   128, 1, 1, p.data(), p.size(), true, err));
    assert(mb.submit_and_wait(err));
  };

  // Parity check for M=1 (1b2b), plus Metal 1b scores vs Host 1b scores.
  run_full(1);
  run_shortlist(1, true, true);
  {
    const float* m_s1 = static_cast<const float*>(scores_b.host_ptr);
    const uint16_t* xf0 = static_cast<const uint16_t*>(x_f16_b.host_ptr);
    const uint32_t* p0 = reinterpret_cast<const uint32_t*>(bp_b.host_bytes() + L.plane0_off);
    const uint16_t* rs = reinterpret_cast<const uint16_t*>(bp_b.host_bytes() + L.row_scale_off);
    float max_s1_err = 0.0f;
    for (int32_t r = 0; r < V; r += std::max(1, V / 1024)) {
      float acc = 0.0f;
      const uint32_t* pr = p0 + static_cast<size_t>(r) * nblk;
      for (int32_t b = 0; b < nblk; ++b) {
        const uint32_t sw = pr[b];
        for (int32_t i = 0; i < 32; ++i) {
          const float sgn = ((sw >> static_cast<uint32_t>(i)) & 1u) ? 1.0f : -1.0f;
          acc += sgn * f16_to_f32(xf0[b * 32 + i]);
        }
      }
      const float hs = acc * f16_to_f32(rs[r]) * kLmHead1bOptScale;
      max_s1_err = std::max(max_s1_err, std::fabs(hs - m_s1[r]));
    }
    if (!(max_s1_err < 1e-4f)) std::printf("DEBUG max_s1_err=%.6f\n", max_s1_err);
    assert(max_s1_err < 1e-4f);

    const float* lf = static_cast<const float*>(logits_full_b.host_ptr);
    const float* ls = static_cast<const float*>(logits_sl_b.host_ptr);
    float max_l_err = 0.0f;
    int32_t n_filled = 0;
    for (int32_t r = 0; r < V; ++r) {
      if (ls[r] != kLmHeadShortlistSentinel) {
        max_l_err = std::max(max_l_err, std::fabs(ls[r] - lf[r]));
        ++n_filled;
      }
    }
    for (int32_t fid : force_host) assert(ls[fid] != kLmHeadShortlistSentinel);
    assert(n_filled >= k2 && n_filled <= k2 + 4);
    assert(max_l_err < 1e-4f);

    std::vector<std::pair<float, int32_t>> top64;
    top64.reserve(static_cast<size_t>(V));
    for (int32_t r = 0; r < V; ++r) top64.emplace_back(lf[r], r);
    std::partial_sort(top64.begin(), top64.begin() + 64, top64.end(),
                      [](const auto& a, const auto& b) { return a.first > b.first; });
    assert(ls[top64[0].second] == lf[top64[0].second] || std::fabs(ls[top64[0].second] - lf[top64[0].second]) < 1e-4f);
    int32_t hits64 = 0;
    for (int32_t i = 0; i < 64; ++i) {
      if (ls[top64[static_cast<size_t>(i)].second] != kLmHeadShortlistSentinel) ++hits64;
    }
    std::printf("[PASS] metal_parity_m1 [V=%d,D=%d]: max_1b_err=%.2e max_q8_err=%.2e filled=%d top64=%d/64\n",
                V, D, max_s1_err, max_l_err, n_filled, hits64);
    assert(hits64 >= 56);
  }

  // Per-kernel Metal breakdown on M=1 and M=16 (median of runs to remove DVFS jitter).
  auto time_kernel = [&](const char* label, int32_t iters_k, auto&& fn) {
    fn(); fn(); fn();
    std::vector<double> samples;
    samples.reserve(static_cast<size_t>(iters_k));
    for (int32_t i = 0; i < iters_k; ++i) {
      const auto t0 = std::chrono::steady_clock::now();
      fn();
      samples.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
    }
    std::sort(samples.begin(), samples.end());
    const double med = samples[samples.size() / 2];
    const double mn = samples.front();
    std::printf("  [kern] %-28s : med=%7.3f ms  min=%7.3f ms\n", label, med, mn);
    return med;
  };
  const int32_t bk_it = (V >= 100000) ? 10 : 8;
  std::printf("[PROFILE Metal V=%d D=%d]\n", V, D);
  time_kernel("full_q8_m1 + softcap", bk_it, [&]() { run_full(1); });
  time_kernel("shortlist_m1_1b2b_sparse", bk_it, [&]() { run_shortlist_sparse(1, true); });
  time_kernel("  m1: 1b_score(V)", bk_it, [&]() {
    MetalBurstBuilder mb(dev); assert(mb.begin(err)); MetalArgPacker p;
    p.pack_all(p0_va, rs_va, nblk, x_f16_b.gpu_addr, scores_b.gpu_addr, V);
    assert(mb.push(*k_1b, static_cast<uint32_t>((V + 15) / 16), 1, 1, 128, 1, 1, p.data(), p.size(), true, err));
    assert(mb.submit_and_wait(err));
  });
  time_kernel("  m1: topk_radix(V->K1)", bk_it, [&]() {
    MetalBurstBuilder mb(dev); assert(mb.begin(err)); MetalArgPacker p;
    p.pack_all(scores_b.gpu_addr, 0ull, 0ull, 0ull, 0, cand1_b.gpu_addr, 0ull, 0ull, 1, V, k1, k1, V);
    assert(mb.push(*k_topk, 1, 1, 1, 256, 1, 1, p.data(), p.size(), true, err));
    assert(mb.submit_and_wait(err));
  });
  time_kernel("  m1: 2b_gather(K1)", bk_it, [&]() {
    MetalBurstBuilder mb(dev); assert(mb.begin(err)); MetalArgPacker p;
    p.pack_all(p0_va, p1_va, rs_va, nblk, cand1_b.gpu_addr, x_f16_b.gpu_addr, scores_k1_b.gpu_addr, k1);
    assert(mb.push(*k_2bg, static_cast<uint32_t>((k1 + 3) / 4), 1, 1, 128, 1, 1, p.data(), p.size(), true, err));
    assert(mb.submit_and_wait(err));
  });
  time_kernel("  m1: topk_radix(K1->K2)", bk_it, [&]() {
    MetalBurstBuilder mb(dev); assert(mb.begin(err)); MetalArgPacker p;
    p.pack_all(scores_k1_b.gpu_addr, cand1_b.gpu_addr, 0ull, 0ull, 0, out_ids_b.gpu_addr, out_cnt_b.gpu_addr, out_mg_b.gpu_addr, 1, k1, k2, id_stride, V);
    assert(mb.push(*k_topk, 1, 1, 1, 256, 1, 1, p.data(), p.size(), true, err));
    assert(mb.submit_and_wait(err));
  });
  time_kernel("  m1: q8_gather(K2, sparse)", bk_it, [&]() {
    MetalBurstBuilder mb(dev); assert(mb.begin(err)); MetalArgPacker p;
    p.pack_all(w_qs_b.gpu_addr, w_d_b.gpu_addr, d_stride, out_ids_b.gpu_addr, out_cnt_b.gpu_addr, id_stride,
               x_qs_b.gpu_addr, x_qd_b.gpu_addr, 0ull, logits_sl_b.gpu_addr, 1, V, D, 1, out_mult, softcap);
    assert(mb.push(*k_q8g, static_cast<uint32_t>((id_stride + 3) / 4), 1, 1, 128, 1, 1, p.data(), p.size(), true, err));
    assert(mb.submit_and_wait(err));
  });
  time_kernel("  m16: 2b_score_batch(V)", bk_it, [&]() {
    MetalBurstBuilder mb(dev); assert(mb.begin(err)); MetalArgPacker p;
    p.pack_all(p0_va, p1_va, rs_va, nblk, x_f16_b.gpu_addr, scores_b.gpu_addr, 16, V);
    assert(mb.push(*k_2bb, static_cast<uint32_t>((V + 63) / 64), 1, 1, 128, 1, 1, p.data(), p.size(), true, err));
    assert(mb.submit_and_wait(err));
  });
  time_kernel("  m16: topk_radix(V->K2)", bk_it, [&]() {
    MetalBurstBuilder mb(dev); assert(mb.begin(err)); MetalArgPacker p;
    p.pack_all(scores_b.gpu_addr, 0ull, 0ull, 0ull, 0, out_ids_b.gpu_addr, out_cnt_b.gpu_addr, out_mg_b.gpu_addr, 16, V, k2, id_stride, V);
    assert(mb.push(*k_topk, 16, 1, 1, 256, 1, 1, p.data(), p.size(), true, err));
    assert(mb.submit_and_wait(err));
  });
  time_kernel("  m16: q8_gather(K2, sparse)", bk_it, [&]() {
    MetalBurstBuilder mb(dev); assert(mb.begin(err)); MetalArgPacker p;
    p.pack_all(w_qs_b.gpu_addr, w_d_b.gpu_addr, d_stride, out_ids_b.gpu_addr, out_cnt_b.gpu_addr, id_stride,
               x_qs_b.gpu_addr, x_qd_b.gpu_addr, 0ull, logits_sl_b.gpu_addr, 16, V, D, 1, out_mult, softcap);
    assert(mb.push(*k_q8g, static_cast<uint32_t>((id_stride + 3) / 4), 16, 1, 128, 1, 1, p.data(), p.size(), true, err));
    assert(mb.submit_and_wait(err));
  });
  time_kernel("full_q8_m16 + softcap", bk_it, [&]() { run_full(16); });
  time_kernel("shortlist_m16_2b_sparse", bk_it, [&]() { run_shortlist_sparse(16, false); });

  // Exact top-1 & top-64 check + Metal microbenchmark across M = 1, 4, 8, 16!
  const int32_t ms_to_bench[] = {1, 4, 8, 16};
  const int32_t iters = (V >= 100000) ? 12 : 8;
  for (int32_t M : ms_to_bench) {
    run_full(M);
    const bool use_1b2b = (M == 1);
    run_shortlist(M, use_1b2b, false);
    const float* lf = static_cast<const float*>(logits_full_b.host_ptr);
    const float* ls = static_cast<const float*>(logits_sl_b.host_ptr);
    int32_t t1_ok = 0, t64_hit = 0;
    for (int32_t m = 0; m < M; ++m) {
      const float* lfm = lf + static_cast<size_t>(m) * V;
      const float* lsm = ls + static_cast<size_t>(m) * V;
      std::vector<std::pair<float, int32_t>> t64;
      t64.reserve(static_cast<size_t>(V));
      for (int32_t r = 0; r < V; ++r) t64.emplace_back(lfm[r], r);
      std::partial_sort(t64.begin(), t64.begin() + 64, t64.end(),
                        [](const auto& a, const auto& b) { return a.first > b.first; });
      if (lsm[t64[0].second] != kLmHeadShortlistSentinel) ++t1_ok;
      for (int32_t i = 0; i < 64; ++i) {
        if (lsm[t64[static_cast<size_t>(i)].second] != kLmHeadShortlistSentinel) ++t64_hit;
      }
    }
    assert(t1_ok == M);
    assert(t64_hit >= (M * 58));

    // Benchmark full vs shortlist dense vs shortlist sparse (median over runs).
    auto med_ms = [&](auto&& fn) {
      fn(); fn();
      std::vector<double> ts;
      ts.reserve(static_cast<size_t>(iters));
      for (int it = 0; it < iters; ++it) {
        const auto t0 = std::chrono::steady_clock::now();
        fn();
        ts.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
      }
      std::sort(ts.begin(), ts.end());
      return ts[ts.size() / 2];
    };
    const double full_ms = med_ms([&]() { run_full(M); });
    const double sl_ms = med_ms([&]() { run_shortlist(M, use_1b2b, false); });
    const double sp_ms = med_ms([&]() { run_shortlist_sparse(M, use_1b2b); });

    std::printf("[BENCH Metal V=%d D=%d] M=%2d (%s): full_q8=%.3f ms  sl_dense=%.3f ms (%.2fx)  sl_sparse=%.3f ms (%.2fx)  (top1=%d/%d top64=%d/%d)\n",
                V, D, M, use_1b2b ? "1b2b" : "2b  ", full_ms, sl_ms, full_ms / std::max(1e-6, sl_ms),
                sp_ms, full_ms / std::max(1e-6, sp_ms), t1_ok, M, t64_hit, M * 64);
  }

  // Parity + timing for k_muse_lm_head_2b_score_batch_m32 across M = 16, 24, 32.
  for (int32_t M : {16, 24, 32}) {
    auto run_2b32 = [&]() {
      MetalBurstBuilder mb(dev);
      assert(mb.begin(err));
      MetalArgPacker p;
      p.pack_all(p0_va, p1_va, rs_va, nblk, x_f16_b.gpu_addr, scores_b.gpu_addr, M, V);
      assert(mb.push(*k_2bb32, static_cast<uint32_t>((V + 63) / 64), 1, 1, 128, 1, 1, p.data(), p.size(), true, err));
      assert(mb.submit_and_wait(err));
    };
    run_2b32();
    const float* m_s2 = static_cast<const float*>(scores_b.host_ptr);
    const auto* bp_bytes = static_cast<const uint8_t*>(bp_b.host_ptr);
    const auto* p0 = reinterpret_cast<const uint32_t*>(bp_bytes + L.plane0_off);
    const auto* p1 = reinterpret_cast<const uint32_t*>(bp_bytes + L.plane1_off);
    const auto* rs = reinterpret_cast<const uint16_t*>(bp_bytes + L.row_scale_off);
    float max_err = 0.0f;
    for (int32_t m : {0, M / 2, M - 1}) {
      const uint16_t* xfm = static_cast<const uint16_t*>(x_f16_b.host_ptr) + static_cast<size_t>(m) * D;
      for (int32_t r = 0; r < V; r += std::max(1, V / 257)) {
        const uint32_t* r0 = p0 + static_cast<size_t>(r) * nblk;
        const uint32_t* r1 = p1 + static_cast<size_t>(r) * nblk;
        double acc = 0.0;
        for (int32_t b = 0; b < nblk; ++b) {
          const uint32_t sw = r0[b], mw = r1[b];
          for (int32_t j = 0; j < 32; ++j) {
            const float mag = ((mw >> j) & 1u) ? kLmHeadLloydMaxHi : kLmHeadLloydMaxLo;
            const float sgn = ((sw >> j) & 1u) ? 1.0f : -1.0f;
            acc += static_cast<double>(sgn * mag * f16_to_f32(xfm[b * 32 + j]));
          }
        }
        const float ref = static_cast<float>(acc) * f16_to_f32(rs[r]);
        const float got = m_s2[static_cast<size_t>(m) * V + r];
        max_err = std::max(max_err, std::fabs(got - ref));
      }
    }
    assert(max_err < 2e-2f);
    const double ms = time_kernel(("  2b_batch_m32 M=" + std::to_string(M)).c_str(), bk_it, run_2b32);
    std::printf("[PASS] metal_2b_m32_parity [V=%d,D=%d] M=%d: max_err=%.2e (%.3f ms)\n", V, D, M, max_err, ms);
  }

  dev.free_shared(w_qs_b);
  dev.free_shared(w_d_b);
  dev.free_shared(bp_b);
  dev.free_shared(x_qs_b);
  dev.free_shared(x_qd_b);
  dev.free_shared(x_f16_b);
  dev.free_shared(scores_b);
  dev.free_shared(scores_k1_b);
  dev.free_shared(cand1_b);
  dev.free_shared(out_ids_b);
  dev.free_shared(out_cnt_b);
  dev.free_shared(out_mg_b);
  dev.free_shared(force_b);
  dev.free_shared(logits_sl_b);
  dev.free_shared(logits_full_b);
  mod.unload();
  dev.shutdown();
}
#endif

}  // namespace

int main(int argc, char** argv) {
  bool run_full = (std::getenv("ANNUL_LM_HEAD_FULL") != nullptr);
  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--full") == 0) run_full = true;
  }

  test_bit_helpers();
  test_pack_and_host_edge_cases();
  if (run_full) {
    test_host_recall_and_exactness(202048, 6656, 8, 8192, 1024);
  } else {
    test_host_recall_and_exactness(16384, 1024, 8, 2048, 512);
  }

#if (defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL) || \
    (defined(ANNUL_HAS_CATALYST_CUDA) && ANNUL_HAS_CATALYST_CUDA) || \
    (defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL)
  const char* metal_dir = std::getenv("ANNUL_MUSE_TEST_METALLIB");
  if (!metal_dir || metal_dir[0] == '\0') metal_dir = std::getenv("ANNUL_MUSE_TEST_HSACO");
  test_metal_engine_integration(metal_dir);
#if defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL
  if (run_full) {
    test_metal_parity_and_bench(metal_dir, 202048, 6656, 8192, 1024);
  } else {
    test_metal_parity_and_bench(metal_dir, 16384, 1024, 2048, 512);
  }
#endif
#endif

  std::printf("[ALL PASS] muse_lm_head_shortlist_test succeeded!\n");
  return 0;
}
