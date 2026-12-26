// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 KPS Authors
//
// Muse-Sourced Contrastive Engram v2 (`engram_muse_v2.safetensors`) extractor.
// Pure C++20 + Catalyst-AQL on AMD gfx1151 (zero PyTorch, zero external BLAS deps).
//
// Pipeline (2 passes, bounded RAM):
//   Pass 1 (SVD pairs): prefill Muse FITQ2 with `capture_prefill_layer_taps` at [15, 31, 43],
//     UTF-8 byte-span pool onto Nano Gemma-4 token positions, collect:
//       - contrastive pair-difference vectors `delta = h_B - h_A` (mean diff span + decision tail)
//       - reservoir of general token states `h_tilde`
//     Fit per-site orthonormal bases:
//       - `Q_cf` [64, D]: power-iter randomized SVD on unit-norm contrastive deltas (Heads 0 & 2)
//       - `Q_gen` [64, D]: power-iter randomized SVD on centered, unit-norm states projected
//                          orthogonal to `Q_cf` (Heads 1 & 3), re-orthogonalized in f64
//   Pass 2 (all docs): prefill Muse, byte-span pool, project centered unit-norm states onto
//     `Q_cf` (Heads 0, 2 -> skip-bigram/trigram) and `Q_gen` (Heads 1, 3 -> surface-bigram /
//     canonical-trigram) using exact `kps::keel::compute_engram_buckets` with `engram.canon_id`,
//     accumulate in f64, finalize `sum / (count + shrink_k)` as BF16 `[4*B, 64]`, and write
//     `engram_muse_v2.safetensors` atomically with `engram.canon_id` (`I32 [262144]`).

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <vector>

#include "kps/keel/engram_hash.hpp"
#include "kps/keel/gemma4_loader.hpp"
#include "kps/keel/muse_glimmer_engine.hpp"

namespace fs = std::filesystem;

namespace {

constexpr int32_t kEngramHeads = kps::keel::gemma4::kEngramHeads;       // 4
constexpr int32_t kEngramHeadDim = kps::keel::gemma4::kEngramHeadDim;   // 64

struct AlignEdge {
  uint32_t nano_pos = 0;
  uint32_t muse_pos = 0;
  float weight = 0.0f;
};

struct ManifestDoc {
  uint32_t pair_idx = 0;
  uint8_t side = 0;    // 0=A, 1=B, 2=singleton
  uint8_t is_svd = 0;
  std::vector<int32_t> muse_ids;
  std::vector<uint32_t> nano_ids;
  std::vector<AlignEdge> edges;
  std::vector<uint8_t> has_edge;  // size == nano_ids.size()
};

struct Manifest {
  uint32_t n_pairs = 0;
  uint32_t n_singletons = 0;
  std::vector<ManifestDoc> docs;
};

template <typename T>
bool read_exact(std::ifstream& ifs, T* dst, size_t count) {
  if (count == 0) return true;
  ifs.read(reinterpret_cast<char*>(dst), static_cast<std::streamsize>(count * sizeof(T)));
  return ifs.good();
}

bool load_manifest(const fs::path& path, Manifest& out, std::string& err) {
  std::ifstream ifs(path, std::ios::binary);
  if (!ifs) {
    err = "failed to open manifest: " + path.string();
    return false;
  }
  char magic[8]{};
  if (!read_exact(ifs, magic, 8) || std::memcmp(magic, "MUSEENG1", 8) != 0) {
    err = "invalid manifest magic (expected MUSEENG1)";
    return false;
  }
  uint32_t hdr[3]{};
  if (!read_exact(ifs, hdr, 3)) {
    err = "truncated manifest header";
    return false;
  }
  out.n_pairs = hdr[0];
  out.n_singletons = hdr[1];
  const size_t n_docs = static_cast<size_t>(out.n_pairs) * 2u + static_cast<size_t>(out.n_singletons);
  out.docs.resize(n_docs);
  for (size_t i = 0; i < n_docs; ++i) {
    auto& d = out.docs[i];
    uint8_t meta[4]{};
    uint32_t counts[3]{};
    if (!read_exact(ifs, &d.pair_idx, 1) ||
        !read_exact(ifs, meta, 4) ||
        !read_exact(ifs, counts, 3)) {
      err = "truncated manifest doc header at index " + std::to_string(i);
      return false;
    }
    d.side = meta[0];
    d.is_svd = meta[1];
    d.muse_ids.resize(counts[0]);
    d.nano_ids.resize(counts[1]);
    d.edges.resize(counts[2]);
    if (!read_exact(ifs, d.muse_ids.data(), counts[0]) ||
        !read_exact(ifs, d.nano_ids.data(), counts[1]) ||
        !read_exact(ifs, d.edges.data(), counts[2])) {
      err = "truncated manifest doc body at index " + std::to_string(i);
      return false;
    }
    d.has_edge.assign(d.nano_ids.size(), 0u);
    for (const auto& e : d.edges) {
      if (e.nano_pos >= d.nano_ids.size() || e.muse_pos >= d.muse_ids.size()) {
        err = "manifest edge out of bounds at doc " + std::to_string(i);
        return false;
      }
      d.has_edge[e.nano_pos] = 1u;
    }
  }
  return true;
}

bool load_canon_id(const fs::path& path, std::vector<int32_t>& out, std::string& err) {
  std::ifstream ifs(path, std::ios::binary | std::ios::ate);
  if (!ifs) {
    err = "failed to open canon_id: " + path.string();
    return false;
  }
  const auto sz = static_cast<size_t>(ifs.tellg());
  if (sz == 0 || (sz % sizeof(int32_t)) != 0) {
    err = "canon_id byte size must be a positive multiple of 4";
    return false;
  }
  ifs.seekg(0, std::ios::beg);
  out.resize(sz / sizeof(int32_t));
  if (!read_exact(ifs, out.data(), out.size())) {
    err = "failed reading canon_id";
    return false;
  }
  for (size_t i = 0; i < out.size(); ++i) {
    if (out[i] < kps::keel::gemma4::kEngramBridgeSkip) {
      err = "canon_id[" + std::to_string(i) + "] < -1";
      return false;
    }
  }
  return true;
}

std::vector<int32_t> parse_csv_ints(std::string_view spec) {
  std::vector<int32_t> out;
  size_t pos = 0;
  while (pos < spec.size()) {
    size_t comma = spec.find(',', pos);
    if (comma == std::string_view::npos) comma = spec.size();
    std::string_view tok = spec.substr(pos, comma - pos);
    while (!tok.empty() && tok.front() == ' ') tok.remove_prefix(1);
    while (!tok.empty() && tok.back() == ' ') tok.remove_suffix(1);
    if (!tok.empty()) out.push_back(std::stoi(std::string(tok)));
    pos = comma + 1;
  }
  return out;
}

inline uint16_t f32_to_bf16(float x) noexcept {
  uint32_t bits = 0;
  std::memcpy(&bits, &x, sizeof(bits));
  if ((bits & 0x7f800000u) == 0x7f800000u && (bits & 0x007fffffu) != 0u) {
    return static_cast<uint16_t>((bits >> 16) | 0x0040u);
  }
  const uint32_t round_bias = 0x00007fffu + ((bits >> 16) & 1u);
  return static_cast<uint16_t>((bits + round_bias) >> 16);
}

inline float bf16_to_f32(uint16_t h) noexcept {
  const uint32_t bits = static_cast<uint32_t>(h) << 16;
  float x = 0.0f;
  std::memcpy(&x, &bits, sizeof(x));
  return x;
}

void write_u64_le(std::ostream& os, uint64_t v) {
  char buf[8];
  for (int i = 0; i < 8; ++i) buf[i] = static_cast<char>((v >> (8 * i)) & 0xffu);
  os.write(buf, 8);
}

template <typename Fn>
void parallel_for(size_t n, size_t n_threads, Fn&& fn) {
  const size_t nt = std::max<size_t>(1u, std::min(n_threads, n));
  if (nt <= 1u) {
    fn(0, 0, n);
    return;
  }
  std::vector<std::thread> workers;
  workers.reserve(nt);
  for (size_t t = 0; t < nt; ++t) {
    const size_t lo = (n * t) / nt;
    const size_t hi = (n * (t + 1)) / nt;
    workers.emplace_back([&, t, lo, hi]() { fn(t, lo, hi); });
  }
  for (auto& w : workers) w.join();
}

// Column-major orthonormalization via 2-pass modified Gram-Schmidt in double precision.
// `cols` stores `r` columns of length `m` contiguously: col c is at cols + c*m.
void orthonormalize_cols_f64(double* cols, size_t m, size_t r, size_t n_threads) {
  for (size_t c = 0; c < r; ++c) {
    double* vc = cols + c * m;
    for (int pass = 0; pass < 2; ++pass) {
      for (size_t j = 0; j < c; ++j) {
        const double* vj = cols + j * m;
        double dot = 0.0;
        for (size_t i = 0; i < m; ++i) dot += vj[i] * vc[i];
        for (size_t i = 0; i < m; ++i) vc[i] -= dot * vj[i];
      }
    }
    double norm2 = 0.0;
    for (size_t i = 0; i < m; ++i) norm2 += vc[i] * vc[i];
    if (norm2 > 1e-24) {
      const double inv = 1.0 / std::sqrt(norm2);
      for (size_t i = 0; i < m; ++i) vc[i] *= inv;
    } else {
      for (size_t i = 0; i < m; ++i) vc[i] = 0.0;
    }
  }
  (void)n_threads;
}

// Y [N, r] col-major = A [N, D] row-major * Z [D, r] col-major
void matmul_a_z(const float* A, size_t N, size_t D, const double* Z, size_t r,
                double* Y, size_t n_threads) {
  parallel_for(N, n_threads, [&](size_t, size_t lo, size_t hi) {
    for (size_t i = lo; i < hi; ++i) {
      const float* row = A + i * D;
      for (size_t c = 0; c < r; ++c) {
        const double* zc = Z + c * D;
        double acc = 0.0;
        for (size_t d = 0; d < D; ++d) acc += static_cast<double>(row[d]) * zc[d];
        Y[c * N + i] = acc;
      }
    }
  });
}

// B [D, r] col-major = A^T [D, N] * Y [N, r] col-major
void matmul_at_y(const float* A, size_t N, size_t D, const double* Y, size_t r,
                 double* B, size_t n_threads) {
  const size_t nt = std::max<size_t>(1u, std::min(n_threads, N));
  std::vector<std::vector<double>> locals(nt, std::vector<double>(D * r, 0.0));
  parallel_for(N, nt, [&](size_t tid, size_t lo, size_t hi) {
    double* loc = locals[tid].data();
    for (size_t i = lo; i < hi; ++i) {
      const float* row = A + i * D;
      for (size_t c = 0; c < r; ++c) {
        const double yic = Y[c * N + i];
        double* bc = loc + c * D;
        for (size_t d = 0; d < D; ++d) bc[d] += yic * static_cast<double>(row[d]);
      }
    }
  });
  std::fill(B, B + D * r, 0.0);
  for (size_t tid = 0; tid < nt; ++tid) {
    const double* loc = locals[tid].data();
    for (size_t k = 0; k < D * r; ++k) B[k] += loc[k];
  }
}

// Cyclic Jacobi eigendecomposition of symmetric `m x m` matrix `G` (row-major).
// Returns eigenvalues descending and eigenvectors as columns of `V` (row-major: V[i*m + col]).
void jacobi_eigen_sym(std::vector<double> G, size_t m,
                      std::vector<double>& evals, std::vector<double>& V) {
  V.assign(m * m, 0.0);
  for (size_t i = 0; i < m; ++i) V[i * m + i] = 1.0;
  for (int sweep = 0; sweep < 80; ++sweep) {
    double max_off = 0.0;
    for (size_t p = 0; p < m; ++p) {
      for (size_t q = p + 1; q < m; ++q) {
        const double apq = G[p * m + q];
        max_off = std::max(max_off, std::fabs(apq));
        if (std::fabs(apq) < 1e-15) continue;
        const double app = G[p * m + p];
        const double aqq = G[q * m + q];
        const double tau = (aqq - app) / (2.0 * apq);
        const double t = (tau >= 0.0) ? (1.0 / (tau + std::sqrt(1.0 + tau * tau)))
                                      : (-1.0 / (-tau + std::sqrt(1.0 + tau * tau)));
        const double c = 1.0 / std::sqrt(1.0 + t * t);
        const double s = t * c;
        G[p * m + p] = app - t * apq;
        G[q * m + q] = aqq + t * apq;
        G[p * m + q] = 0.0;
        G[q * m + p] = 0.0;
        for (size_t k = 0; k < m; ++k) {
          if (k != p && k != q) {
            const double gkp = G[k * m + p];
            const double gkq = G[k * m + q];
            G[k * m + p] = c * gkp - s * gkq;
            G[p * m + k] = G[k * m + p];
            G[k * m + q] = s * gkp + c * gkq;
            G[q * m + k] = G[k * m + q];
          }
          const double vkp = V[k * m + p];
          const double vkq = V[k * m + q];
          V[k * m + p] = c * vkp - s * vkq;
          V[k * m + q] = s * vkp + c * vkq;
        }
      }
    }
    if (max_off < 1e-13) break;
  }
  std::vector<size_t> order(m);
  std::iota(order.begin(), order.end(), 0);
  std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
    return G[a * m + a] > G[b * m + b];
  });
  evals.resize(m);
  std::vector<double> V_sorted(m * m, 0.0);
  for (size_t c = 0; c < m; ++c) {
    evals[c] = G[order[c] * m + order[c]];
    for (size_t i = 0; i < m; ++i) V_sorted[i * m + c] = V[i * m + order[c]];
  }
  V.swap(V_sorted);
}

struct SvdBasis {
  // Stored row-major as [k, D] in double/float (contiguous dot product per component!).
  std::vector<float> Q;
  std::vector<double> Q_f64;
  std::vector<double> singular_values;
  double max_orth_err = 0.0;
};

SvdBasis fit_randomized_svd(
    const float* A, size_t N, size_t D, size_t k, size_t oversample,
    int power_iters, uint64_t seed, size_t n_threads,
    const std::vector<double>* orth_against = nullptr, size_t orth_k = 0) {
  const size_t r = std::min(std::min(k + oversample, N), D);
  std::mt19937_64 rng(seed);
  std::normal_distribution<double> nd(0.0, 1.0);
  std::vector<double> Z(D * r, 0.0);
  for (auto& v : Z) v = nd(rng);
  orthonormalize_cols_f64(Z.data(), D, r, n_threads);

  std::vector<double> Y(N * r, 0.0);
  std::vector<double> B(D * r, 0.0);
  matmul_a_z(A, N, D, Z.data(), r, Y.data(), n_threads);
  orthonormalize_cols_f64(Y.data(), N, r, n_threads);

  for (int q = 0; q < power_iters; ++q) {
    matmul_at_y(A, N, D, Y.data(), r, Z.data(), n_threads);
    if (orth_against != nullptr && orth_k > 0) {
      for (size_t c = 0; c < r; ++c) {
        double* zc = Z.data() + c * D;
        for (size_t j = 0; j < orth_k; ++j) {
          const double* qj = orth_against->data() + j * D;
          double dot = 0.0;
          for (size_t d = 0; d < D; ++d) dot += qj[d] * zc[d];
          for (size_t d = 0; d < D; ++d) zc[d] -= dot * qj[d];
        }
      }
    }
    orthonormalize_cols_f64(Z.data(), D, r, n_threads);
    matmul_a_z(A, N, D, Z.data(), r, Y.data(), n_threads);
    orthonormalize_cols_f64(Y.data(), N, r, n_threads);
  }

  matmul_at_y(A, N, D, Y.data(), r, B.data(), n_threads);

  // Gram matrix G = B^T * B [r, r]
  std::vector<double> G(r * r, 0.0);
  for (size_t p = 0; p < r; ++p) {
    const double* bp = B.data() + p * D;
    for (size_t q = p; q < r; ++q) {
      const double* bq = B.data() + q * D;
      double acc = 0.0;
      for (size_t d = 0; d < D; ++d) acc += bp[d] * bq[d];
      G[p * r + q] = acc;
      G[q * r + p] = acc;
    }
  }
  std::vector<double> evals, V;
  jacobi_eigen_sym(std::move(G), r, evals, V);

  SvdBasis out{};
  out.Q_f64.assign(k * D, 0.0);
  out.Q.assign(k * D, 0.0f);
  out.singular_values.assign(k, 0.0);
  for (size_t c = 0; c < k; ++c) {
    const double s = (c < r && evals[c] > 0.0) ? std::sqrt(evals[c]) : 0.0;
    out.singular_values[c] = s;
    double* qc = out.Q_f64.data() + c * D;
    if (c < r && s > 1e-12) {
      const double inv_s = 1.0 / s;
      for (size_t p = 0; p < r; ++p) {
        const double coef = V[p * r + c] * inv_s;
        const double* bp = B.data() + p * D;
        for (size_t d = 0; d < D; ++d) qc[d] += coef * bp[d];
      }
    } else {
      for (size_t d = 0; d < D; ++d) qc[d] = nd(rng);
    }
    // Re-orthogonalize against orth_against and prior Q columns (2 passes).
    for (int pass = 0; pass < 2; ++pass) {
      if (orth_against != nullptr && orth_k > 0) {
        for (size_t j = 0; j < orth_k; ++j) {
          const double* qj = orth_against->data() + j * D;
          double dot = 0.0;
          for (size_t d = 0; d < D; ++d) dot += qj[d] * qc[d];
          for (size_t d = 0; d < D; ++d) qc[d] -= dot * qj[d];
        }
      }
      for (size_t j = 0; j < c; ++j) {
        const double* qj = out.Q_f64.data() + j * D;
        double dot = 0.0;
        for (size_t d = 0; d < D; ++d) dot += qj[d] * qc[d];
        for (size_t d = 0; d < D; ++d) qc[d] -= dot * qj[d];
      }
    }
    double norm2 = 0.0;
    for (size_t d = 0; d < D; ++d) norm2 += qc[d] * qc[d];
    const double inv = (norm2 > 1e-24) ? (1.0 / std::sqrt(norm2)) : 0.0;
    for (size_t d = 0; d < D; ++d) {
      qc[d] *= inv;
      out.Q[c * D + d] = static_cast<float>(qc[d]);
    }
  }
  double max_err = 0.0;
  for (size_t p = 0; p < k; ++p) {
    const double* qp = out.Q_f64.data() + p * D;
    for (size_t q = p; q < k; ++q) {
      const double* qq = out.Q_f64.data() + q * D;
      double dot = 0.0;
      for (size_t d = 0; d < D; ++d) dot += qp[d] * qq[d];
      const double target = (p == q) ? 1.0 : 0.0;
      max_err = std::max(max_err, std::fabs(dot - target));
    }
  }
  out.max_orth_err = max_err;
  return out;
}

double max_cross_orth_err(const SvdBasis& a, const SvdBasis& b, size_t k, size_t D) {
  double mx = 0.0;
  for (size_t p = 0; p < k; ++p) {
    const double* ap = a.Q_f64.data() + p * D;
    for (size_t q = 0; q < k; ++q) {
      const double* bq = b.Q_f64.data() + q * D;
      double dot = 0.0;
      for (size_t d = 0; d < D; ++d) dot += ap[d] * bq[d];
      mx = std::max(mx, std::fabs(dot));
    }
  }
  return mx;
}

bool normalize_vec(std::vector<float>& v, float& out_norm) {
  double ss = 0.0;
  for (float x : v) ss += static_cast<double>(x) * static_cast<double>(x);
  out_norm = static_cast<float>(std::sqrt(ss));
  if (!std::isfinite(out_norm) || out_norm < 1e-8f) return false;
  const float inv = 1.0f / out_norm;
  for (float& x : v) x *= inv;
  return true;
}

struct SiteBasis {
  std::vector<float> mean_gen;     // [D]
  SvdBasis q_cf;                   // [64, D]
  SvdBasis q_gen;                  // [64, D]
  std::vector<float> inv_std_cf;   // [64]
  std::vector<float> inv_std_gen;  // [64]
  double cross_orth_err = 0.0;
};

struct TensorBlob {
  std::string name;
  std::string dtype;
  std::vector<int64_t> shape;
  std::vector<uint8_t> data;
};

bool write_safetensors_atomic(
    const fs::path& out_path,
    const std::string& meta_json,
    const std::vector<TensorBlob>& blobs,
    std::string& err) {
  std::ostringstream hdr;
  hdr << "{\"__metadata__\":" << meta_json;
  size_t off = 0;
  for (const auto& b : blobs) {
    const size_t end = off + b.data.size();
    hdr << ",\"" << b.name << "\":{\"dtype\":\"" << b.dtype << "\",\"shape\":[";
    for (size_t i = 0; i < b.shape.size(); ++i) {
      if (i > 0) hdr << ",";
      hdr << b.shape[i];
    }
    hdr << "],\"data_offsets\":[" << off << "," << end << "]}";
    off = end;
  }
  hdr << "}";
  std::string hstr = hdr.str();
  while ((hstr.size() % 8u) != 0u) hstr.push_back(' ');

  if (out_path.has_parent_path()) fs::create_directories(out_path.parent_path());
  const fs::path tmp_path = out_path.string() + ".tmp";
  {
    std::ofstream ofs(tmp_path, std::ios::binary | std::ios::trunc);
    if (!ofs) {
      err = "failed to create temp output: " + tmp_path.string();
      return false;
    }
    write_u64_le(ofs, static_cast<uint64_t>(hstr.size()));
    ofs.write(hstr.data(), static_cast<std::streamsize>(hstr.size()));
    for (const auto& b : blobs) {
      if (!b.data.empty()) {
        ofs.write(reinterpret_cast<const char*>(b.data.data()), static_cast<std::streamsize>(b.data.size()));
      }
    }
    if (!ofs.good()) {
      err = "write failed for temp output: " + tmp_path.string();
      return false;
    }
  }
  std::error_code ec;
  fs::rename(tmp_path, out_path, ec);
  if (ec) {
    err = "rename failed: " + ec.message();
    return false;
  }
  return true;
}

// Compute pooled [n_taps, n_nano, D] F32 hidden states for one document.
bool run_and_pool_doc(
    kps::keel::MuseGlimmerEngine& engine,
    const ManifestDoc& doc,
    const std::vector<int32_t>& tap_layers,
    std::vector<float>& muse_buf,
    std::vector<float>& pooled_out,
    std::string& err) {
  const int32_t n_taps = static_cast<int32_t>(tap_layers.size());
  const int32_t D = engine.arch().dim;
  const size_t n_muse = doc.muse_ids.size();
  muse_buf.resize(static_cast<size_t>(n_taps) * n_muse * static_cast<size_t>(D));

  kps::keel::MuseGlimmerEngine::PrefillLayerTap tap{};
  tap.tap_layers = tap_layers;
  tap.on_chunk = [&](int32_t pos0, int32_t chunk_len, int32_t nt, int32_t dim,
                     const float* data, std::string&) -> bool {
    for (int32_t r = 0; r < chunk_len; ++r) {
      for (int32_t ti = 0; ti < nt; ++ti) {
        const float* src = data + (static_cast<size_t>(r) * nt + ti) * dim;
        float* dst = muse_buf.data() + (static_cast<size_t>(ti) * n_muse + (pos0 + r)) * dim;
        std::memcpy(dst, src, static_cast<size_t>(dim) * sizeof(float));
      }
    }
    return true;
  };
  if (!engine.capture_prefill_layer_taps(doc.muse_ids, tap, err)) return false;

  const size_t n_nano = doc.nano_ids.size();
  pooled_out.assign(static_cast<size_t>(n_taps) * n_nano * static_cast<size_t>(D), 0.0f);
  for (int32_t ti = 0; ti < n_taps; ++ti) {
    const float* m_base = muse_buf.data() + static_cast<size_t>(ti) * n_muse * static_cast<size_t>(D);
    float* p_base = pooled_out.data() + static_cast<size_t>(ti) * n_nano * static_cast<size_t>(D);
    for (const auto& e : doc.edges) {
      const float w = e.weight;
      const float* src = m_base + static_cast<size_t>(e.muse_pos) * static_cast<size_t>(D);
      float* dst = p_base + static_cast<size_t>(e.nano_pos) * static_cast<size_t>(D);
      for (int32_t d = 0; d < D; ++d) dst[d] += w * src[d];
    }
  }
  return true;
}

void compute_whiten_inv_std(
    const float* states, size_t n_rows, size_t D, const float* Q,
    std::vector<float>& out_inv_std, const char* label, size_t n_threads) {
  std::vector<double> sq_sum(kEngramHeadDim, 0.0);
  const size_t nt = std::max<size_t>(1u, std::min(n_threads, n_rows));
  std::vector<std::vector<double>> loc(nt, std::vector<double>(kEngramHeadDim, 0.0));
  parallel_for(n_rows, nt, [&](size_t tid, size_t lo, size_t hi) {
    for (size_t i = lo; i < hi; ++i) {
      const float* h = states + i * D;
      for (int c = 0; c < kEngramHeadDim; ++c) {
        const float* qc = Q + static_cast<size_t>(c) * D;
        double dot = 0.0;
        for (size_t d = 0; d < D; ++d) dot += static_cast<double>(h[d]) * static_cast<double>(qc[d]);
        loc[tid][c] += dot * dot;
      }
    }
  });
  for (size_t t = 0; t < nt; ++t) {
    for (int c = 0; c < kEngramHeadDim; ++c) sq_sum[c] += loc[t][c];
  }
  std::vector<double> raw_inv(kEngramHeadDim, 0.0);
  std::vector<double> pos_vals;
  for (int c = 0; c < kEngramHeadDim; ++c) {
    const double std_c = std::sqrt(sq_sum[c] / std::max<size_t>(1u, n_rows));
    if (std_c > 1e-6) {
      raw_inv[c] = 1.0 / std_c;
      pos_vals.push_back(raw_inv[c]);
    }
  }
  double med = 1.0;
  if (!pos_vals.empty()) {
    std::sort(pos_vals.begin(), pos_vals.end());
    med = pos_vals[pos_vals.size() / 2];
  }
  const double cap = std::min(100.0, 20.0 * med);
  out_inv_std.assign(kEngramHeadDim, 0.0f);
  double mn = 1e30, mx = 0.0;
  for (int c = 0; c < kEngramHeadDim; ++c) {
    const double v = std::min(raw_inv[c], cap);
    out_inv_std[c] = static_cast<float>(v);
    if (v > 0.0) {
      mn = std::min(mn, v);
      mx = std::max(mx, v);
    }
  }
  std::cerr << "  inv_std(" << label << "): min=" << mn << " med=" << med << " max=" << mx << " cap=" << cap << "\n";
}

// Build top-K Hot-Token Collision Shield (`EngramHotTable`) from tokenized Nano sequences
// using exact canonical UTF-8 6B and 12B windows (byte-identical to Rust `build_hot_collision_shield`).
kps::keel::gemma4::EngramHotTable build_hot_shield_from_docs(
    const Manifest& mf,
    const std::vector<size_t>& doc_indices,
    const kps::keel::gemma4::EngramPieceTable& piece_tbl,
    size_t hot_per_scale,
    size_t buckets,
    uint64_t min_count = 2ULL) {
  using namespace kps::keel::gemma4;
  std::unordered_map<uint64_t, uint64_t> freq6;
  std::unordered_map<uint64_t, uint64_t> freq12;
  freq6.reserve(65536u);
  freq12.reserve(65536u);

  for (size_t doc_idx : doc_indices) {
    const auto& doc = mf.docs[doc_idx];
    EngramV3State st;
    for (uint32_t tid : doc.nano_ids) {
      const auto pv = piece_tbl.piece_bytes(tid);
      if (pv.is_special) {
        st.reset_special();
        continue;
      }
      st.push_raw_bytes(pv.data, pv.len);
      const size_t len = static_cast<size_t>(st.len);
      if (len >= 2u) {
        const size_t s6 = (len > 6u) ? (len - 6u) : 0u;
        const uint64_t k6 = engram_v3_hash_bytes(st.buf.data() + s6, len - s6, kEngramV3Primes64[0]);
        ++freq6[k6];
      }
      if (len >= 4u) {
        const size_t s12 = (len > 12u) ? (len - 12u) : 0u;
        const uint64_t k12 = engram_v3_hash_bytes(st.buf.data() + s12, len - s12, kEngramV3Primes64[1]);
        ++freq12[k12];
      }
    }
  }

  const size_t cap = std::min(hot_per_scale, buckets);
  auto select_top = [&](const std::unordered_map<uint64_t, uint64_t>& freq) {
    std::vector<std::pair<uint64_t, uint64_t>> items;
    items.reserve(freq.size());
    for (const auto& [k, c] : freq) {
      if (c >= min_count && k != kEngramV3HotPad) items.emplace_back(k, c);
    }
    std::sort(items.begin(), items.end(), [](const auto& a, const auto& b) {
      return (a.second != b.second) ? (a.second > b.second) : (a.first < b.first);
    });
    if (items.size() > cap) items.resize(cap);
    std::vector<uint64_t> keys;
    keys.reserve(items.size());
    for (const auto& [k, _] : items) keys.push_back(k);
    std::sort(keys.begin(), keys.end());
    return keys;
  };

  EngramHotTable hot;
  hot.hot_6b = select_top(freq6);
  hot.hot_12b = select_top(freq12);
  return hot;
}

TensorBlob encode_hot_table_blob(const kps::keel::gemma4::EngramHotTable& hot) {
  const size_t k_cap = std::max<size_t>({1u, hot.hot_6b.size(), hot.hot_12b.size()});
  std::vector<int32_t> data(2u * k_cap * 2u, -1);
  auto fill_row = [&](size_t row, const std::vector<uint64_t>& src) {
    const size_t base = row * k_cap * 2u;
    for (size_t i = 0u; i < src.size(); ++i) {
      data[base + 2u * i] = static_cast<int32_t>(static_cast<uint32_t>(src[i] & 0xFFFFFFFFULL));
      data[base + 2u * i + 1u] = static_cast<int32_t>(static_cast<uint32_t>(src[i] >> 32u));
    }
  };
  fill_row(0u, hot.hot_6b);
  fill_row(1u, hot.hot_12b);
  TensorBlob b{};
  b.name = "engram.hot_table";
  b.dtype = "I32";
  b.shape = {2, static_cast<int64_t>(k_cap), 2};
  b.data.resize(data.size() * sizeof(int32_t));
  std::memcpy(b.data.data(), data.data(), b.data.size());
  return b;
}

TensorBlob encode_scalar_i32_blob(std::string name, int32_t val) {
  TensorBlob b{};
  b.name = std::move(name);
  b.dtype = "I32";
  b.shape = {1};
  b.data.resize(sizeof(int32_t));
  std::memcpy(b.data.data(), &val, sizeof(int32_t));
  return b;
}

}  // namespace

int main(int argc, char** argv) {
  std::string model_dir, mixa_gguf, hsaco_path, manifest_path, canon_path, nano_tok_path, out_path, p1_cache_path;
  std::string tap_spec = "15,31,43";
  std::string site_spec = "3,8,12";
  bool site_explicit = false;
  bool buckets_explicit = false;
  int32_t engram_version = 2;
  int32_t buckets = 65536;
  int32_t hot_per_scale = 16384;
  int32_t full_dim = 1280;
  int32_t slice_dim = 512;
  double shrink_k = 4.0;
  int32_t max_ctx = 4096;
  int32_t max_batch = 512;
  int32_t max_pairs = 0;       // 0 = all pairs in manifest
  int32_t svd_pairs_lim = 0;   // 0 = all pairs marked is_svd in manifest
  int32_t max_gen_samples = 12288;
  int32_t power_iters = 4;
  int32_t n_threads = static_cast<int32_t>(std::max<unsigned>(1u, std::min<unsigned>(16u, std::thread::hardware_concurrency())));
  bool include_singletons = true;

  for (int i = 1; i < argc; ++i) {
    std::string_view a = argv[i];
    auto need = [&](const char* flag) -> std::string {
      if (i + 1 >= argc) {
        std::cerr << "missing value for " << flag << "\n";
        std::exit(2);
      }
      return argv[++i];
    };
    if (a == "--model") model_dir = need("--model");
    else if (a == "--mixa-gguf") mixa_gguf = need("--mixa-gguf");
    else if (a == "--hsaco") hsaco_path = need("--hsaco");
    else if (a == "--manifest") manifest_path = need("--manifest");
    else if (a == "--canon-id") canon_path = need("--canon-id");
    else if (a == "--nano-tokenizer") nano_tok_path = need("--nano-tokenizer");
    else if (a == "--engram-version") engram_version = std::stoi(need("--engram-version"));
    else if (a == "--hot-per-scale") hot_per_scale = std::stoi(need("--hot-per-scale"));
    else if (a == "--full-dim") full_dim = std::stoi(need("--full-dim"));
    else if (a == "--slice-dim") slice_dim = std::stoi(need("--slice-dim"));
    else if (a == "--out") out_path = need("--out");
    else if (a == "--tap-layers") tap_spec = need("--tap-layers");
    else if (a == "--engram-sites") { site_spec = need("--engram-sites"); site_explicit = true; }
    else if (a == "--buckets") { buckets = std::stoi(need("--buckets")); buckets_explicit = true; }
    else if (a == "--shrink-k") shrink_k = std::stod(need("--shrink-k"));
    else if (a == "--max-ctx") max_ctx = std::stoi(need("--max-ctx"));
    else if (a == "--max-batch") max_batch = std::stoi(need("--max-batch"));
    else if (a == "--max-pairs") max_pairs = std::stoi(need("--max-pairs"));
    else if (a == "--svd-pairs") svd_pairs_lim = std::stoi(need("--svd-pairs"));
    else if (a == "--max-gen-samples") max_gen_samples = std::stoi(need("--max-gen-samples"));
    else if (a == "--power-iters") power_iters = std::stoi(need("--power-iters"));
    else if (a == "--threads") n_threads = std::max(1, std::stoi(need("--threads")));
    else if (a == "--p1-cache") p1_cache_path = need("--p1-cache");
    else if (a == "--no-singletons") include_singletons = false;
    else {
      std::cerr << "unknown arg: " << a << "\n";
      return 2;
    }
  }

  if (engram_version != 2 && engram_version != 3) {
    std::cerr << "--engram-version must be 2 or 3\n";
    return 2;
  }
  if (engram_version == 3) {
    if (!site_explicit) site_spec = "2,8,13";
    if (!buckets_explicit) buckets = 32768;
    if ((full_dim % 8) != 0 || full_dim < 512 || (slice_dim != 256 && slice_dim != 512 && slice_dim != 1280) || slice_dim > full_dim) {
      std::cerr << "engram.v3 requires --full-dim multiple of 8 (>=512) and --slice-dim in {256, 512, 1280} <= full-dim\n";
      return 2;
    }
  }

  if (model_dir.empty() || mixa_gguf.empty() || hsaco_path.empty() ||
      manifest_path.empty() || out_path.empty() ||
      (engram_version == 2 && canon_path.empty()) ||
      (engram_version == 3 && nano_tok_path.empty())) {
    std::cerr << "usage: annul_muse_engram_extract --model DIR --mixa-gguf FILE --hsaco FILE "
                 "--manifest FILE [--engram-version 2 --canon-id FILE | --engram-version 3 --nano-tokenizer FILE] "
                 "--out FILE [--tap-layers 15,31,43] [--engram-sites 2,8,13] [--buckets 32768] "
                 "[--hot-per-scale 16384] [--full-dim 1280] [--slice-dim 512] [--shrink-k 4.0] "
                 "[--max-pairs N] [--svd-pairs N] [--max-gen-samples 12288] [--power-iters 4] [--threads N]\n";
    return 2;
  }

  const auto tap_layers = parse_csv_ints(tap_spec);
  const auto engram_sites = parse_csv_ints(site_spec);
  if (tap_layers.empty() || tap_layers.size() != engram_sites.size()) {
    std::cerr << "--tap-layers and --engram-sites must be non-empty and same length\n";
    return 2;
  }
  const int32_t n_taps = static_cast<int32_t>(tap_layers.size());

  std::string err;
  Manifest mf;
  if (!load_manifest(manifest_path, mf, err)) {
    std::cerr << "manifest load failed: " << err << "\n";
    return 1;
  }
  std::vector<int32_t> canon_id;
  kps::keel::gemma4::EngramPieceTable nano_piece_tbl;
  if (engram_version == 2) {
    if (!load_canon_id(canon_path, canon_id, err)) {
      std::cerr << "canon_id load failed: " << err << "\n";
      return 1;
    }
  } else {
    kps::keel::gemma4::Gemma4SpecialTokens dummy_toks{};
    kps::keel::TokenizerTable nano_tok{};
    if (!kps::keel::gemma4::load_gemma4_tokenizer_json(nano_tok_path, dummy_toks, nano_tok, err)) {
      std::cerr << "nano tokenizer load failed (" << nano_tok_path << "): " << err << "\n";
      return 1;
    }
    nano_piece_tbl = kps::keel::gemma4::EngramPieceTable::from_tokenizer_table(nano_tok);
    if (nano_piece_tbl.empty()) {
      std::cerr << "nano tokenizer produced empty EngramPieceTable\n";
      return 1;
    }
  }

  // Select pairs and singletons.
  const uint32_t use_pairs = (max_pairs > 0)
      ? std::min<uint32_t>(mf.n_pairs, static_cast<uint32_t>(max_pairs))
      : mf.n_pairs;
  std::vector<uint32_t> svd_pair_indices;
  for (uint32_t p = 0; p < use_pairs; ++p) {
    if (mf.docs[static_cast<size_t>(p) * 2u].is_svd) {
      svd_pair_indices.push_back(p);
    }
  }
  if (svd_pair_indices.empty()) {
    for (uint32_t p = 0; p < use_pairs; ++p) svd_pair_indices.push_back(p);
  }
  if (svd_pairs_lim > 0 && static_cast<size_t>(svd_pairs_lim) < svd_pair_indices.size()) {
    // Subsample evenly across svd_pair_indices to preserve source stratification.
    std::vector<uint32_t> sub;
    sub.reserve(static_cast<size_t>(svd_pairs_lim));
    for (int32_t i = 0; i < svd_pairs_lim; ++i) {
      const size_t idx = (static_cast<size_t>(i) * svd_pair_indices.size()) / static_cast<size_t>(svd_pairs_lim);
      sub.push_back(svd_pair_indices[idx]);
    }
    svd_pair_indices.swap(sub);
  }

  const size_t use_singletons = include_singletons ? mf.n_singletons : 0u;
  std::cerr << "[muse-engram] v" << engram_version << " manifest pairs=" << mf.n_pairs
            << " use_pairs=" << use_pairs << " svd_pairs=" << svd_pair_indices.size()
            << " singletons=" << use_singletons << " sites=[" << site_spec
            << "] buckets=" << buckets << " threads=" << n_threads << "\n";

  // Initialize MuseGlimmerEngine on gfx1151 with MixA/FITQ2.
  kps::keel::MuseInitOptions opts{};
  opts.max_ctx = max_ctx;
  opts.max_batch = max_batch;
  opts.max_logit_rows = 1;
  opts.max_slots = 1;
  opts.elastic_kv = false;
  opts.use_graphs = false;
  opts.kv_quant = kps::keel::tq_kv::VellumKvQuantMode::FP16;
  opts.lm_head_shortlist_mode = kps::keel::MuseLmHeadShortlistMode::Off;
  opts.weight_mode = kps::keel::MuseWeightMode::MixA;
  opts.mixa_gguf_path = mixa_gguf;
  opts.hsaco_path = hsaco_path;

  kps::keel::MuseGlimmerEngine engine;
  const auto t_load0 = std::chrono::steady_clock::now();
  if (!engine.init(opts, err)) {
    std::cerr << "engine init failed: " << err << "\n";
    return 1;
  }
  if (!engine.load_model_dir(model_dir, err)) {
    std::cerr << "engine load_model_dir failed: " << err << "\n";
    return 1;
  }
  const int32_t D = engine.arch().dim;
  const double load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_load0).count();
  std::cerr << "[muse-engram] loaded Muse FITQ2 in " << load_s << "s (dim=" << D
            << ", layers=" << engine.arch().n_layers << ")\n";

  // ---------------- Pass 1: Collect contrastive deltas + reservoir general states ----------------
  std::vector<std::vector<float>> delta_vecs(static_cast<size_t>(n_taps));
  std::vector<std::vector<double>> delta_norm_stats(static_cast<size_t>(n_taps));  // raw norms
  std::vector<std::vector<float>> gen_res(static_cast<size_t>(n_taps));
  std::vector<std::vector<double>> gen_sum(static_cast<size_t>(n_taps), std::vector<double>(static_cast<size_t>(D), 0.0));
  uint64_t gen_total_seen = 0;
  uint64_t gen_res_filled = 0;
  for (int32_t ti = 0; ti < n_taps; ++ti) {
    gen_res[ti].resize(static_cast<size_t>(max_gen_samples) * static_cast<size_t>(D), 0.0f);
  }
  std::mt19937_64 res_rng(0xC0FFEE12345678ULL);

  std::vector<float> muse_buf, pooled_a, pooled_b, tmp_diff(static_cast<size_t>(D));
  std::vector<float> mean_a(static_cast<size_t>(D)), mean_b(static_cast<size_t>(D));

  const auto t_p1 = std::chrono::steady_clock::now();
  int64_t p1_muse_toks = 0;
  std::unordered_map<size_t, uint64_t> p1_cache_offsets;
  std::ofstream p1_cache_ofs;
  std::vector<uint16_t> p1_bf16_row;
  if (!p1_cache_path.empty()) {
    p1_cache_ofs.open(p1_cache_path, std::ios::binary | std::ios::trunc);
    if (!p1_cache_ofs) {
      std::cerr << "failed to open --p1-cache for write: " << p1_cache_path << "\n";
      return 1;
    }
    p1_bf16_row.resize(static_cast<size_t>(n_taps) * static_cast<size_t>(D));
  }
  auto save_p1_doc = [&](size_t doc_idx, const ManifestDoc& doc, const std::vector<float>& pooled) -> bool {
    if (p1_cache_path.empty()) return true;
    const size_t n_nano = doc.nano_ids.size();
    uint32_t n_saved = 0;
    for (size_t pos = 1; pos < n_nano; ++pos) {
      if (doc.has_edge[pos]) ++n_saved;
    }
    const auto off = static_cast<uint64_t>(p1_cache_ofs.tellp());
    p1_cache_offsets[doc_idx] = off;
    p1_cache_ofs.write(reinterpret_cast<const char*>(&n_saved), sizeof(n_saved));
    for (size_t pos = 1; pos < n_nano; ++pos) {
      if (!doc.has_edge[pos]) continue;
      const uint32_t p32 = static_cast<uint32_t>(pos);
      p1_cache_ofs.write(reinterpret_cast<const char*>(&p32), sizeof(p32));
      for (int32_t ti = 0; ti < n_taps; ++ti) {
        const float* src = pooled.data() + (static_cast<size_t>(ti) * n_nano + pos) * static_cast<size_t>(D);
        uint16_t* dst = p1_bf16_row.data() + static_cast<size_t>(ti) * static_cast<size_t>(D);
        for (int32_t d = 0; d < D; ++d) dst[d] = f32_to_bf16(src[d]);
      }
      p1_cache_ofs.write(reinterpret_cast<const char*>(p1_bf16_row.data()),
                         static_cast<std::streamsize>(p1_bf16_row.size() * sizeof(uint16_t)));
    }
    return p1_cache_ofs.good();
  };

  auto feed_reservoir = [&](const ManifestDoc& doc, const std::vector<float>& pooled) {
    const size_t n_nano = doc.nano_ids.size();
    for (size_t pos = 1; pos < n_nano; ++pos) {
      if (!doc.has_edge[pos]) continue;
      ++gen_total_seen;
      int64_t slot = -1;
      if (gen_res_filled < static_cast<uint64_t>(max_gen_samples)) {
        slot = static_cast<int64_t>(gen_res_filled++);
      } else {
        std::uniform_int_distribution<uint64_t> ud(0, gen_total_seen - 1);
        const uint64_t r = ud(res_rng);
        if (r < static_cast<uint64_t>(max_gen_samples)) slot = static_cast<int64_t>(r);
      }
      for (int32_t ti = 0; ti < n_taps; ++ti) {
        const float* src = pooled.data() + (static_cast<size_t>(ti) * n_nano + pos) * static_cast<size_t>(D);
        for (int32_t d = 0; d < D; ++d) gen_sum[ti][d] += static_cast<double>(src[d]);
        if (slot >= 0) {
          float* dst = gen_res[ti].data() + static_cast<size_t>(slot) * static_cast<size_t>(D);
          std::memcpy(dst, src, static_cast<size_t>(D) * sizeof(float));
        }
      }
    }
  };

  for (size_t si = 0; si < svd_pair_indices.size(); ++si) {
    const uint32_t p = svd_pair_indices[si];
    const size_t idx_a = static_cast<size_t>(p) * 2u;
    const size_t idx_b = idx_a + 1u;
    const auto& doc_a = mf.docs[idx_a];
    const auto& doc_b = mf.docs[idx_b];
    if (!run_and_pool_doc(engine, doc_a, tap_layers, muse_buf, pooled_a, err) ||
        !run_and_pool_doc(engine, doc_b, tap_layers, muse_buf, pooled_b, err)) {
      std::cerr << "pass1 pair " << p << " failed: " << err << "\n";
      return 1;
    }
    if (!save_p1_doc(idx_a, doc_a, pooled_a) || !save_p1_doc(idx_b, doc_b, pooled_b)) {
      std::cerr << "pass1 cache write failed\n";
      return 1;
    }
    p1_muse_toks += static_cast<int64_t>(doc_a.muse_ids.size() + doc_b.muse_ids.size());
    feed_reservoir(doc_a, pooled_a);
    feed_reservoir(doc_b, pooled_b);

    // Find common Nano token prefix & suffix.
    const size_t len_a = doc_a.nano_ids.size();
    const size_t len_b = doc_b.nano_ids.size();
    const size_t min_len = std::min(len_a, len_b);
    size_t pre = 0;
    while (pre < min_len && doc_a.nano_ids[pre] == doc_b.nano_ids[pre]) ++pre;
    size_t suf = 0;
    while (suf < (min_len - pre) &&
           doc_a.nano_ids[len_a - 1 - suf] == doc_b.nano_ids[len_b - 1 - suf]) {
      ++suf;
    }

    // Collect aligned suffix positions (last aligned token + up to 3 earlier suffix tokens).
    std::vector<std::pair<size_t, size_t>> suf_pairs;
    for (size_t off = 0; off < std::min<size_t>(suf, 32u); ++off) {
      const size_t pa = len_a - 1 - off;
      const size_t pb = len_b - 1 - off;
      if (doc_a.has_edge[pa] && doc_b.has_edge[pb]) suf_pairs.emplace_back(pa, pb);
    }
    std::vector<std::pair<size_t, size_t>> chosen_suf;
    if (!suf_pairs.empty()) {
      chosen_suf.push_back(suf_pairs.front());  // always final decision token
      if (suf_pairs.size() > 1) {
        const size_t extra = std::min<size_t>(3u, suf_pairs.size() - 1);
        for (size_t i = 1; i <= extra; ++i) {
          const size_t idx = (i * (suf_pairs.size() - 1)) / extra;
          chosen_suf.push_back(suf_pairs[idx]);
        }
      }
    } else {
      // Fallback: last aligned token of each side independently.
      size_t la = len_a, lb = len_b;
      while (la > 0 && !doc_a.has_edge[la - 1]) --la;
      while (lb > 0 && !doc_b.has_edge[lb - 1]) --lb;
      if (la > 0 && lb > 0) chosen_suf.emplace_back(la - 1, lb - 1);
    }

    for (int32_t ti = 0; ti < n_taps; ++ti) {
      const float* pa_base = pooled_a.data() + static_cast<size_t>(ti) * len_a * static_cast<size_t>(D);
      const float* pb_base = pooled_b.data() + static_cast<size_t>(ti) * len_b * static_cast<size_t>(D);
      // 1. Mean-pooled differing span delta.
      std::fill(mean_a.begin(), mean_a.end(), 0.0f);
      std::fill(mean_b.begin(), mean_b.end(), 0.0f);
      size_t cnt_a = 0, cnt_b = 0;
      for (size_t i = pre; i < len_a - suf; ++i) {
        if (!doc_a.has_edge[i]) continue;
        const float* row = pa_base + i * static_cast<size_t>(D);
        for (int32_t d = 0; d < D; ++d) mean_a[d] += row[d];
        ++cnt_a;
      }
      for (size_t i = pre; i < len_b - suf; ++i) {
        if (!doc_b.has_edge[i]) continue;
        const float* row = pb_base + i * static_cast<size_t>(D);
        for (int32_t d = 0; d < D; ++d) mean_b[d] += row[d];
        ++cnt_b;
      }
      if (cnt_a > 0 && cnt_b > 0) {
        const float ia = 1.0f / static_cast<float>(cnt_a);
        const float ib = 1.0f / static_cast<float>(cnt_b);
        for (int32_t d = 0; d < D; ++d) tmp_diff[d] = mean_b[d] * ib - mean_a[d] * ia;
        float rn = 0.0f;
        if (normalize_vec(tmp_diff, rn)) {
          delta_vecs[ti].insert(delta_vecs[ti].end(), tmp_diff.begin(), tmp_diff.end());
          delta_norm_stats[ti].push_back(rn);
        }
      }
      // 2. Aligned final / suffix decision token deltas.
      for (const auto& [ia, ib] : chosen_suf) {
        const float* ra = pa_base + ia * static_cast<size_t>(D);
        const float* rb = pb_base + ib * static_cast<size_t>(D);
        for (int32_t d = 0; d < D; ++d) tmp_diff[d] = rb[d] - ra[d];
        float rn = 0.0f;
        if (normalize_vec(tmp_diff, rn)) {
          delta_vecs[ti].insert(delta_vecs[ti].end(), tmp_diff.begin(), tmp_diff.end());
          delta_norm_stats[ti].push_back(rn);
        }
      }
    }

    if ((si + 1) % 25 == 0 || si + 1 == svd_pair_indices.size()) {
      const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_p1).count();
      std::cerr << "[pass1] pair=" << (si + 1) << "/" << svd_pair_indices.size()
                << " muse_toks=" << p1_muse_toks
                << " dt=" << dt << "s"
                << " tps=" << (static_cast<double>(p1_muse_toks) / std::max(1e-6, dt)) << "\n";
    }
  }

  // ---------------- Fit per-site Q_cf (Heads 0,2) and orthogonal Q_gen (Heads 1,3) [v2 only] ----------------
  const size_t n_gen = static_cast<size_t>(gen_res_filled);
  std::vector<SiteBasis> bases(static_cast<size_t>(n_taps));
  if (engram_version != 3)
  for (int32_t ti = 0; ti < n_taps; ++ti) {
    const auto t_svd = std::chrono::steady_clock::now();
    auto& sb = bases[ti];
    const size_t n_delta = delta_norm_stats[ti].size();
    std::cerr << "[svd] site engram.l" << engram_sites[ti] << " (Muse L" << tap_layers[ti]
              << "): n_delta=" << n_delta << " n_gen=" << n_gen << "\n";
    if (n_delta < static_cast<size_t>(kEngramHeadDim) || n_gen < static_cast<size_t>(kEngramHeadDim)) {
      std::cerr << "WARNING: n_delta or n_gen < 64 (smoke mode); remaining basis dims random-orthonormal\n";
    }
    double sum_dn = 0.0;
    for (double x : delta_norm_stats[ti]) sum_dn += x;
    const double mean_dn = sum_dn / std::max<size_t>(1u, n_delta);

    // 1. Mean-center & L2-normalize reservoir general states.
    sb.mean_gen.assign(static_cast<size_t>(D), 0.0f);
    for (int32_t d = 0; d < D; ++d) {
      sb.mean_gen[d] = static_cast<float>(gen_sum[ti][d] / std::max<uint64_t>(1u, gen_total_seen));
    }
    float* gbuf = gen_res[ti].data();
    parallel_for(n_gen, static_cast<size_t>(n_threads), [&](size_t, size_t lo, size_t hi) {
      for (size_t i = lo; i < hi; ++i) {
        float* row = gbuf + i * static_cast<size_t>(D);
        double ss = 0.0;
        for (int32_t d = 0; d < D; ++d) {
          const float v = row[d] - sb.mean_gen[d];
          row[d] = v;
          ss += static_cast<double>(v) * static_cast<double>(v);
        }
        const float nrm = static_cast<float>(std::sqrt(ss));
        if (nrm > 1e-8f) {
          const float inv = 1.0f / nrm;
          for (int32_t d = 0; d < D; ++d) row[d] *= inv;
        } else {
          for (int32_t d = 0; d < D; ++d) row[d] = 0.0f;
        }
      }
    });

    // 2. Fit Q_cf on unit-norm contrastive pair diffs.
    sb.q_cf = fit_randomized_svd(
        delta_vecs[ti].data(), n_delta, static_cast<size_t>(D),
        static_cast<size_t>(kEngramHeadDim), 16u, power_iters,
        0xCF002026ULL ^ static_cast<uint64_t>(tap_layers[ti]), static_cast<size_t>(n_threads));
    delta_vecs[ti].clear();
    delta_vecs[ti].shrink_to_fit();

    // 3. Project normalized general states orthogonal to Q_cf: h_orth = h - (h @ Q_cf) @ Q_cf^T.
    parallel_for(n_gen, static_cast<size_t>(n_threads), [&](size_t, size_t lo, size_t hi) {
      double proj[kEngramHeadDim];
      for (size_t i = lo; i < hi; ++i) {
        float* row = gbuf + i * static_cast<size_t>(D);
        for (int c = 0; c < kEngramHeadDim; ++c) {
          const double* qc = sb.q_cf.Q_f64.data() + static_cast<size_t>(c) * static_cast<size_t>(D);
          double dot = 0.0;
          for (int32_t d = 0; d < D; ++d) dot += static_cast<double>(row[d]) * qc[d];
          proj[c] = dot;
        }
        for (int c = 0; c < kEngramHeadDim; ++c) {
          const double p = proj[c];
          const double* qc = sb.q_cf.Q_f64.data() + static_cast<size_t>(c) * static_cast<size_t>(D);
          for (int32_t d = 0; d < D; ++d) row[d] = static_cast<float>(static_cast<double>(row[d]) - p * qc[d]);
        }
      }
    });

    // 4. Fit Q_gen orthogonal to Q_cf.
    sb.q_gen = fit_randomized_svd(
        gbuf, n_gen, static_cast<size_t>(D),
        static_cast<size_t>(kEngramHeadDim), 16u, power_iters,
        0x6E002026ULL ^ static_cast<uint64_t>(tap_layers[ti]), static_cast<size_t>(n_threads),
        &sb.q_cf.Q_f64, static_cast<size_t>(kEngramHeadDim));
    sb.cross_orth_err = max_cross_orth_err(sb.q_cf, sb.q_gen, static_cast<size_t>(kEngramHeadDim), static_cast<size_t>(D));

    // Re-add Q_cf component? Wait: compute inv_std_cf on original unit-norm centered states
    // by adding back projection? No — simpler: compute inv_std_gen on h_orth (which equals
    // h @ Q_gen since Q_gen ⟂ Q_cf!), and compute inv_std_cf via variance of Q_cf on h_hat!
    // Wait: we still have delta_norm_stats cleared, so let's compute inv_std_cf from a quick
    // second check OR keep a tiny 1024-sample unprojected copy? Better: compute inv_std_cf
    // BEFORE projecting gbuf orthogonal to Q_cf!
    // Wait — we already cleared gbuf above, so let's just compute inv_std_gen right here.
    compute_whiten_inv_std(gbuf, n_gen, static_cast<size_t>(D), sb.q_gen.Q.data(),
                           sb.inv_std_gen, "Q_gen", static_cast<size_t>(n_threads));
    gen_res[ti].clear();
    gen_res[ti].shrink_to_fit();

    // Release double copies only after diagnostics.
    const double dt_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_svd).count();
    std::cerr << "  raw_delta_mean_norm=" << mean_dn
              << " Q_cf_sv=[" << sb.q_cf.singular_values[0] << ", " << sb.q_cf.singular_values[1]
              << ", " << sb.q_cf.singular_values[2] << " .. " << sb.q_cf.singular_values[kEngramHeadDim - 1] << "]"
              << " orth_cf=" << sb.q_cf.max_orth_err << "\n"
              << "  Q_gen_sv=[" << sb.q_gen.singular_values[0] << ", " << sb.q_gen.singular_values[1]
              << ", " << sb.q_gen.singular_values[2] << " .. " << sb.q_gen.singular_values[kEngramHeadDim - 1] << "]"
              << " orth_gen=" << sb.q_gen.max_orth_err
              << " cross_orth=" << sb.cross_orth_err
              << " dt=" << dt_s << "s\n";
    sb.q_cf.Q_f64.clear();
    sb.q_cf.Q_f64.shrink_to_fit();
    sb.q_gen.Q_f64.clear();
    sb.q_gen.Q_f64.shrink_to_fit();
  }

  // Wait: compute inv_std_cf from a quick un-projected reservoir of Pass 2's first 4096 tokens
  // OR compute exact variance online during Pass 1! Better: let's track `inv_std_cf` right on
  // the first min(256, n_docs) docs (or actually fix the order right in the loop above!).
  // Here we'll compute `inv_std_cf` dynamically from Pass 2's first 200 docs? NO — even cleaner:
  // accumulate raw `sum_p_cf` & `sum_sq_p_cf` over Pass 2 and scale the final Head 0 & 2 tables
  // per-dimension at the very end! (Exact variance over ALL 2M+ tokens, ZERO approximation!)
  const bool exact_post_whiten_cf = true;
  std::vector<std::vector<double>> cf_sq_sum(static_cast<size_t>(n_taps), std::vector<double>(kEngramHeadDim, 0.0));
  std::vector<uint64_t> cf_cnt_total(static_cast<size_t>(n_taps), 0u);

  // ---------------- Pass 2: Full projection & exact engram.v2 bucket accumulation ----------------
  const size_t rows_per_site = (engram_version == 3)
      ? 0u
      : (static_cast<size_t>(kEngramHeads) * static_cast<size_t>(buckets));
  std::vector<std::vector<double>> tbl_sum(
      static_cast<size_t>(n_taps), std::vector<double>(rows_per_site * static_cast<size_t>(kEngramHeadDim), 0.0));
  std::vector<std::vector<uint32_t>> tbl_cnt(
      static_cast<size_t>(n_taps), std::vector<uint32_t>(rows_per_site, 0u));

  std::vector<size_t> p2_doc_indices;
  p2_doc_indices.reserve(static_cast<size_t>(use_pairs) * 2u + use_singletons);
  for (uint32_t p = 0; p < use_pairs; ++p) {
    p2_doc_indices.push_back(static_cast<size_t>(p) * 2u);
    p2_doc_indices.push_back(static_cast<size_t>(p) * 2u + 1u);
  }
  const size_t sing_base = static_cast<size_t>(mf.n_pairs) * 2u;
  for (size_t s = 0; s < use_singletons; ++s) {
    p2_doc_indices.push_back(sing_base + s);
  }

  if (p1_cache_ofs.is_open()) {
    p1_cache_ofs.flush();
    p1_cache_ofs.close();
    std::cerr << "[pass1] cached " << p1_cache_offsets.size() << " docs to " << p1_cache_path
              << " (" << (fs::file_size(p1_cache_path) / (1024 * 1024)) << " MiB)\n";
  }

  // ================ Engram v3: Hot Shield + Matryoshka [256 | 512 | 1280] SVD + Surprise Sketch ================
  if (engram_version == 3) {
    const int32_t v3_heads = kps::keel::gemma4::kEngramV3Heads;  // 8
    const int32_t full_hd = full_dim / v3_heads;                  // 160
    const size_t n_gen = static_cast<size_t>(gen_res_filled);

    const auto hot_tbl = build_hot_shield_from_docs(
        mf, p2_doc_indices, nano_piece_tbl,
        static_cast<size_t>(hot_per_scale), static_cast<size_t>(buckets));
    std::cerr << "[v3-hot] hot_6b=" << hot_tbl.hot_6b.size()
              << " hot_12b=" << hot_tbl.hot_12b.size() << "\n";

    struct V3SiteBasis {
      std::vector<float> mean_gen;
      double mean_centered_norm = 1.0;
      SvdBasis q_mat;  // [full_hd, D] sorted strictly by descending singular value!
    };
    std::vector<V3SiteBasis> v3_bases(static_cast<size_t>(n_taps));
    for (int32_t ti = 0; ti < n_taps; ++ti) {
      auto& vb = v3_bases[ti];
      const size_t n_delta = delta_norm_stats[ti].size();
      vb.mean_gen.assign(static_cast<size_t>(D), 0.0f);
      for (int32_t d = 0; d < D; ++d) {
        vb.mean_gen[d] = static_cast<float>(gen_sum[ti][d] / std::max<uint64_t>(1u, gen_total_seen));
      }
      // Build combined matrix [2*n_delta + n_gen, D] (contrastive deltas weighted sqrt(2)x + centered unit-norm gen)
      // so a single strictly descending singular-value basis Q_mat [full_hd, D] spans both decision & lexical subspaces!
      const size_t n_comb = n_delta + n_gen;
      std::vector<float> comb(n_comb * static_cast<size_t>(D), 0.0f);
      const float cf_boost = 1.41421356f;
      for (size_t i = 0; i < n_delta; ++i) {
        const float* src = delta_vecs[ti].data() + i * static_cast<size_t>(D);
        float* dst = comb.data() + i * static_cast<size_t>(D);
        for (int32_t d = 0; d < D; ++d) dst[d] = src[d] * cf_boost;
      }
      delta_vecs[ti].clear();
      delta_vecs[ti].shrink_to_fit();

      double sum_cnorm = 0.0;
      size_t cnt_cnorm = 0;
      for (size_t i = 0; i < n_gen; ++i) {
        const float* src = gen_res[ti].data() + i * static_cast<size_t>(D);
        float* dst = comb.data() + (n_delta + i) * static_cast<size_t>(D);
        double ss = 0.0;
        for (int32_t d = 0; d < D; ++d) {
          const float v = src[d] - vb.mean_gen[d];
          dst[d] = v;
          ss += static_cast<double>(v) * static_cast<double>(v);
        }
        const double nrm = std::sqrt(ss);
        if (nrm > 1e-8) {
          sum_cnorm += nrm;
          ++cnt_cnorm;
          const float inv = static_cast<float>(1.0 / nrm);
          for (int32_t d = 0; d < D; ++d) dst[d] *= inv;
        }
      }
      vb.mean_centered_norm = (cnt_cnorm > 0) ? (sum_cnorm / static_cast<double>(cnt_cnorm)) : 1.0;
      gen_res[ti].clear();
      gen_res[ti].shrink_to_fit();

      vb.q_mat = fit_randomized_svd(
          comb.data(), n_comb, static_cast<size_t>(D),
          static_cast<size_t>(full_hd), 24u, power_iters,
          0xE3002026ULL ^ static_cast<uint64_t>(tap_layers[ti]), static_cast<size_t>(n_threads));
      vb.q_mat.Q_f64.clear();
      vb.q_mat.Q_f64.shrink_to_fit();
      std::cerr << "[v3-svd] site engram.l" << engram_sites[ti]
                << " sv=[" << vb.q_mat.singular_values[0] << ", " << vb.q_mat.singular_values[31]
                << ", " << vb.q_mat.singular_values[63] << ", " << vb.q_mat.singular_values[full_hd - 1]
                << "] orth=" << vb.q_mat.max_orth_err << "\n";
    }

    std::ifstream p1_cache_ifs_v3;
    if (!p1_cache_path.empty()) {
      p1_cache_ifs_v3.open(p1_cache_path, std::ios::binary);
      if (!p1_cache_ifs_v3) {
        std::cerr << "failed to reopen --p1-cache for read: " << p1_cache_path << "\n";
        return 1;
      }
    }

    const size_t rows_v3 = static_cast<size_t>(v3_heads) * static_cast<size_t>(buckets);
    std::vector<std::vector<double>> v3_sum(
        static_cast<size_t>(n_taps), std::vector<double>(rows_v3 * static_cast<size_t>(full_hd), 0.0));
    std::vector<std::vector<double>> v3_w(
        static_cast<size_t>(n_taps), std::vector<double>(rows_v3, 0.0));
    std::vector<std::vector<uint32_t>> v3_cnt(
        static_cast<size_t>(n_taps), std::vector<uint32_t>(rows_v3, 0u));

    std::vector<float> pooled_v3;
    const auto t_p2_v3 = std::chrono::steady_clock::now();
    int64_t p2_muse_toks_v3 = 0, p2_gpu_toks_v3 = 0, p2_nano_pos_v3 = 0;
    uint64_t skipped_low_w = 0, clipped_high_w = 0;

    for (size_t di = 0; di < p2_doc_indices.size(); ++di) {
      const size_t doc_idx = p2_doc_indices[di];
      const auto& doc = mf.docs[doc_idx];
      const auto it_c = p1_cache_offsets.find(doc_idx);
      if (it_c != p1_cache_offsets.end()) {
        const size_t n_nano = doc.nano_ids.size();
        pooled_v3.assign(static_cast<size_t>(n_taps) * n_nano * static_cast<size_t>(D), 0.0f);
        p1_cache_ifs_v3.seekg(static_cast<std::streamoff>(it_c->second), std::ios::beg);
        uint32_t n_saved = 0;
        if (!read_exact(p1_cache_ifs_v3, &n_saved, 1)) return 1;
        for (uint32_t s = 0; s < n_saved; ++s) {
          uint32_t p32 = 0;
          if (!read_exact(p1_cache_ifs_v3, &p32, 1) ||
              !read_exact(p1_cache_ifs_v3, p1_bf16_row.data(), p1_bf16_row.size())) return 1;
          for (int32_t ti = 0; ti < n_taps; ++ti) {
            const uint16_t* src = p1_bf16_row.data() + static_cast<size_t>(ti) * static_cast<size_t>(D);
            float* dst = pooled_v3.data() + (static_cast<size_t>(ti) * n_nano + p32) * static_cast<size_t>(D);
            for (int32_t d = 0; d < D; ++d) dst[d] = bf16_to_f32(src[d]);
          }
        }
      } else {
        if (!run_and_pool_doc(engine, doc, tap_layers, muse_buf, pooled_v3, err)) {
          std::cerr << "pass2 v3 doc " << doc_idx << " failed: " << err << "\n";
          return 1;
        }
        p2_gpu_toks_v3 += static_cast<int64_t>(doc.muse_ids.size());
      }
      p2_muse_toks_v3 += static_cast<int64_t>(doc.muse_ids.size());

      const size_t n_nano = doc.nano_ids.size();
      const auto row_ids = kps::keel::gemma4::compute_engram_v3_buckets(
          doc.nano_ids.data(), n_nano, nano_piece_tbl, hot_tbl, static_cast<size_t>(buckets));

      std::vector<float> proj_all(static_cast<size_t>(n_taps) * n_nano * static_cast<size_t>(full_hd), 0.0f);
      std::vector<double> w_all(static_cast<size_t>(n_taps) * n_nano, 0.0);

      parallel_for(n_nano, static_cast<size_t>(n_threads), [&](size_t, size_t lo, size_t hi) {
        std::vector<float> h_hat(static_cast<size_t>(D));
        for (size_t pos = lo; pos < hi; ++pos) {
          if (!doc.has_edge[pos]) continue;
          for (int32_t ti = 0; ti < n_taps; ++ti) {
            const auto& vb = v3_bases[ti];
            const float* src = pooled_v3.data() + (static_cast<size_t>(ti) * n_nano + pos) * static_cast<size_t>(D);
            double ss = 0.0;
            for (int32_t d = 0; d < D; ++d) {
              const float v = src[d] - vb.mean_gen[d];
              h_hat[d] = v;
              ss += static_cast<double>(v) * static_cast<double>(v);
            }
            const double nrm = std::sqrt(ss);
            if (!std::isfinite(nrm) || nrm < 1e-8) continue;
            // Surprise weight: deviation energy relative to mean centered state norm
            const double rel = nrm / std::max(1e-6, vb.mean_centered_norm);
            const double surprise = rel * rel;
            w_all[static_cast<size_t>(ti) * n_nano + pos] = surprise;
            const float inv = static_cast<float>(1.0 / nrm);
            for (int32_t d = 0; d < D; ++d) h_hat[d] *= inv;
            float* dst = proj_all.data() + (static_cast<size_t>(ti) * n_nano + pos) * static_cast<size_t>(full_hd);
            for (int32_t c = 0; c < full_hd; ++c) {
              const float* qc = vb.q_mat.Q.data() + static_cast<size_t>(c) * static_cast<size_t>(D);
              float acc = 0.0f;
              for (int32_t d = 0; d < D; ++d) acc += h_hat[d] * qc[d];
              dst[c] = acc;
            }
          }
        }
      });

      for (size_t pos = 0; pos < n_nano; ++pos) {
        if (!doc.has_edge[pos]) continue;
        const uint32_t* b8 = row_ids.data() + pos * static_cast<size_t>(v3_heads);
        bool any_bucket = false;
        for (int h = 0; h < v3_heads; ++h) {
          if (b8[h] != kps::keel::gemma4::kEngramV3ZeroMask) { any_bucket = true; break; }
        }
        if (!any_bucket) continue;
        ++p2_nano_pos_v3;
        for (int32_t ti = 0; ti < n_taps; ++ti) {
          double w = w_all[static_cast<size_t>(ti) * n_nano + pos];
          if (!std::isfinite(w) || w < 1e-3) {
            ++skipped_low_w;
            continue;
          }
          if (w > 10.0) {
            w = 10.0;
            ++clipped_high_w;
          }
          const float* pr = proj_all.data() + (static_cast<size_t>(ti) * n_nano + pos) * static_cast<size_t>(full_hd);
          for (int h = 0; h < v3_heads; ++h) {
            const uint32_t r = b8[h];
            if (r == kps::keel::gemma4::kEngramV3ZeroMask || r >= rows_v3) continue;
            v3_w[ti][r] += w;
            v3_cnt[ti][r] += 1u;
            double* srow = v3_sum[ti].data() + static_cast<size_t>(r) * static_cast<size_t>(full_hd);
            for (int32_t c = 0; c < full_hd; ++c) {
              srow[c] += w * static_cast<double>(pr[c]);
            }
          }
        }
      }
      if ((di + 1) % 50 == 0 || di + 1 == p2_doc_indices.size()) {
        const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_p2_v3).count();
        std::cerr << "[pass2-v3] doc=" << (di + 1) << "/" << p2_doc_indices.size()
                  << " muse_toks=" << p2_muse_toks_v3 << " gpu_toks=" << p2_gpu_toks_v3
                  << " dt=" << dt << "s\n";
      }
    }

    if (p1_cache_ifs_v3.is_open()) {
      p1_cache_ifs_v3.close();
      std::error_code ec;
      fs::remove(p1_cache_path, ec);
    }

    std::vector<TensorBlob> blobs;
    blobs.push_back(encode_scalar_i32_blob("engram.version", 3));
    blobs.push_back(encode_scalar_i32_blob("engram.slice_dim", slice_dim));
    blobs.push_back(encode_hot_table_blob(hot_tbl));

    for (int32_t ti = 0; ti < n_taps; ++ti) {
      // Single scalar global RMS normalization preserves strict descending singular-value
      // Matryoshka [32 | 64 | 160] prefix energy ordering while keeping row RMS O(1)!
      double raw_sq = 0.0;
      size_t filled_rows = 0;
      for (size_t r = 0; r < rows_v3; ++r) {
        if (v3_cnt[ti][r] == 0u) continue;
        ++filled_rows;
        const double denom = v3_w[ti][r] + shrink_k;
        const double* srow = v3_sum[ti].data() + r * static_cast<size_t>(full_hd);
        for (int32_t c = 0; c < full_hd; ++c) {
          const double v = srow[c] / denom;
          raw_sq += v * v;
        }
      }
      const double raw_rms = std::sqrt(raw_sq / std::max<size_t>(1u, filled_rows * static_cast<size_t>(full_hd)));
      const double g_scale = (raw_rms > 1e-8) ? std::min(50.0, 1.0 / raw_rms) : 1.0;

      std::vector<uint16_t> bf16_tbl(rows_v3 * static_cast<size_t>(full_hd), 0u);
      for (size_t r = 0; r < rows_v3; ++r) {
        if (v3_cnt[ti][r] == 0u) continue;
        const double denom = v3_w[ti][r] + shrink_k;
        const double* srow = v3_sum[ti].data() + r * static_cast<size_t>(full_hd);
        uint16_t* drow = bf16_tbl.data() + r * static_cast<size_t>(full_hd);
        for (int32_t c = 0; c < full_hd; ++c) {
          const float fv = static_cast<float>((srow[c] / denom) * g_scale);
          drow[c] = std::isfinite(fv) ? f32_to_bf16(fv) : 0u;
        }
      }
      std::cerr << "[v3-finalize] engram.l" << engram_sites[ti] << ".table: filled="
                << filled_rows << "/" << rows_v3 << " (" << (100.0 * filled_rows / rows_v3)
                << "%) scale=" << g_scale << " skipped_low=" << skipped_low_w
                << " clipped_high=" << clipped_high_w << "\n";

      TensorBlob tb{};
      tb.name = "engram.l" + std::to_string(engram_sites[ti]) + ".table";
      tb.dtype = "BF16";
      tb.shape = {static_cast<int64_t>(rows_v3), full_hd};
      tb.data.resize(bf16_tbl.size() * sizeof(uint16_t));
      std::memcpy(tb.data.data(), bf16_tbl.data(), tb.data.size());
      blobs.push_back(std::move(tb));
    }

    std::ostringstream meta;
    meta << "{\"schema\":\"nano.engram.v3\""
         << ",\"engram_version\":\"3\""
         << ",\"sites\":\"[" << site_spec << "]\""
         << ",\"muse_layers\":\"[" << tap_spec << "]\""
         << ",\"buckets\":\"" << buckets << "\""
         << ",\"heads\":\"" << v3_heads << "\""
         << ",\"head_dim\":\"" << full_hd << "\""
         << ",\"full_dim\":\"" << full_dim << "\""
         << ",\"slice_dim\":\"" << slice_dim << "\""
         << ",\"matryoshka_prefixes\":\"[256,512,1280]\""
         << ",\"hot_6b\":\"" << hot_tbl.hot_6b.size() << "\""
         << ",\"hot_12b\":\"" << hot_tbl.hot_12b.size() << "\""
         << ",\"shrink_k\":\"" << shrink_k << "\""
         << ",\"teachers\":\"muse-glimmer-1.5-30b-fitq2\"}";

    if (!write_safetensors_atomic(out_path, meta.str(), blobs, err)) {
      std::cerr << "write failed: " << err << "\n";
      return 1;
    }
    const double total_p2 = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_p2_v3).count();
    std::cout << "{\"ok\":true,\"schema\":\"nano.engram.v3\",\"out\":\"" << out_path
              << "\",\"bytes\":" << fs::file_size(out_path)
              << ",\"sites\":[" << site_spec << "],\"buckets\":" << buckets
              << ",\"full_dim\":" << full_dim << ",\"slice_dim\":" << slice_dim
              << ",\"hot_6b\":" << hot_tbl.hot_6b.size() << ",\"hot_12b\":" << hot_tbl.hot_12b.size()
              << ",\"muse_tokens\":" << p2_muse_toks_v3 << ",\"nano_positions\":" << p2_nano_pos_v3
              << ",\"skipped_low_w\":" << skipped_low_w << ",\"clipped_high_w\":" << clipped_high_w
              << ",\"pass2_s\":" << total_p2 << "}\n";
    return 0;
  }

  std::ifstream p1_cache_ifs;
  if (!p1_cache_path.empty()) {
    p1_cache_ifs.open(p1_cache_path, std::ios::binary);
    if (!p1_cache_ifs) {
      std::cerr << "failed to reopen --p1-cache for read: " << p1_cache_path << "\n";
      return 1;
    }
  }

  std::vector<float> pooled;
  const auto t_p2 = std::chrono::steady_clock::now();
  int64_t p2_muse_toks = 0;
  int64_t p2_gpu_toks = 0;
  int64_t p2_cache_hits = 0;
  int64_t p2_nano_pos = 0;

  for (size_t di = 0; di < p2_doc_indices.size(); ++di) {
    const size_t doc_idx = p2_doc_indices[di];
    const auto& doc = mf.docs[doc_idx];
    const auto it_c = p1_cache_offsets.find(doc_idx);
    if (it_c != p1_cache_offsets.end()) {
      const size_t n_nano = doc.nano_ids.size();
      pooled.assign(static_cast<size_t>(n_taps) * n_nano * static_cast<size_t>(D), 0.0f);
      p1_cache_ifs.seekg(static_cast<std::streamoff>(it_c->second), std::ios::beg);
      uint32_t n_saved = 0;
      if (!read_exact(p1_cache_ifs, &n_saved, 1)) {
        std::cerr << "p1 cache read failed (header) for doc " << doc_idx << "\n";
        return 1;
      }
      for (uint32_t s = 0; s < n_saved; ++s) {
        uint32_t p32 = 0;
        if (!read_exact(p1_cache_ifs, &p32, 1) ||
            !read_exact(p1_cache_ifs, p1_bf16_row.data(), p1_bf16_row.size())) {
          std::cerr << "p1 cache read failed (body) for doc " << doc_idx << "\n";
          return 1;
        }
        for (int32_t ti = 0; ti < n_taps; ++ti) {
          const uint16_t* src = p1_bf16_row.data() + static_cast<size_t>(ti) * static_cast<size_t>(D);
          float* dst = pooled.data() + (static_cast<size_t>(ti) * n_nano + p32) * static_cast<size_t>(D);
          for (int32_t d = 0; d < D; ++d) dst[d] = bf16_to_f32(src[d]);
        }
      }
      ++p2_cache_hits;
    } else {
      if (!run_and_pool_doc(engine, doc, tap_layers, muse_buf, pooled, err)) {
        std::cerr << "pass2 doc " << doc_idx << " failed: " << err << "\n";
        return 1;
      }
      p2_gpu_toks += static_cast<int64_t>(doc.muse_ids.size());
    }
    p2_muse_toks += static_cast<int64_t>(doc.muse_ids.size());
    const auto row_ids = kps::keel::gemma4::compute_engram_buckets(
        doc.nano_ids, canon_id, static_cast<size_t>(buckets));
    const size_t n_nano = doc.nano_ids.size();

    // Project every valid position [1, n_nano) in parallel across threads.
    std::vector<float> p_cf_all(static_cast<size_t>(n_taps) * n_nano * static_cast<size_t>(kEngramHeadDim), 0.0f);
    std::vector<float> p_gen_all(static_cast<size_t>(n_taps) * n_nano * static_cast<size_t>(kEngramHeadDim), 0.0f);
    std::vector<uint8_t> valid_pos(n_nano, 0u);

    parallel_for(n_nano, static_cast<size_t>(n_threads), [&](size_t, size_t lo, size_t hi) {
      std::vector<float> h_hat(static_cast<size_t>(D));
      for (size_t pos = std::max<size_t>(1u, lo); pos < hi; ++pos) {
        if (!doc.has_edge[pos]) continue;
        bool any_ok = false;
        for (int32_t ti = 0; ti < n_taps; ++ti) {
          const auto& sb = bases[ti];
          const float* src = pooled.data() + (static_cast<size_t>(ti) * n_nano + pos) * static_cast<size_t>(D);
          double ss = 0.0;
          for (int32_t d = 0; d < D; ++d) {
            const float v = src[d] - sb.mean_gen[d];
            h_hat[d] = v;
            ss += static_cast<double>(v) * static_cast<double>(v);
          }
          const float nrm = static_cast<float>(std::sqrt(ss));
          if (!std::isfinite(nrm) || nrm < 1e-8f) continue;
          const float inv = 1.0f / nrm;
          for (int32_t d = 0; d < D; ++d) h_hat[d] *= inv;
          any_ok = true;
          float* dst_cf = p_cf_all.data() + (static_cast<size_t>(ti) * n_nano + pos) * kEngramHeadDim;
          float* dst_gn = p_gen_all.data() + (static_cast<size_t>(ti) * n_nano + pos) * kEngramHeadDim;
          for (int c = 0; c < kEngramHeadDim; ++c) {
            const float* qcf = sb.q_cf.Q.data() + static_cast<size_t>(c) * static_cast<size_t>(D);
            const float* qgn = sb.q_gen.Q.data() + static_cast<size_t>(c) * static_cast<size_t>(D);
            float dc = 0.0f, dg = 0.0f;
            for (int32_t d = 0; d < D; ++d) {
              dc += h_hat[d] * qcf[d];
              dg += h_hat[d] * qgn[d];
            }
            dst_cf[c] = dc;
            dst_gn[c] = dg * sb.inv_std_gen[c];
          }
        }
        if (any_ok) valid_pos[pos] = 1u;
      }
    });

    // Accumulate sequentially into buckets (zero lock contention, deterministic!).
    for (size_t pos = 1; pos < n_nano; ++pos) {
      if (!valid_pos[pos]) continue;
      ++p2_nano_pos;
      const uint32_t r0 = row_ids[pos * 4u + 0u];
      const uint32_t r1 = row_ids[pos * 4u + 1u];
      const uint32_t r2 = row_ids[pos * 4u + 2u];
      const uint32_t r3 = row_ids[pos * 4u + 3u];
      for (int32_t ti = 0; ti < n_taps; ++ti) {
        const float* pcf = p_cf_all.data() + (static_cast<size_t>(ti) * n_nano + pos) * kEngramHeadDim;
        const float* pgn = p_gen_all.data() + (static_cast<size_t>(ti) * n_nano + pos) * kEngramHeadDim;
        double* s_base = tbl_sum[ti].data();
        uint32_t* c_base = tbl_cnt[ti].data();
        if (exact_post_whiten_cf) {
          ++cf_cnt_total[ti];
          for (int c = 0; c < kEngramHeadDim; ++c) cf_sq_sum[ti][c] += static_cast<double>(pcf[c]) * static_cast<double>(pcf[c]);
        }
        // Head 0 (skip-bigram <- Q_cf) & Head 1 (surface-bigram <- Q_gen)
        c_base[r0] += 1u;
        c_base[r1] += 1u;
        double* d0 = s_base + static_cast<size_t>(r0) * kEngramHeadDim;
        double* d1 = s_base + static_cast<size_t>(r1) * kEngramHeadDim;
        for (int c = 0; c < kEngramHeadDim; ++c) {
          d0[c] += static_cast<double>(pcf[c]);
          d1[c] += static_cast<double>(pgn[c]);
        }
        if (pos >= 2u) {
          // Head 2 (skip-trigram <- Q_cf) & Head 3 (canonical-trigram <- Q_gen)
          c_base[r2] += 1u;
          c_base[r3] += 1u;
          double* d2 = s_base + static_cast<size_t>(r2) * kEngramHeadDim;
          double* d3 = s_base + static_cast<size_t>(r3) * kEngramHeadDim;
          for (int c = 0; c < kEngramHeadDim; ++c) {
            d2[c] += static_cast<double>(pcf[c]);
            d3[c] += static_cast<double>(pgn[c]);
          }
        }
      }
    }

    if ((di + 1) % 50 == 0 || di + 1 == p2_doc_indices.size()) {
      const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_p2).count();
      std::cerr << "[pass2] doc=" << (di + 1) << "/" << p2_doc_indices.size()
                << " muse_toks=" << p2_muse_toks
                << " gpu_toks=" << p2_gpu_toks
                << " cache_hits=" << p2_cache_hits
                << " dt=" << dt << "s"
                << " gpu_tps=" << (static_cast<double>(p2_gpu_toks) / std::max(1e-6, dt)) << "\n";
    }
  }
  if (p1_cache_ifs.is_open()) {
    p1_cache_ifs.close();
    std::error_code ec;
    fs::remove(p1_cache_path, ec);
  }

  // ---------------- Finalize tables & write engram_muse_v2.safetensors ----------------
  std::vector<TensorBlob> blobs;
  blobs.reserve(static_cast<size_t>(n_taps) + 1u);
  for (int32_t ti = 0; ti < n_taps; ++ti) {
    // Exact full-corpus per-dim whitening scale for Q_cf (Heads 0 & 2).
    std::vector<double> cf_scale(kEngramHeadDim, 1.0);
    {
      std::vector<double> pos_inv;
      std::vector<double> raw_inv(kEngramHeadDim, 0.0);
      const double denom_n = static_cast<double>(std::max<uint64_t>(1u, cf_cnt_total[ti]));
      for (int c = 0; c < kEngramHeadDim; ++c) {
        const double std_c = std::sqrt(cf_sq_sum[ti][c] / denom_n);
        if (std_c > 1e-6) {
          raw_inv[c] = 1.0 / std_c;
          pos_inv.push_back(raw_inv[c]);
        }
      }
      double med = 1.0;
      if (!pos_inv.empty()) {
        std::sort(pos_inv.begin(), pos_inv.end());
        med = pos_inv[pos_inv.size() / 2];
      }
      const double cap = std::min(100.0, 20.0 * med);
      double mn = 1e30, mx = 0.0;
      for (int c = 0; c < kEngramHeadDim; ++c) {
        cf_scale[c] = std::min(raw_inv[c], cap);
        if (cf_scale[c] > 0.0) {
          mn = std::min(mn, cf_scale[c]);
          mx = std::max(mx, cf_scale[c]);
        }
      }
      std::cerr << "[finalize] site engram.l" << engram_sites[ti]
                << " inv_std(Q_cf): min=" << mn << " med=" << med << " max=" << mx << "\n";
    }

    std::vector<uint16_t> bf16_tbl(rows_per_site * static_cast<size_t>(kEngramHeadDim), 0u);
    size_t head_filled[4]{};
    double sum_sq = 0.0;
    float max_abs = 0.0f;
    size_t non_finite = 0;
    for (int h = 0; h < kEngramHeads; ++h) {
      const bool is_cf_head = (h == 0 || h == 2);
      for (int32_t b = 0; b < buckets; ++b) {
        const size_t r = static_cast<size_t>(h) * static_cast<size_t>(buckets) + static_cast<size_t>(b);
        const uint32_t cnt = tbl_cnt[ti][r];
        if (cnt == 0u) continue;
        ++head_filled[h];
        const double denom = static_cast<double>(cnt) + shrink_k;
        const double* srow = tbl_sum[ti].data() + r * kEngramHeadDim;
        uint16_t* drow = bf16_tbl.data() + r * kEngramHeadDim;
        for (int c = 0; c < kEngramHeadDim; ++c) {
          double val = (srow[c] / denom) * (is_cf_head ? cf_scale[c] : 1.0);
          const float fv = static_cast<float>(val);
          if (!std::isfinite(fv)) {
            ++non_finite;
            drow[c] = 0u;
          } else {
            sum_sq += static_cast<double>(fv) * static_cast<double>(fv);
            max_abs = std::max(max_abs, std::fabs(fv));
            drow[c] = f32_to_bf16(fv);
          }
        }
      }
    }
    const size_t total_filled = head_filled[0] + head_filled[1] + head_filled[2] + head_filled[3];
    const double overall_pct = 100.0 * static_cast<double>(total_filled) / static_cast<double>(rows_per_site);
    const double rms = std::sqrt(sum_sq / std::max<size_t>(1u, total_filled * kEngramHeadDim));
    std::cerr << "[finalize] engram.l" << engram_sites[ti] << ".table:"
              << " h0=" << head_filled[0] << "(" << (100.0 * head_filled[0] / buckets) << "%)"
              << " h1=" << head_filled[1] << "(" << (100.0 * head_filled[1] / buckets) << "%)"
              << " h2=" << head_filled[2] << "(" << (100.0 * head_filled[2] / buckets) << "%)"
              << " h3=" << head_filled[3] << "(" << (100.0 * head_filled[3] / buckets) << "%)"
              << " overall=" << overall_pct << "% rms=" << rms
              << " max_abs=" << max_abs << " non_finite=" << non_finite << "\n";
    if (non_finite > 0) {
      std::cerr << "FATAL: non-finite values detected!\n";
      return 1;
    }

    TensorBlob tb{};
    tb.name = "engram.l" + std::to_string(engram_sites[ti]) + ".table";
    tb.dtype = "BF16";
    tb.shape = {static_cast<int64_t>(rows_per_site), kEngramHeadDim};
    tb.data.resize(bf16_tbl.size() * sizeof(uint16_t));
    std::memcpy(tb.data.data(), bf16_tbl.data(), tb.data.size());
    blobs.push_back(std::move(tb));
  }

  {
    TensorBlob cb{};
    cb.name = "engram.canon_id";
    cb.dtype = "I32";
    cb.shape = {static_cast<int64_t>(canon_id.size())};
    cb.data.resize(canon_id.size() * sizeof(int32_t));
    std::memcpy(cb.data.data(), canon_id.data(), cb.data.size());
    blobs.push_back(std::move(cb));
  }

  std::ostringstream meta;
  meta << "{\"schema\":\"nano.engram.v2\""
       << ",\"sites\":\"[" << site_spec << "]\""
       << ",\"muse_layers\":\"[" << tap_spec << "]\""
       << ",\"buckets\":\"" << buckets << "\""
       << ",\"heads\":\"" << kEngramHeads << "\""
       << ",\"head_dim\":\"" << kEngramHeadDim << "\""
       << ",\"shrink_k\":\"" << shrink_k << "\""
       << ",\"pairs\":\"" << use_pairs << "\""
       << ",\"svd_pairs\":\"" << svd_pair_indices.size() << "\""
       << ",\"singletons\":\"" << use_singletons << "\""
       << ",\"muse_tokens\":\"" << p2_muse_toks << "\""
       << ",\"nano_positions\":\"" << p2_nano_pos << "\""
       << ",\"teachers\":\"muse-glimmer-1.5-30b-fitq2\"}";

  if (!write_safetensors_atomic(out_path, meta.str(), blobs, err)) {
    std::cerr << "write failed: " << err << "\n";
    return 1;
  }
  const double total_p2 = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_p2).count();
  std::cout << "{\"ok\":true,\"out\":\"" << out_path << "\",\"bytes\":"
            << fs::file_size(out_path) << ",\"pairs\":" << use_pairs
            << ",\"svd_pairs\":" << svd_pair_indices.size()
            << ",\"muse_tokens\":" << p2_muse_toks
            << ",\"nano_positions\":" << p2_nano_pos
            << ",\"pass2_s\":" << total_p2 << "}\n";
  return 0;
}
