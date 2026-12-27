// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// A Mistral 5 ("nemochonk") checkpoint as a FITQ 2.0 folder: config.json, fitq_manifest.json and
// sharded safetensors. It answers the same questions as HearthGgufBundle (key/values and tensors
// under their GGUF names), so NemoChonkGgufLoader::bind holds the one binding of the architecture.
//
// FITQ rotates a matrix on both sides and keeps its parts in separate tensors. Each packed matrix
// becomes one FTQ2 blob (each expert set one FM2E version 2 blob), written straight into the place
// it will be served from. Format: Morrowmake FITQ 2.0, FORMAT.md (CC BY 4.0).

#pragma once

#include "kps/keel/muse_fitq2_kernels.hpp"
#include "kps/keel/nemochonk_gguf_loader.hpp"
#include "kps/keel/vellum_solospec.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#include <fcntl.h>
#include <unistd.h>

namespace kps::keel {

namespace nemochonk_fitq {

// A shard opened past the file cache. The weights are nearly as large as the machine's memory: read
// through a mapping, their file pages would be held beside the copy that is served.
class UncachedFile {
 public:
  explicit UncachedFile(const std::filesystem::path& path) : fd_(::open(path.c_str(), O_RDONLY | O_CLOEXEC)) {
#if defined(__APPLE__)
    if (fd_ >= 0) (void)::fcntl(fd_, F_NOCACHE, 1);
#endif
  }
  ~UncachedFile() {
    if (fd_ >= 0) ::close(fd_);
  }
  UncachedFile(const UncachedFile&) = delete;
  UncachedFile& operator=(const UncachedFile&) = delete;

  [[nodiscard]] bool read(void* dst, size_t n, uint64_t offset) const noexcept {
    auto* p = static_cast<uint8_t*>(dst);
    while (n > 0u) {
      const ssize_t got = ::pread(fd_, p, std::min<size_t>(n, 64u << 20u), static_cast<off_t>(offset));
      if (got <= 0) return false;
      p += got;
      n -= static_cast<size_t>(got);
      offset += static_cast<uint64_t>(got);
    }
    return true;
  }

 private:
  int fd_ = -1;
};

template <class Fn>
void parallel_for(size_t n, Fn&& fn) {
  const size_t n_thr = std::min<size_t>({n, 12u, std::max(1u, std::thread::hardware_concurrency())});
  if (n_thr <= 1u) {
    for (size_t i = 0; i < n; ++i) fn(i);
    return;
  }
  std::atomic<size_t> next{0};
  std::vector<std::thread> workers;
  workers.reserve(n_thr);
  for (size_t t = 0; t < n_thr; ++t) {
    workers.emplace_back([&] {
      for (size_t i = next.fetch_add(1u); i < n; i = next.fetch_add(1u)) fn(i);
    });
  }
  for (auto& w : workers) w.join();
}

// One `packed` record and where its parts lie.
struct PackedMatrix {
  const uint32_t* streams = nullptr;    // [cols/16][rows/16][tile_words], input-major (the mapping)
  const UncachedFile* file = nullptr;   // the same streams, read past the file cache
  uint64_t file_offset = 0;
  const float* s_row = nullptr;         // [rows]
  const uint32_t* out_signs = nullptr;  // [rows/32], null when the output side is not rotated
  const uint32_t* in_signs = nullptr;   // [cols/32]
  muse_fitq2::Fitq2TensorHeader hdr{};
  muse_fitq2::Fitq2BlobLayout lay{};

  void write(uint8_t* dst) const {
    std::memcpy(dst, &hdr, sizeof(hdr));
    const size_t tr = hdr.rows >> 4u, tc = hdr.cols >> 4u, tw = hdr.tile_words;
    auto* tiles = reinterpret_cast<uint32_t*>(dst + lay.tiles_off);
    std::vector<uint32_t> read(lay.tiles_bytes / sizeof(uint32_t));
    const uint32_t* src =
        (file && file->read(read.data(), lay.tiles_bytes, file_offset)) ? read.data() : streams;
    for (size_t rt = 0; rt < tr; ++rt) {
      for (size_t ct = 0; ct < tc; ++ct) {
        std::memcpy(tiles + (rt * tc + ct) * tw, src + (ct * tr + rt) * tw, tw * sizeof(uint32_t));
      }
    }
    std::memset(dst + lay.tiles_off + lay.tiles_bytes, 0, lay.scales_off - lay.tiles_off - lay.tiles_bytes);
    auto* s_eff = reinterpret_cast<float*>(dst + lay.scales_off);
    for (size_t r = 0; r < hdr.rows; ++r) s_eff[r] = hdr.unit_f32 * s_row[r];
    if (lay.suh_bytes) std::memcpy(dst + lay.suh_off, in_signs, lay.suh_bytes);
    if (lay.svh_bytes) std::memcpy(dst + lay.svh_off, out_signs, lay.svh_bytes);
  }
};

struct MatrixBytes final : DeferredTensorBytes {
  PackedMatrix m;
  void write(uint8_t* dst) const override { m.write(dst); }
};

struct ExpertsBytes final : DeferredTensorBytes {
  std::vector<PackedMatrix> experts;
  std::vector<uint8_t> head;  // "FM2E", version 2, count, then one Fm2eExpertEntry each
  size_t total_bytes = 0;

  void seal() {
    const uint32_t n = static_cast<uint32_t>(experts.size());
    const uint32_t ver = 2u;
    head.assign(16u + static_cast<size_t>(n) * sizeof(Fm2eExpertEntry), 0u);
    std::memcpy(head.data(), "FM2E", 4);
    std::memcpy(head.data() + 4, &ver, 4);
    std::memcpy(head.data() + 8, &n, 4);
    size_t off = head.size();
    for (uint32_t e = 0; e < n; ++e) {
      off = (off + 255u) & ~size_t{255u};
      const auto& m = experts[e];
      Fm2eExpertEntry ent{};
      ent.byte_offset = off;
      ent.byte_len = static_cast<uint32_t>(m.lay.total_bytes);
      ent.rows = m.hdr.rows;
      ent.cols = m.hdr.cols;
      ent.live_dim = is_w1 ? m.hdr.rows : m.hdr.cols;
      ent.code_id = m.hdr.code_id;
      std::memcpy(head.data() + 16u + static_cast<size_t>(e) * sizeof(ent), &ent, sizeof(ent));
      off += m.lay.total_bytes;
    }
    total_bytes = off;
  }

  void write(uint8_t* dst) const override {
    std::memcpy(dst, head.data(), head.size());
    parallel_for(experts.size(), [&](size_t e) {
      Fm2eExpertEntry ent{};
      std::memcpy(&ent, head.data() + 16u + e * sizeof(ent), sizeof(ent));
      experts[e].write(dst + ent.byte_offset);
    });
  }

  bool is_w1 = false;
};

// Packed MXFP4 experts (nibble pairs low-first, one E8M0 byte per 32) as GGUF MXFP4 blocks
// (the byte, then 16 bytes whose low nibbles are weights 0..15 and high nibbles 16..31).
struct Mxfp4ExpertsBytes final : DeferredTensorBytes {
  std::vector<std::pair<const uint8_t*, const uint8_t*>> experts;  // weight, weight_scale
  size_t blocks_per_expert = 0;

  void write(uint8_t* dst) const override {
    parallel_for(experts.size(), [&](size_t e) {
      const uint8_t* w = experts[e].first;
      const uint8_t* sc = experts[e].second;
      uint8_t* out = dst + e * blocks_per_expert * 17u;
      for (size_t b = 0; b < blocks_per_expert; ++b, w += 16, out += 17) {
        out[0] = sc[b];
        for (int j = 0; j < 8; ++j) {
          const uint8_t lo = w[j], hi = w[j + 8];
          out[1 + 2 * j] = static_cast<uint8_t>((lo & 15u) | ((hi & 15u) << 4u));
          out[2 + 2 * j] = static_cast<uint8_t>((lo >> 4u) | (hi & 0xF0u));
        }
      }
    });
  }
};

}  // namespace nemochonk_fitq

class NemoChonkFitqFolder {
 public:
  static bool is_folder(const std::filesystem::path& path) {
    std::error_code ec;
    return std::filesystem::is_directory(path, ec) &&
           std::filesystem::exists(path / "fitq_manifest.json", ec);
  }

  static std::unique_ptr<NemoChonkFitqFolder> open(const std::filesystem::path& dir) {
    std::unique_ptr<NemoChonkFitqFolder> f(new NemoChonkFitqFolder());
    f->read(dir);
    return f;
  }

  // Writes every deferred blob out in host memory, for a reader that walks the bytes itself.
  void materialize() {
    for (auto& [name, tv] : tensors_) {
      if (!tv.deferred) continue;
      blobs_.emplace_back(tv.n_bytes);
      tv.deferred->write(blobs_.back().data());
      tv.data = blobs_.back().data();
      tv.deferred = nullptr;
    }
  }

  // What NemoChonkGgufLoader::bind asks of a bundle.
  [[nodiscard]] const NemoChonkFitqFolder& primary() const noexcept { return *this; }
  [[nodiscard]] uint32_t shard_count() const noexcept { return static_cast<uint32_t>(shards_.size()); }
  [[nodiscard]] std::optional<std::string_view> kv_string(std::string_view key) const {
    const auto it = strings_.find(std::string(key));
    return it == strings_.end() ? std::nullopt : std::optional<std::string_view>(it->second);
  }
  [[nodiscard]] std::optional<double> kv_f64(std::string_view key) const {
    const auto it = numbers_.find(std::string(key));
    return it == numbers_.end() ? std::nullopt : std::optional<double>(it->second);
  }
  [[nodiscard]] std::optional<uint64_t> kv_u64(std::string_view key) const {
    const auto v = kv_f64(key);
    return (v && *v >= 0.0) ? std::optional<uint64_t>(static_cast<uint64_t>(*v)) : std::nullopt;
  }
  [[nodiscard]] const GgufTensorView* find_tensor(std::string_view name) const {
    const auto it = tensors_.find(std::string(name));
    return it == tensors_.end() ? nullptr : &it->second;
  }

 private:
  using Json = solospec::JsonValue;
  using StTensor = solospec::SafetensorsTensorView;
  static constexpr const char* kArch = "nemochonk.";

  [[noreturn]] static void fail(const std::string& why) {
    throw std::runtime_error("FITQ folder: " + why);
  }

  static Json read_json(const std::filesystem::path& p) {
    std::ifstream in(p, std::ios::binary);
    if (!in) fail("cannot open " + p.string());
    const std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    Json root;
    std::string err;
    if (!solospec::parse_json(text, root, err)) fail(p.filename().string() + ": " + err);
    return root;
  }

  static const Json& member(const Json& obj, std::string_view key) {
    const auto* v = obj.find(key);
    if (!v) fail("missing key '" + std::string(key) + "'");
    return *v;
  }
  static double num(const Json& obj, std::string_view key) {
    const auto v = member(obj, key).as_double();
    if (!v) fail("key '" + std::string(key) + "' is not a number");
    return *v;
  }
  static uint32_t u32(const Json& obj, std::string_view key) { return static_cast<uint32_t>(num(obj, key)); }
  static std::string str(const Json& obj, std::string_view key) {
    const auto v = member(obj, key).as_string();
    if (!v) fail("key '" + std::string(key) + "' is not a string");
    return std::string(*v);
  }

  struct Part {
    const StTensor* tensor = nullptr;
    const nemochonk_fitq::UncachedFile* file = nullptr;
    uint64_t file_offset = 0;
  };

  const Part& located(const std::string& name) const {
    const auto it = parts_.find(name);
    if (it == parts_.end()) fail("missing tensor '" + name + "'");
    return it->second;
  }
  const StTensor& part(const std::string& name) const { return *located(name).tensor; }

  static std::vector<float> floats(const StTensor& t) {
    std::vector<float> out;
    if (t.dtype == solospec::SafetensorsDtype::F32) {
      out.resize(t.n_bytes() / 4u);
      std::memcpy(out.data(), t.data, t.n_bytes());
    } else if (t.dtype == solospec::SafetensorsDtype::BF16) {
      out.resize(t.n_bytes() / 2u);
      for (size_t i = 0; i < out.size(); ++i) {
        uint16_t h;
        std::memcpy(&h, t.data + 2u * i, 2u);
        const uint32_t w = static_cast<uint32_t>(h) << 16u;
        std::memcpy(&out[i], &w, 4u);
      }
    } else {
      fail("tensor '" + t.name + "' is neither F32 nor BF16");
    }
    return out;
  }

  // ----- tensors under their GGUF names -----

  void put_floats(const std::string& name, std::vector<uint64_t> ne, std::vector<float> v) {
    owned_.push_back(std::move(v));
    GgufTensorView tv{};
    tv.name = name;
    tv.format = VellumQuantFormat::F32;
    tv.raw_type_id = 0u;
    tv.n_dims = static_cast<uint32_t>(ne.size());
    for (size_t i = 0; i < ne.size(); ++i) tv.ne[i] = ne[i];
    tv.data = reinterpret_cast<const uint8_t*>(owned_.back().data());
    tv.n_bytes = owned_.back().size() * sizeof(float);
    size_t n = 1;
    for (const auto d : ne) n *= static_cast<size_t>(d);
    if (n != owned_.back().size()) fail("tensor '" + name + "' has an unexpected size");
    tensors_[name] = std::move(tv);
  }

  void put_vec(const std::string& name, const std::string& src) {
    auto v = floats(part(src));
    const uint64_t n = v.size();
    put_floats(name, {n}, std::move(v));
  }

  void put_exact_matrix(const std::string& name, const std::string& src) {
    const auto& t = part(src);
    if (t.shape.size() != 2u || t.dtype != solospec::SafetensorsDtype::BF16) {
      fail("tensor '" + src + "' is not a BF16 matrix");
    }
    GgufTensorView tv{};
    tv.name = name;
    tv.format = VellumQuantFormat::BF16;
    tv.raw_type_id = 30u;
    tv.n_dims = 2u;
    tv.ne[0] = static_cast<uint64_t>(t.shape[1]);
    tv.ne[1] = static_cast<uint64_t>(t.shape[0]);
    tv.data = t.data;
    tv.n_bytes = t.n_bytes();
    tensors_[name] = std::move(tv);
  }

  nemochonk_fitq::PackedMatrix packed(const std::string& src, uint32_t out_remap) const {
    const auto* rec = manifest_tensors_->find(src);
    if (!rec) fail("the manifest has no record for '" + src + "'");
    if (str(*rec, "kind") != "packed" || str(*rec, "tile_order") != "input_major") {
      fail("'" + src + "' is not a packed input-major matrix");
    }
    const auto* shape = member(*rec, "shape").as_array();
    if (!shape || shape->size() != 2u) fail("'" + src + "' has no matrix shape");

    nemochonk_fitq::PackedMatrix m{};
    auto& h = m.hdr;
    std::memcpy(h.magic, "FTQ2", 4);
    const std::string code = str(*rec, "code");
    if (code == "fq3p5") {
      h.code_id = static_cast<uint8_t>(muse_fitq2::Fitq2CodeId::T3P5);
      h.centre_f32 = muse_fitq2::kSplitT3P5Centre;
    } else if (code == "fq5") {
      h.code_id = static_cast<uint8_t>(muse_fitq2::Fitq2CodeId::Fq5);
      h.centre_f32 = muse_fitq2::kFq5Centre;
    } else if (code == "fq6") {
      h.code_id = static_cast<uint8_t>(muse_fitq2::Fitq2CodeId::Fq6);
      h.centre_f32 = muse_fitq2::kFq6Centre;
    } else {
      fail("'" + src + "' is in code " + code + ", which has no decoder here (fq3p5, fq5 and fq6 have)");
    }
    h.kS = muse_fitq2::expected_ks(h.code_id);
    h.L = muse_fitq2::expected_L(h.code_id);
    h.tile_words = muse_fitq2::expected_tile_words(h.code_id);
    h.rows = static_cast<uint32_t>((*shape)[0].as_double().value_or(0.0));
    h.cols = static_cast<uint32_t>((*shape)[1].as_double().value_or(0.0));
    h.unit_f32 = static_cast<float>(num(*rec, "unit"));
    h.out_remap = out_remap;
    const uint32_t rot_in = u32(*rec, "rot_in"), rot_out = u32(*rec, "rot_out");
    if (rot_in != 128u || (rot_out != 128u && rot_out != 1u)) {
      fail("'" + src + "' is rotated in blocks of " + std::to_string(rot_in) + " by " +
           std::to_string(rot_out) + "; only 128 by 128 and 128 by 1 are served");
    }
    h.flags = muse_fitq2::kFitq2FlagHasSuhHad128;
    if (rot_out == 128u) h.flags |= muse_fitq2::kFitq2FlagHasSvhHad128;
    if (!muse_fitq2::parse_fitq2_header_any(
            reinterpret_cast<const uint8_t*>(&h), SIZE_MAX, m.hdr, m.lay)) {
      fail("'" + src + "' has a shape this format cannot hold");
    }

    const auto& parts = member(*rec, "parts");
    auto bytes_of = [&](const std::string& name, size_t want) -> const uint8_t* {
      const auto& t = part(name);
      if (t.n_bytes() != want) fail("tensor '" + name + "' has an unexpected size");
      return t.data;
    };
    const std::string streams = str(parts, "streams");
    m.streams = reinterpret_cast<const uint32_t*>(bytes_of(streams, m.lay.tiles_bytes));
    m.file = located(streams).file;
    m.file_offset = located(streams).file_offset;
    m.s_row = reinterpret_cast<const float*>(bytes_of(str(parts, "s_row"), m.lay.scales_bytes));
    if (rot_out == 128u) {
      m.out_signs = reinterpret_cast<const uint32_t*>(bytes_of(str(parts, "out_signs"), m.lay.svh_bytes));
    }
    const std::string sign_in = str(*rec, "sign_in");
    const auto* srec = manifest_tensors_->find(sign_in);
    if (!srec || u32(*srec, "n") != h.cols || u32(*srec, "block") != 128u) {
      fail("'" + src + "' names an input sign vector that does not fit it");
    }
    m.in_signs = reinterpret_cast<const uint32_t*>(bytes_of(str(member(*srec, "parts"), "bits"), m.lay.suh_bytes));
    return m;
  }

  GgufTensorView blob_view(const std::string& name, const uint8_t* head, size_t n_bytes,
                           const DeferredTensorBytes* deferred, uint32_t raw_type) const {
    GgufTensorView tv{};
    tv.name = name;
    tv.raw_type_id = raw_type;
    tv.data = head;
    tv.n_bytes = n_bytes;
    tv.deferred = deferred;
    return tv;
  }

  // A matrix that FITQ packed, or one the converter left as it was.
  void put_matrix(const std::string& name, const std::string& src, uint32_t out_remap = 0u) {
    const auto* rec = manifest_tensors_->find(src);
    if (rec && str(*rec, "kind") == "exact") {
      if (out_remap != 0u) fail("'" + src + "' needs a row order that an exact matrix does not carry");
      put_exact_matrix(name, src);
      return;
    }
    auto d = std::make_unique<nemochonk_fitq::MatrixBytes>();
    d->m = packed(src, out_remap);
    auto tv = blob_view(name, reinterpret_cast<const uint8_t*>(&d->m.hdr), d->m.lay.total_bytes, d.get(), 24u);
    tv.n_dims = 2u;
    tv.ne[0] = d->m.hdr.cols;
    tv.ne[1] = d->m.hdr.rows;
    tensors_[name] = std::move(tv);
    deferred_.push_back(std::move(d));
  }

  void put_experts(const std::string& name, const std::string& prefix, const char* leaf, uint32_t n, bool is_w1) {
    auto d = std::make_unique<nemochonk_fitq::ExpertsBytes>();
    d->is_w1 = is_w1;
    d->experts.reserve(n);
    for (uint32_t e = 0; e < n; ++e) {
      d->experts.push_back(packed(prefix + std::to_string(e) + leaf, 0u));
      if (d->experts.back().lay.svh_bytes == 0u) fail("'" + name + "' has an expert without output signs");
    }
    d->seal();
    tensors_[name] = blob_view(name, d->head.data(), d->total_bytes, d.get(), 24u);
    deferred_.push_back(std::move(d));
  }

  void put_mxfp4_experts(const std::string& name, const std::string& prefix, const char* leaf, uint32_t n) {
    auto d = std::make_unique<nemochonk_fitq::Mxfp4ExpertsBytes>();
    uint64_t rows = 0, cols = 0;
    for (uint32_t e = 0; e < n; ++e) {
      const std::string base = prefix + std::to_string(e) + leaf;
      const auto& w = part(base);
      const auto& s = part(base + "_scale");
      if (w.shape.size() != 2u || s.shape.size() != 2u || w.dtype != solospec::SafetensorsDtype::U8 ||
          s.dtype != solospec::SafetensorsDtype::U8 || s.shape[1] * 16 != w.shape[1] || s.shape[0] != w.shape[0] ||
          (e > 0u && (static_cast<uint64_t>(w.shape[0]) != rows || static_cast<uint64_t>(w.shape[1]) * 2u != cols))) {
        fail("'" + base + "' is not a packed MXFP4 expert like its peers");
      }
      rows = static_cast<uint64_t>(w.shape[0]);
      cols = static_cast<uint64_t>(w.shape[1]) * 2u;
      d->experts.emplace_back(w.data, s.data);
    }
    d->blocks_per_expert = static_cast<size_t>(rows * cols / 32u);
    auto tv = blob_view(name, d->experts.front().first, d->blocks_per_expert * 17u * n, d.get(), 39u);
    tv.format = VellumQuantFormat::MXFP4;
    tv.n_dims = 3u;
    tv.ne[0] = cols;
    tv.ne[1] = rows;
    tv.ne[2] = n;
    tensors_[name] = std::move(tv);
    deferred_.push_back(std::move(d));
  }

  // ----- the architecture's own transforms -----

  static float sigmoid(float x) noexcept { return 1.0f / (1.0f + std::exp(-x)); }

  void put_reader(const std::string& name, const std::string& src) {
    auto v = floats(part(src));
    for (auto& x : v) x = sigmoid(x);
    const uint64_t n = v.size();
    put_floats(name, {n}, std::move(v));
  }

  void put_connection(const std::string& p, const char* side, const std::string& src) {
    put_reader(p + "hc_" + side + "_read.weight", src + ".reader.read_logit");
    auto w = floats(part(src + ".writer.write_logit"));
    for (auto& x : w) x = 2.0f * sigmoid(x);
    const auto keep = floats(part(src + ".writer.discount.retention_logit"));
    const size_t n = keep.size();
    std::vector<float> mix(n * n, 0.0f);
    for (size_t i = 0; i < n; ++i) mix[i * n + i] = 1.0f - max_forget_ * (1.0f - sigmoid(keep[i]));
    put_floats(p + "hc_" + side + "_write.weight", {w.size()}, std::move(w));
    put_floats(p + "hc_" + side + "_mix.weight", {n, n}, std::move(mix));
  }

  // [heads][groups][inner] rows as [groups][heads][inner].
  std::vector<float> groups_first(const std::vector<float>& v, size_t inner) const {
    const size_t rows = static_cast<size_t>(gdp_heads_) * gdp_groups_ * inner;
    const size_t width = v.size() / rows;
    const uint32_t remap = (gdp_groups_ << 16u) | static_cast<uint32_t>(inner);
    std::vector<float> out(v.size());
    for (size_t r = 0; r < rows; ++r) {
      const size_t to = (inner == 1u)
                            ? (r % gdp_groups_) * gdp_heads_ + r / gdp_groups_
                            : muse_fitq2::fitq2_remap_row(static_cast<uint32_t>(r), static_cast<uint32_t>(rows), remap);
      std::memcpy(out.data() + to * width, v.data() + r * width, width * sizeof(float));
    }
    return out;
  }

  void put_gdp(const std::string& p, const std::string& a) {
    const uint32_t g = gdp_groups_ << 16u;
    put_matrix(p + "attn_q.weight", a + "wq.weight");
    put_matrix(p + "attn_k.weight", a + "wk.weight", g | gdp_qk_dim_);
    put_matrix(p + "attn_v.weight", a + "wv.weight", g | gdp_v_dim_);
    put_matrix(p + "attn_output.weight", a + "wo.weight");
    put_matrix(p + "attn_gate.weight", a + "wo_gate.weight");
    put_exact_matrix(p + "ssm_alpha.weight", a + "w_decay.weight");
    const auto& beta = part(a + "w_beta.weight");
    put_floats(p + "ssm_beta.weight", {static_cast<uint64_t>(beta.shape.at(1)), static_cast<uint64_t>(beta.shape.at(0))},
               groups_first(floats(beta), 1u));
    auto conv = floats(part(a + "q_conv1d.weight"));
    for (const auto& [leaf, inner] : {std::pair<const char*, uint32_t>{"k_conv1d.weight", gdp_qk_dim_},
                                      std::pair<const char*, uint32_t>{"v_conv1d.weight", gdp_v_dim_}}) {
      const auto c = groups_first(floats(part(a + leaf)), inner);
      conv.insert(conv.end(), c.begin(), c.end());
    }
    const uint64_t taps = gdp_conv_k_;
    const uint64_t channels = conv.size() / taps;
    put_floats(p + "ssm_conv1d.weight", {taps, channels}, std::move(conv));
    auto a_log = floats(part(a + "decay.A_log"));
    for (auto& x : a_log) x = -std::exp(x);
    const uint64_t nh = a_log.size();
    put_floats(p + "ssm_a.weight", {nh}, std::move(a_log));
    put_vec(p + "ssm_dt.bias", a + "decay.dt_bias");
    put_vec(p + "ssm_norm.weight", a + "o_norm.weight");
  }

  void put_dsa(const std::string& p, const std::string& a) {
    put_matrix(p + "attn_q.weight", a + "wq.weight");
    put_matrix(p + "attn_k.weight", a + "wk.weight");
    put_matrix(p + "attn_v.weight", a + "wv.weight");
    put_matrix(p + "attn_output.weight", a + "wo.weight");
    put_matrix(p + "indexer.attn_q_b.weight", a + "indexer.wq_b.weight");
    put_exact_matrix(p + "indexer.attn_k.weight", a + "indexer.wk.weight");
    put_exact_matrix(p + "indexer.proj.weight", a + "indexer.weights_proj.weight");
    put_vec(p + "indexer.q_norm.weight", a + "indexer.q_input_norm.weight");
    put_vec(p + "indexer.q_norm.bias", a + "indexer.q_input_norm.bias");
    put_vec(p + "indexer.k_norm.weight", a + "indexer.k_norm.weight");
    put_vec(p + "indexer.k_norm.bias", a + "indexer.k_norm.bias");
  }

  void put_moe(const std::string& p, const std::string& l, bool mxfp4_experts) {
    put_vec(p + "ffn_norm.weight", l + "ffn_norm.weight");
    put_exact_matrix(p + "ffn_gate_inp.weight", l + "gate.weight");
    put_vec(p + "exp_probs_b.bias", l + "router_biases");
    put_matrix(p + "ffn_latent_down.weight", l + "routed_expert_down_proj.weight");
    put_vec(p + "ffn_routed_norm.weight", l + "routed_expert_norm.weight");
    put_matrix(p + "ffn_latent_up.weight", l + "routed_expert_up_proj.weight");
    put_matrix(p + "ffn_up_shexp.weight", l + "shared_experts.w1.weight");
    put_matrix(p + "ffn_down_shexp.weight", l + "shared_experts.w2.weight");
    if (parts_.count(l + "shortcut_moe_pre_norm.weight")) {
      put_vec(p + "ffn_pre_exp_norm.weight", l + "shortcut_moe_pre_norm.weight");
      if (parts_.count(l + "shortcut_moe_reader.read_logit")) {
        put_reader(p + "hc_moe_read.weight", l + "shortcut_moe_reader.read_logit");
      }
    }
    const std::string x = l + "experts.";
    if (mxfp4_experts) {
      put_mxfp4_experts(p + "ffn_up_exps.weight", x, ".w1.weight", n_experts_);
      put_mxfp4_experts(p + "ffn_down_exps.weight", x, ".w2.weight", n_experts_);
    } else {
      put_experts(p + "ffn_up_exps.weight", x, ".gate_up", n_experts_, /*is_w1=*/true);
      put_experts(p + "ffn_down_exps.weight", x, ".down", n_experts_, /*is_w1=*/false);
    }
  }

  void read_config(const Json& c) {
    if (str(c, "model_type") != "mistral_large5") fail("model_type is not mistral_large5");
    const auto& q = member(c, "quantization_config");
    if (str(q, "quant_method") != "fitq" || str(q, "version").rfind("2.", 0) != 0) {
      fail("quantization_config is not FITQ 2.x");
    }
    strings_["general.architecture"] = "nemochonk";
    strings_[std::string(kArch) + "router_bias_space"] = str(c, "router_bias_space");
    if (str(c, "router_bias_space") != "logit" && str(c, "router_bias_space") != "score") {
      fail("router_bias_space '" + str(c, "router_bias_space") + "' is not known");
    }
    auto set = [&](const char* key, double v) { numbers_[std::string(kArch) + key] = v; };
    const auto copy = [&](const char* key, const char* from) { set(key, num(c, from)); };
    copy("embedding_length", "hidden_size");
    copy("context_length", "max_position_embeddings");
    copy("attention.head_count", "num_attention_heads");
    copy("attention.head_count_kv", "num_key_value_heads");
    copy("attention.key_length", "head_dim");
    copy("attention.layer_norm_rms_epsilon", "rms_norm_eps");
    copy("attention.layer_norm_epsilon", "indexer_norm_eps");
    copy("attention.indexer.head_count", "index_n_heads");
    copy("attention.indexer.key_length", "index_head_dim");
    copy("attention.indexer.top_k", "index_topk");
    copy("hyper_connection.count", "num_residual_streams");
    copy("ssm.group_count", "linear_num_key_heads");
    copy("ssm.time_step_rank", "linear_num_value_heads");
    copy("ssm.state_size", "linear_key_head_dim");
    copy("ssm.conv_kernel", "linear_conv_kernel_dim");
    set("ssm.inner_size", num(c, "linear_num_value_heads") * num(c, "linear_value_head_dim"));
    copy("expert_count", "n_routed_experts");
    copy("expert_used_count", "num_experts_per_tok");
    copy("expert_shared_count", "n_shared_experts");
    copy("moe_latent_size", "moe_latent_size");
    copy("expert_weights_scale", "routed_scaling_factor");
    copy("ffn_activation_clamp", "activation_tanh_clamp_scale");
    if (const auto* lb = c.find("linear_decay_lower_bound"); lb && lb->as_double()) {
      set("ssm.decay_min", *lb->as_double());
    }
    gdp_heads_ = u32(c, "linear_num_key_heads");
    gdp_groups_ = u32(c, "linear_num_householder");
    gdp_qk_dim_ = u32(c, "linear_key_head_dim");
    gdp_v_dim_ = u32(c, "linear_value_head_dim");
    gdp_conv_k_ = u32(c, "linear_conv_kernel_dim");
    n_experts_ = u32(c, "n_routed_experts");
    max_forget_ = static_cast<float>(num(c, "wide_residual_max_forget"));
    if (gdp_heads_ == 0u || gdp_groups_ == 0u || gdp_heads_ != u32(c, "linear_num_value_heads")) {
      fail("the linear-attention head counts do not fit together");
    }
  }

  void read(const std::filesystem::path& dir) {
    const Json config = read_json(dir / "config.json");
    const Json manifest = read_json(dir / "fitq_manifest.json");
    read_config(config);

    if (str(manifest, "format") != "FITQ" || num(manifest, "version") != 2.0 ||
        str(manifest, "tile_order") != "input_major") {
      fail("fitq_manifest.json is not container version 2, input-major");
    }
    const auto& meta = member(manifest, "meta");
    if (!member(meta, "partial").is_null()) fail("the checkpoint is partial");
    if (const auto* t = meta.find("trim"); t && !t->is_null()) fail("the checkpoint is trimmed");
    if (const auto* f = meta.find("required_features"); f && f->as_array() && !f->as_array()->empty()) {
      fail("the checkpoint requires a feature this reader does not have");
    }
    manifest_tensors_ = &member(manifest, "tensors");

    const auto* shard_list = member(meta, "shards").as_array();
    if (!shard_list || shard_list->empty()) fail("the manifest lists no shards");
    shards_.resize(shard_list->size());
    for (size_t i = 0; i < shard_list->size(); ++i) {
      const auto& s = (*shard_list)[i];
      const std::string file = str(s, "file");
      if (file.empty() || file.find('/') != std::string::npos) fail("a shard has an unsafe name");
      const auto path = dir / file;
      std::error_code ec;
      const auto size = std::filesystem::file_size(path, ec);
      if (ec || static_cast<double>(size) != num(s, "bytes")) {
        fail("shard " + file + " is missing or not its full size");
      }
      std::string err;
      if (!solospec::SafetensorsView::open(path.string(), shards_[i], err)) fail(err);
      files_.push_back(std::make_unique<nemochonk_fitq::UncachedFile>(path));
      for (const auto& t : shards_[i].tensors()) {
        if (t.name.rfind("__fitq_", 0) == 0) continue;
        const uint64_t at = 8u + shards_[i].header_bytes() + t.data_offset_begin;
        if (!parts_.emplace(t.name, Part{&t, files_.back().get(), at}).second) {
          fail("tensor '" + t.name + "' is in two shards");
        }
      }
    }

    put_exact_matrix("token_embd.weight", "tok_embeddings.weight");
    put_vec("output_norm.weight", "norm.weight");
    put_matrix("output.weight", "output.weight");
    put_reader("hc_head_read.weight", "wide_residual_readout.read_logit");

    const auto* types = member(config, "layer_types").as_array();
    const auto* ids = member(config, "checkpoint_layer_ids").as_array();
    if (!types || !ids || types->size() != ids->size()) fail("layer_types and checkpoint_layer_ids differ in length");
    int32_t block = -1;
    bool block_has_ffn = true;
    for (size_t i = 0; i < types->size(); ++i) {
      const std::string type((*types)[i].as_string().value_or(""));
      const std::string l = "layers." + std::to_string((*ids)[i].as_i64().value_or(-1)) + ".";
      if (type == "dense_ffn") {
        if (block < 0 || block_has_ffn) fail("a dense layer has no attention layer before it");
        const std::string p = "blk." + std::to_string(block) + ".";
        put_connection(p, "ffn", l + "ffn_connection");
        put_vec(p + "ffn_norm.weight", l + "ffn_norm.weight");
        put_matrix(p + "ffn_up.weight", l + "ffn.ffn.w1.weight");
        put_matrix(p + "ffn_down.weight", l + "ffn.ffn.w2.weight");
        block_has_ffn = true;
        continue;
      }
      const bool gdp = (type == "gdp_only" || type == "gdp_moe");
      const bool moe = (type == "gdp_moe" || type == "dsa_moe");
      if (!gdp && !moe) fail("layer type '" + type + "' is not known");
      const std::string p = "blk." + std::to_string(++block) + ".";
      put_connection(p, "attn", l + "attention_connection");
      put_vec(p + "attn_norm.weight", l + "attention_norm.weight");
      if (gdp) put_gdp(p, l + "attention.");
      else put_dsa(p, l + "attention.");
      if (moe) {
        put_connection(p, "ffn", l + "ffn_connection");
        put_moe(p, l, /*mxfp4_experts=*/false);
      }
      block_has_ffn = moe;
    }
    int32_t n_mtp = 0;
    if (parts_.count("mtp_linear.weight")) {
      n_mtp = 1;
      const std::string p = "blk." + std::to_string(++block) + ".";
      const std::string l = "mtp_layers.0.";
      put_vec(p + "attn_norm.weight", l + "attention_norm.weight");
      put_dsa(p, l + "attention.");
      put_moe(p, l, /*mxfp4_experts=*/true);
      put_matrix(p + "nextn.eh_proj.weight", "mtp_linear.weight");
      put_vec(p + "nextn.enorm.weight", "mtp_norm_e.weight");
      put_vec(p + "nextn.hnorm.weight", "mtp_norm_h.weight");
      put_vec(p + "nextn.shared_head_norm.weight", "mtp_norm.weight");
    }
    numbers_[std::string(kArch) + "block_count"] = block + 1;
    numbers_[std::string(kArch) + "nextn_predict_layers"] = n_mtp;
    manifest_tensors_ = nullptr;
  }

  std::unordered_map<std::string, std::string> strings_;
  std::unordered_map<std::string, double> numbers_;
  std::unordered_map<std::string, GgufTensorView> tensors_;
  std::vector<solospec::SafetensorsView> shards_;
  std::vector<std::unique_ptr<nemochonk_fitq::UncachedFile>> files_;
  std::unordered_map<std::string, Part> parts_;
  std::deque<std::vector<float>> owned_;
  std::deque<std::vector<uint8_t>> blobs_;
  std::vector<std::unique_ptr<DeferredTensorBytes>> deferred_;
  const Json* manifest_tensors_ = nullptr;  // only while read() runs
  uint32_t gdp_heads_ = 0, gdp_groups_ = 0, gdp_qk_dim_ = 0, gdp_v_dim_ = 0, gdp_conv_k_ = 0;
  uint32_t n_experts_ = 0;
  float max_forget_ = 0.1f;
};

}  // namespace kps::keel
