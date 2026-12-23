// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "kps/keel/catalyst_aql_runtime.hpp"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <vector>

namespace kps::keel::catalyst {

// Layer-major paged K/V (2-plane) or single-plane (1-plane, e.g., sparse indexer K).
// Page IDs are shared across visits/layers, so one band maps the same interval in
// every layer on every plane. Parent VA reservations never move, keeping shader ABI
// and pre-baked AQL rings intact. Only the execution owner may change mappings,
// between completed GPU submissions.
template <class Runtime, class Buffer>
class DeviceKvBands {
 public:
  static constexpr size_t pages_per_band = 512;

  static constexpr bool valid_alignment(size_t pages, size_t page_bytes,
                                        size_t band_pages) noexcept {
    if (!pages || !page_bytes || !band_pages) return false;
    if (page_bytes % 4096 == 0) return true;
    return ((band_pages * page_bytes) % 4096 == 0) && (pages % band_pages == 0);
  }

  bool init(Runtime& rt, Buffer& keys, Buffer& values, size_t visits,
            size_t pages, size_t page_bytes, std::string& err,
            size_t band_pages = pages_per_band) {
    if (rt_ || !visits || !valid_alignment(pages, page_bytes, band_pages) ||
        pages > SIZE_MAX / page_bytes || visits > SIZE_MAX / (pages * page_bytes) / 2) {
      err = "invalid elastic KV geometry";
      return false;
    }
    const size_t bytes = visits * pages * page_bytes;
    if (!rt.reserve_gpu_range(bytes, keys, err)) return false;
    if (!rt.reserve_gpu_range(bytes, values, err)) {
      rt.free_buffer(keys);
      return false;
    }
    rt_ = &rt;
    planes_[0] = &keys;
    planes_[1] = &values;
    n_planes_ = 2;
    visits_ = visits;
    pages_ = pages;
    page_bytes_ = page_bytes;
    band_pages_ = band_pages;
    bands_.resize((pages + band_pages_ - 1) / band_pages_);
    for (auto& b : bands_) b.buffers.resize(2 * visits);
    return true;
  }

  bool init(Runtime& rt, Buffer& plane, size_t visits,
            size_t pages, size_t page_bytes, std::string& err,
            size_t band_pages = pages_per_band) {
    if (rt_ || !visits || !valid_alignment(pages, page_bytes, band_pages) ||
        pages > SIZE_MAX / page_bytes || visits > SIZE_MAX / (pages * page_bytes)) {
      err = "invalid elastic KV geometry";
      return false;
    }
    const size_t bytes = visits * pages * page_bytes;
    if (!rt.reserve_gpu_range(bytes, plane, err)) return false;
    rt_ = &rt;
    planes_[0] = &plane;
    planes_[1] = nullptr;
    n_planes_ = 1;
    visits_ = visits;
    pages_ = pages;
    page_bytes_ = page_bytes;
    band_pages_ = band_pages;
    bands_.resize((pages + band_pages_ - 1) / band_pages_);
    for (auto& b : bands_) b.buffers.resize(visits);
    return true;
  }

  bool acquire(size_t page, std::string& err) {
    if (!rt_ || page >= pages_) {
      err = "KV page outside reservation";
      return false;
    }
    auto& b = bands_[page / band_pages_];
    if (!b.refs) {
      const size_t start = page - page % band_pages_;
      const size_t bytes = std::min(band_pages_, pages_ - start) * page_bytes_;
      const KfdMemKind band_kind =
          (visits_ > 1u) ? KfdMemKind::DeviceLocal : KfdMemKind::CoherentData;
      for (size_t i = 0; i < b.buffers.size(); ++i) {
        const size_t off = ((i / n_planes_) * pages_ + start) * page_bytes_;
        if (!rt_->back_gpu_range(*planes_[i % n_planes_], off, bytes, b.buffers[i], err, band_kind)) {
          for (auto& bo : b.buffers) rt_->free_buffer(bo);
          return false;
        }
      }
      resident_ += bytes * b.buffers.size();
    }
    ++b.refs;
    return true;
  }

  void release(size_t page) noexcept {
    if (!rt_ || page >= pages_) return;
    auto& b = bands_[page / band_pages_];
    if (b.refs > 0 && --b.refs == 0) unmap(b);
  }

  // Used by single-visit, flat page tables after the execution fence.
  uint8_t* page_alias(size_t page, size_t plane, std::string& err) {
    if (!rt_ || visits_ != 1 || plane >= n_planes_ || page >= pages_ ||
        !bands_[page / band_pages_].refs) {
      err = "KV alias requires a resident flat page";
      return nullptr;
    }
    auto& bo = bands_[page / band_pages_].buffers[plane];
    if (!rt_->map_band_alias(bo, err)) return nullptr;
    return bo.cpu_bytes() + (page % band_pages_) * page_bytes_;
  }

  size_t resident_bytes() const noexcept { return resident_.load(); }
  size_t reserved_bytes() const noexcept { return n_planes_ * visits_ * pages_ * page_bytes_; }

  // Reservation owners free the parent VA ranges after all bands retire.
  void shutdown() noexcept {
    for (auto& b : bands_) {
      if (b.refs) unmap(b);
    }
    bands_.clear();
    rt_ = nullptr;
    planes_[0] = nullptr;
    planes_[1] = nullptr;
    n_planes_ = 0;
    visits_ = 0;
    pages_ = 0;
    page_bytes_ = 0;
    band_pages_ = pages_per_band;
  }

 private:
  struct Band {
    size_t refs = 0;
    std::vector<Buffer> buffers;
  };
  void unmap(Band& b) noexcept {
    if (b.buffers.empty()) return;
    const size_t bytes = b.buffers.front().size * b.buffers.size();
    for (auto& bo : b.buffers) rt_->free_buffer(bo);
    resident_ -= bytes;
  }
  Runtime* rt_ = nullptr;
  Buffer* planes_[2]{};
  size_t n_planes_ = 0;
  size_t visits_ = 0;
  size_t pages_ = 0;
  size_t page_bytes_ = 0;
  size_t band_pages_ = pages_per_band;
  std::vector<Band> bands_;
  std::atomic<size_t> resident_{0};
};

using KvBands = DeviceKvBands<KfdRuntime, KfdBuffer>;

}  // namespace kps::keel::catalyst
