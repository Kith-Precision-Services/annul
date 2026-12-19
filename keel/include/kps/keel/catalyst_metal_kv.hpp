// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "kps/keel/catalyst_metal_runtime.hpp"
#include <algorithm>
#include <atomic>
#include <cstring>
#include <functional>
#include <vector>

namespace kps::keel::catalyst_metal {

// Ordinary shared MTLBuffers have no stable sparse address. Keep the shader's
// flat layout and change both planes together after a completed command buffer.
// The owner invalidates captured argument pointers before retiring old buffers.
class MetalKvPool {
 public:
  using Publish = std::function<void(const MetalUmaAlloc&, const MetalUmaAlloc&)>;
  bool init(MetalDevice& device, size_t pages, size_t bytes, Publish publish, std::string& err) {
    if (device_ || !pages || !bytes || pages > SIZE_MAX / bytes / 2 || !publish) {
      err = "invalid Metal KV pool";
      return false;
    }
    pages_ = pages;
    bytes_ = bytes;
    publish_ = std::move(publish);
    refs_.resize(1 + (pages - 1) / band);
    device_ = &device;
    return resize(1, err);
  }

  bool acquire(size_t page, std::string& err) {
    if (!device_ || page >= pages_) {
      err = "Metal KV page out of range";
      return false;
    }
    const size_t i = page / band;
    if (i >= capacity_ && !resize(std::max(i + 1, capacity_ * 2), err)) return false;
    ++refs_[i];
    live_end_ = std::max(live_end_, i + 1);
    return true;
  }

  void release(size_t page) noexcept {
    if (!device_ || page >= pages_) return;
    auto& n = refs_[page / band];
    if (!n || --n) return;
    while (live_end_ && !refs_[live_end_ - 1]) --live_end_;
    // Hysteresis avoids copying large active prefixes on speculative rollback.
    const auto keep = std::max<size_t>(1, live_end_ * 2);
    if (keep < capacity_ && live_end_ <= capacity_ / 4) {
      std::string ignored;
      (void)resize(keep, ignored);  // On failure the old pair remains valid.
    }
  }

  size_t resident_bytes() const noexcept { return resident_.load(); }
  size_t reserved_bytes() const noexcept { return pages_ * bytes_ * 2; }
  void shutdown() noexcept {
    if (device_) {
      device_->free_shared(k_);
      device_->free_shared(v_);
    }
    device_ = nullptr;
    publish_ = {};
    refs_.clear();
    capacity_ = live_end_ = pages_ = bytes_ = 0;
    resident_ = 0;
  }

 private:
  static constexpr size_t band = 512;
  bool resize(size_t n, std::string& err) {
    n = std::min(n, refs_.size());
    const size_t bytes = std::min(n * band, pages_) * bytes_;
    if (!device_->synchronize(err)) return false;
    MetalUmaAlloc k{}, v{};
    if (!device_->alloc_shared(bytes, k, err)) return false;
    if (!device_->alloc_shared(bytes, v, err)) {
      device_->free_shared(k);
      return false;
    }
    if (capacity_) {
      const auto used = std::min(live_end_ * band, pages_) * bytes_;
      if (used) {
        std::memcpy(k.host_ptr, k_.host_ptr, used);
        std::memcpy(v.host_ptr, v_.host_ptr, used);
      }
    }
    publish_(k, v);
    device_->free_shared(k_);
    device_->free_shared(v_);
    k_ = k;
    v_ = v;
    capacity_ = n;
    resident_ = k.size + v.size;
    return true;
  }
  MetalDevice* device_{};
  MetalUmaAlloc k_{}, v_{};
  std::vector<size_t> refs_;
  size_t capacity_{}, live_end_{}, pages_{}, bytes_{};
  Publish publish_;
  std::atomic<size_t> resident_{0};
};

}  // namespace kps::keel::catalyst_metal
