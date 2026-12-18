// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "kps/keel/catalyst_cuda_runtime.hpp"
#include "kps/keel/catalyst_kv_bands.hpp"
#include <cuda.h>
#include <numeric>

namespace kps::keel::catalyst_cuda {

struct CudaKvBuffer {
  ::CUdeviceptr va{};
  size_t size{};
  size_t extent{};
  bool mapped{};
};

// Stable CUDA virtual addresses preserve captured graph arguments. Physical
// handles are released after mapping; the mapping owns the remaining reference.
class CudaKvRuntime {
 public:
  bool init(CudaRuntime& runtime, std::string& err) {
    if (!runtime.ensure_context()) return fail("context unavailable", err);
    owner_ = &runtime;
    auto sym = [&](auto& fn, const char* name) {
      fn = reinterpret_cast<std::decay_t<decltype(fn)>>(::dlsym(runtime.dl_, name));
      return fn != nullptr;
    };
    int supported = 0;
    if (runtime.cuDeviceGetAttribute_(&supported, CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED,
                                      runtime.dev_) != 0 || !supported ||
        !sym(reserve_, "cuMemAddressReserve") || !sym(free_, "cuMemAddressFree") ||
        !sym(create_, "cuMemCreate") || !sym(release_, "cuMemRelease") ||
        !sym(map_, "cuMemMap") || !sym(unmap_, "cuMemUnmap") ||
        !sym(access_, "cuMemSetAccess") || !sym(granularity_, "cuMemGetAllocationGranularity"))
      return fail("driver lacks VMM", err);
    prop_.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop_.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop_.location.id = runtime.dev_;
    desc_.location = prop_.location;
    desc_.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    if (granularity_(&unit_, &prop_, CU_MEM_ALLOC_GRANULARITY_MINIMUM) != CUDA_SUCCESS || !unit_)
      return fail("cannot determine allocation granularity", err);
    poisoned_ = false;
    return true;
  }

  size_t band_pages(size_t bytes) const noexcept {
    const auto multiple = unit_ / std::gcd(unit_, bytes);
    return ((512 + multiple - 1) / multiple) * multiple;
  }

  bool reserve_gpu_range(size_t bytes, CudaKvBuffer& range, std::string& err) {
    if (!ready() || range.va || !bytes || bytes > SIZE_MAX - (unit_ - 1))
      return fail("invalid reservation", err);
    const size_t extent = round_up(bytes);
    ::CUdeviceptr va{};
    if (reserve_(&va, extent, 0, 0, 0) != CUDA_SUCCESS)
      return fail("virtual address reservation failed", err);
    range = {va, bytes, extent, false};
    return true;
  }

  bool back_gpu_range(const CudaKvBuffer& range, size_t offset, size_t bytes,
                      CudaKvBuffer& band, std::string& err) {
    if (!ready() || band.va || !range.va || range.mapped || !bytes || offset % unit_ ||
        offset > range.size || bytes > range.size - offset ||
        (bytes % unit_ && offset + bytes != range.size))
      return fail("invalid band", err);
    const size_t extent = round_up(bytes);
    const auto va = range.va + offset;
    ::CUmemGenericAllocationHandle h{};
    if (create_(&h, extent, &prop_, 0) != CUDA_SUCCESS)
      return fail("physical allocation failed", err);
    const auto rc = map_(va, extent, 0, h, 0);
    if (release_(h) != CUDA_SUCCESS) poisoned_ = true;
    if (rc != CUDA_SUCCESS) return fail("mapping failed", err);
    band = {va, extent, extent, true};
    if (poisoned_ || access_(va, extent, &desc_, 1) != CUDA_SUCCESS) {
      free_buffer(band);
      return fail("mapping access failed", err);
    }
    return true;
  }

  void free_buffer(CudaKvBuffer& b) noexcept {
    if (!b.va) return;
    if (!owner_->ensure_context() ||
        (b.mapped ? unmap_(b.va, b.extent) : free_(b.va, b.extent)) != CUDA_SUCCESS)
      poisoned_ = true;
    b = {};
  }

 private:
  bool ready() const { return !poisoned_ && owner_ && unit_ && owner_->ensure_context(); }
  static bool fail(const char* why, std::string& err) {
    err = std::string("CUDA elastic KV: ") + why;
    return false;
  }
  size_t round_up(size_t n) const noexcept { return ((n + unit_ - 1) / unit_) * unit_; }
  CudaRuntime* owner_{};
  size_t unit_{};
  bool poisoned_{};
  ::CUmemAllocationProp prop_{};
  ::CUmemAccessDesc desc_{};
  decltype(&::cuMemAddressReserve) reserve_{};
  decltype(&::cuMemAddressFree) free_{};
  decltype(&::cuMemCreate) create_{};
  decltype(&::cuMemRelease) release_{};
  decltype(&::cuMemMap) map_{};
  decltype(&::cuMemUnmap) unmap_{};
  decltype(&::cuMemSetAccess) access_{};
  decltype(&::cuMemGetAllocationGranularity) granularity_{};
};

using CudaKvBands = catalyst::DeviceKvBands<CudaKvRuntime, CudaKvBuffer>;
}  // namespace kps::keel::catalyst_cuda
