// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// KPS Keel — Clean-Room Apple Silicon Catalyst-Metal Compute Runtime (.mm).
//
// Links only system Metal.framework and Foundation.framework (-fobjc-arc).

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "kps/keel/catalyst_metal_runtime.hpp"

#include <mach-o/dyld.h>

#include <algorithm>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <map>
#include <cstdio>
#include <mutex>
#include <sstream>
#include <unordered_map>

namespace kps::keel::catalyst_metal {

namespace {

std::string ns_error_to_string(NSError* err) {
  if (err == nil) return "unknown Metal error";
  NSString* desc = [err localizedDescription];
  if (desc == nil) return "unknown Metal error";
  return std::string([desc UTF8String]);
}

bool read_text_file(const std::filesystem::path& path, std::string& out, std::string& err) {
  std::ifstream ifs(path, std::ios::binary);
  if (!ifs) {
    err = "Catalyst-Metal: failed to open shader source: " + path.string();
    return false;
  }
  std::ostringstream oss;
  oss << ifs.rdbuf();
  if (!ifs.good() && !ifs.eof()) {
    err = "Catalyst-Metal: failed to read shader source: " + path.string();
    return false;
  }
  out = oss.str();
  return true;
}

std::filesystem::path current_executable_dir() {
  uint32_t sz = 0u;
  (void)_NSGetExecutablePath(nullptr, &sz);
  if (sz == 0u) return {};
  std::string buf(sz, '\0');
  if (_NSGetExecutablePath(buf.data(), &sz) != 0) return {};
  std::error_code ec;
  const std::filesystem::path p = std::filesystem::weakly_canonical(
      std::filesystem::path(buf.c_str()), ec);
  if (ec) return std::filesystem::path(buf.c_str()).parent_path();
  return p.parent_path();
}

bool device_wants_msl41(id<MTLDevice> device) noexcept {
  const char* env = std::getenv("ANNUL_METAL_MPP");
  if (env != nullptr) {
    if (env[0] == '0') return false;
    if (env[0] == '1') return true;
  }
  // Apple10 (M5 family, MTLGPUFamilyApple10 = 1010) adds hardware Neural Accelerators
  // exposed via Metal 4.1 MPP tensor_blockwise MXFP4 matmul2d. Older Apple GPUs
  // (e.g., Apple9 / M3 Ultra) stay on MSL 3.1 unless explicitly opted in.
  return [device supportsFamily:static_cast<MTLGPUFamily>(1010)];
}

MTLCompileOptions* make_msl_compile_options(MTLLanguageVersion lang_ver) {
  MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
  opts.languageVersion = lang_ver;
  const char* fm_env = std::getenv("ANNUL_METAL_FAST_MATH");
  const bool fast_math = !(fm_env != nullptr && fm_env[0] == '0');
#if defined(__MAC_15_0) && __MAC_OS_X_VERSION_MAX_ALLOWED >= __MAC_15_0
  if (@available(macOS 15.0, *)) {
    opts.mathMode = fast_math ? MTLMathModeFast : MTLMathModeSafe;
  } else {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
    opts.fastMathEnabled = fast_math ? YES : NO;
#pragma clang diagnostic pop
  }
#else
  opts.fastMathEnabled = fast_math ? YES : NO;
#endif
  return opts;
}

bool use_serial_compute_encoder() noexcept {
  static const bool serial = []() {
    const char* v = std::getenv("ANNUL_METAL_SERIAL_ENC");
    return !(v != nullptr && v[0] == '0');
  }();
  return serial;
}

// ANNUL_METAL_PROF=1: every dispatch runs in a command buffer of its own and its GPU time is summed
// by kernel and grid; the table goes to stderr when the device shuts down. The sums leave out what
// the command buffers cost, so they say where the time goes, not how fast a step is.
class KernelClock {
 public:
  static KernelClock* get() {
    static KernelClock clock;
    static const bool on = [] {
      const char* v = std::getenv("ANNUL_METAL_PROF");
      return v != nullptr && v[0] == '1';
    }();
    return on ? &clock : nullptr;
  }
  void add(const std::string& name, uint32_t gx, uint32_t gy, uint32_t gz, double seconds) {
    std::lock_guard<std::mutex> lock(mu_);
    auto& row = rows_[name + " " + std::to_string(gx) + "x" + std::to_string(gy) + "x" + std::to_string(gz)];
    row.first += seconds;
    row.second += 1u;
  }
  void print() {
    std::lock_guard<std::mutex> lock(mu_);
    std::vector<std::pair<double, std::string>> by_time;
    double total = 0.0;
    for (const auto& [name, row] : rows_) {
      total += row.first;
      by_time.emplace_back(row.first, name);
    }
    std::sort(by_time.rbegin(), by_time.rend());
    std::fprintf(stderr, "[metal-prof] %.2f ms of GPU time\n", total * 1e3);
    for (const auto& [t, name] : by_time) {
      const uint64_t n = rows_[name].second;
      std::fprintf(stderr, "[metal-prof] %5.1f%% %9.2f ms %7llu x %8.1f us  %s\n", 100.0 * t / total, t * 1e3,
                   static_cast<unsigned long long>(n), t * 1e6 / static_cast<double>(n), name.c_str());
    }
    rows_.clear();
  }

 private:
  std::mutex mu_;
  std::map<std::string, std::pair<double, uint64_t>> rows_;
};

}  // namespace

// ---------------------------------------------------------------------------
// MetalDevice
// ---------------------------------------------------------------------------

struct MetalDevice::Impl {
  id<MTLDevice> device = nil;
  id<MTLCommandQueue> queue = nil;
  id<MTLCommandBuffer> last_inflight = nil;
  std::mutex inflight_mu;

  mutable std::mutex slabs_mu;
  std::vector<void*> active_slabs;  // non-owning pointers to live MetalUmaAlloc handles
  std::vector<__unsafe_unretained id<MTLResource>> cached_resources;
#if defined(__MAC_15_0) && __MAC_OS_X_VERSION_MAX_ALLOWED >= __MAC_15_0
  id<MTLResidencySet> resident API_AVAILABLE(macos(15.0)) = nil;  // see hold_resident()
#endif

  std::string device_name;
  std::string arch_name = "apple-metal3.1";
  bool has_unified_memory = false;
  uint64_t recommended_max_working_set_bytes = 0u;
  uint64_t max_buffer_bytes = 0u;
  uint32_t max_threadgroup_memory_bytes = 0u;
  uint32_t simd_width = kDefaultSimdWidth;
  int32_t compute_units = 0;
  bool initialized = false;

  // A new buffer becomes one of ours: kept, and bound to every encoder.
  bool take(id<MTLBuffer> buf, MetalUmaAlloc& out, std::string& err) {
    if (buf == nil || [buf contents] == nullptr || [buf gpuAddress] == 0u) {
      err = "Catalyst-Metal: no shared MTLBuffer of the size asked for";
      return false;
    }
    void* const retained = (__bridge_retained void*)buf;
    {
      std::lock_guard<std::mutex> lock(slabs_mu);
      active_slabs.push_back(retained);
      cached_resources.push_back((__bridge id<MTLResource>)retained);
    }
    out.handle = retained;
    out.host_ptr = [buf contents];
    out.gpu_addr = static_cast<uint64_t>([buf gpuAddress]);
    out.dev_ptr = reinterpret_cast<void*>(static_cast<uintptr_t>(out.gpu_addr));
    out.size = static_cast<size_t>([buf length]);
    return true;
  }
};

MetalDevice::MetalDevice() : impl_(std::make_unique<Impl>()) {}
MetalDevice::~MetalDevice() { shutdown(); }

bool MetalDevice::init(int device_ordinal, std::string& err) {
  if (impl_->initialized) return true;
  @autoreleasepool {
    id<MTLDevice> chosen = nil;
    if (device_ordinal <= 0) {
      chosen = MTLCreateSystemDefaultDevice();
    } else {
      NSArray<id<MTLDevice>>* devs = MTLCopyAllDevices();
      if (devs != nil && [devs count] > 0u) {
        const NSUInteger idx =
            static_cast<NSUInteger>(device_ordinal) < [devs count]
                ? static_cast<NSUInteger>(device_ordinal)
                : 0u;
        chosen = devs[idx];
      }
      if (chosen == nil) {
        chosen = MTLCreateSystemDefaultDevice();
      }
    }
    if (chosen == nil) {
      err = "Catalyst-Metal: MTLCreateSystemDefaultDevice() returned nil";
      return false;
    }

    id<MTLCommandQueue> q = [chosen newCommandQueue];
    if (q == nil) {
      err = "Catalyst-Metal: newCommandQueue failed";
      return false;
    }

    impl_->device = chosen;
    impl_->queue = q;
    impl_->device_name = chosen.name ? std::string([chosen.name UTF8String]) : "Apple Metal GPU";
    impl_->has_unified_memory = (chosen.hasUnifiedMemory != NO);
    impl_->recommended_max_working_set_bytes =
        static_cast<uint64_t>(chosen.recommendedMaxWorkingSetSize);
    impl_->max_buffer_bytes = static_cast<uint64_t>(chosen.maxBufferLength);
    impl_->max_threadgroup_memory_bytes =
        static_cast<uint32_t>(chosen.maxThreadgroupMemoryLength);
    impl_->simd_width = kDefaultSimdWidth;

    if ([chosen supportsFamily:MTLGPUFamilyApple9]) {
      impl_->arch_name = "apple9-metal3.1";
    } else if ([chosen supportsFamily:MTLGPUFamilyApple8]) {
      impl_->arch_name = "apple8-metal3.1";
    } else if ([chosen supportsFamily:MTLGPUFamilyApple7]) {
      impl_->arch_name = "apple7-metal3.1";
    } else {
      impl_->arch_name = "apple-metal3.1";
    }
    impl_->compute_units = 1;
    impl_->initialized = true;
    return true;
  }
}

void MetalDevice::shutdown() noexcept {
  if (!impl_) return;
  if (auto* clock = KernelClock::get(); clock && impl_->initialized) clock->print();
  @autoreleasepool {
    {
      std::lock_guard<std::mutex> lock(impl_->inflight_mu);
      if (impl_->last_inflight != nil) {
        [impl_->last_inflight waitUntilCompleted];
        impl_->last_inflight = nil;
      }
    }
    {
      std::lock_guard<std::mutex> lock(impl_->slabs_mu);
      impl_->active_slabs.clear();
      impl_->cached_resources.clear();
#if defined(__MAC_15_0) && __MAC_OS_X_VERSION_MAX_ALLOWED >= __MAC_15_0
      if (@available(macOS 15.0, *)) {
        [impl_->resident endResidency];
        impl_->resident = nil;
      }
#endif
    }
    impl_->queue = nil;
    impl_->device = nil;
    impl_->initialized = false;
  }
}

bool MetalDevice::is_initialized() const noexcept { return impl_ && impl_->initialized; }
const std::string& MetalDevice::device_name() const noexcept { return impl_->device_name; }
std::string MetalDevice::arch_name() const { return impl_->arch_name; }
bool MetalDevice::has_unified_memory() const noexcept { return impl_->has_unified_memory; }
uint64_t MetalDevice::recommended_max_working_set_bytes() const noexcept {
  return impl_->recommended_max_working_set_bytes;
}
uint64_t MetalDevice::max_buffer_bytes() const noexcept { return impl_->max_buffer_bytes; }
uint32_t MetalDevice::max_threadgroup_memory_bytes() const noexcept {
  return impl_->max_threadgroup_memory_bytes;
}
uint32_t MetalDevice::simd_width() const noexcept { return impl_->simd_width; }
int32_t MetalDevice::compute_units() const noexcept { return impl_->compute_units; }

bool MetalDevice::alloc_shared(size_t bytes, MetalUmaAlloc& out, std::string& err) {
  out = {};
  if (!impl_->initialized || impl_->device == nil) {
    err = "Catalyst-Metal: device not initialized";
    return false;
  }
  const size_t alloc_sz = std::max<size_t>(bytes, 256u);
  if (impl_->max_buffer_bytes > 0u && alloc_sz > impl_->max_buffer_bytes) {
    err = "Catalyst-Metal: allocation " + std::to_string(alloc_sz) +
          " B exceeds maxBufferLength (" + std::to_string(impl_->max_buffer_bytes) + " B)";
    return false;
  }
  @autoreleasepool {
    id<MTLBuffer> buf = [impl_->device newBufferWithLength:alloc_sz
                                                   options:MTLResourceStorageModeShared];
    return impl_->take(buf, out, err);
  }
}

bool MetalDevice::adopt_shared(void* pages, size_t bytes, MetalUmaAlloc& out, std::string& err) {
  out = {};
  if (!impl_->initialized || impl_->device == nil) {
    err = "Catalyst-Metal: device not initialized";
    return false;
  }
  @autoreleasepool {
    id<MTLBuffer> buf = [impl_->device newBufferWithBytesNoCopy:pages
                                                         length:bytes
                                                        options:MTLResourceStorageModeShared
                                                    deallocator:nil];
    return impl_->take(buf, out, err);
  }
}

bool MetalDevice::hold_resident(const MetalUmaAlloc& alloc, std::string& err) {
  if (alloc.handle == nullptr) {
    err = "Catalyst-Metal: hold_resident on an empty allocation";
    return false;
  }
#if defined(__MAC_15_0) && __MAC_OS_X_VERSION_MAX_ALLOWED >= __MAC_15_0
  if (@available(macOS 15.0, *)) {
    @autoreleasepool {
      std::lock_guard<std::mutex> lock(impl_->slabs_mu);
      if (impl_->resident == nil) {
        NSError* ns_err = nil;
        MTLResidencySetDescriptor* desc = [[MTLResidencySetDescriptor alloc] init];
        impl_->resident = [impl_->device newResidencySetWithDescriptor:desc error:&ns_err];
        if (impl_->resident == nil) {
          err = "Catalyst-Metal: newResidencySetWithDescriptor failed";
          if (ns_err != nil) err += std::string(": ") + [[ns_err localizedDescription] UTF8String];
          return false;
        }
        [impl_->queue addResidencySet:impl_->resident];
      }
      [impl_->resident addAllocation:(__bridge id<MTLBuffer>)alloc.handle];
      [impl_->resident commit];
      [impl_->resident requestResidency];
    }
  }
#endif
  return true;
}

void MetalDevice::free_shared(MetalUmaAlloc& alloc) noexcept {
  if (alloc.handle == nullptr) {
    alloc = {};
    return;
  }
  @autoreleasepool {
    {
      std::lock_guard<std::mutex> lock(impl_->slabs_mu);
      auto it = std::find(impl_->active_slabs.begin(), impl_->active_slabs.end(), alloc.handle);
      if (it != impl_->active_slabs.end()) {
        const size_t idx = static_cast<size_t>(it - impl_->active_slabs.begin());
        impl_->active_slabs[idx] = impl_->active_slabs.back();
        impl_->active_slabs.pop_back();
        impl_->cached_resources[idx] = impl_->cached_resources.back();
        impl_->cached_resources.pop_back();
      }
#if defined(__MAC_15_0) && __MAC_OS_X_VERSION_MAX_ALLOWED >= __MAC_15_0
      if (@available(macOS 15.0, *)) {
        id<MTLBuffer> held = (__bridge id<MTLBuffer>)alloc.handle;
        if (impl_->resident != nil && [impl_->resident containsAllocation:held]) {
          [impl_->resident removeAllocation:held];
          [impl_->resident commit];
        }
      }
#endif
    }
    id<MTLBuffer> buf = (__bridge_transfer id<MTLBuffer>)alloc.handle;
    alloc = {};
    (void)buf;  // ARC releases here
  }
}

size_t MetalDevice::active_slab_count() const noexcept {
  std::lock_guard<std::mutex> lock(impl_->slabs_mu);
  return impl_->active_slabs.size();
}

void* MetalDevice::raw_device() const noexcept {
  return impl_ ? (__bridge void*)impl_->device : nullptr;
}

void* MetalDevice::raw_queue() const noexcept {
  return impl_ ? (__bridge void*)impl_->queue : nullptr;
}

void MetalDevice::bind_active_slabs_to_encoder(void* raw_compute_encoder) const noexcept {
  if (!raw_compute_encoder || !impl_) return;
  id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)raw_compute_encoder;
  std::lock_guard<std::mutex> lock(impl_->slabs_mu);
  if (impl_->cached_resources.empty()) return;
  [enc useResources:impl_->cached_resources.data()
              count:impl_->cached_resources.size()
              usage:(MTLResourceUsageRead | MTLResourceUsageWrite)];
}

void MetalDevice::set_last_inflight_cb(void* retained_cb) noexcept {
  id<MTLCommandBuffer> cb = (__bridge_transfer id<MTLCommandBuffer>)retained_cb;
  std::lock_guard<std::mutex> lock(impl_->inflight_mu);
  impl_->last_inflight = cb;
}

bool MetalDevice::synchronize(std::string& err) {
  if (!impl_->initialized) {
    err = "Catalyst-Metal: device not initialized";
    return false;
  }
  @autoreleasepool {
    id<MTLCommandBuffer> cb = nil;
    {
      std::lock_guard<std::mutex> lock(impl_->inflight_mu);
      cb = impl_->last_inflight;
      impl_->last_inflight = nil;
    }
    if (cb == nil) return true;
    [cb waitUntilCompleted];
    if (cb.status != MTLCommandBufferStatusCompleted || cb.error != nil) {
      err = "Catalyst-Metal: async command buffer failed: " + ns_error_to_string(cb.error);
      return false;
    }
    return true;
  }
}

bool MetalDevice::replay_sequence(
    const PrebakedMetalSequence& seq, bool wait_completion, std::string& err) {
  if (!impl_->initialized || impl_->queue == nil) {
    err = "Catalyst-Metal: device not initialized";
    return false;
  }
  if (seq.dispatches.empty()) {
    return wait_completion ? synchronize(err) : true;
  }
  @autoreleasepool {
    id<MTLCommandBuffer> cb = wait_completion
                                  ? [impl_->queue commandBufferWithUnretainedReferences]
                                  : [impl_->queue commandBuffer];
    if (cb == nil) {
      err = "Catalyst-Metal: commandBuffer creation failed";
      return false;
    }
    const bool serial_enc = use_serial_compute_encoder();
    id<MTLComputeCommandEncoder> enc =
        [cb computeCommandEncoderWithDispatchType:(serial_enc ? MTLDispatchTypeSerial
                                                              : MTLDispatchTypeConcurrent)];
    if (enc == nil) {
      err = "Catalyst-Metal: computeCommandEncoder creation failed";
      return false;
    }

    bind_active_slabs_to_encoder((__bridge void*)enc);

    const void* last_pso = nullptr;
    size_t executed = 0u;
    for (const auto& d : seq.dispatches) {
      if (!d.kernel || !d.kernel->valid()) {
        [enc endEncoding];
        err = "Catalyst-Metal: replay_sequence encountered null MetalKernelInfo";
        return false;
      }
      if (d.arg_size > kMaxInlineArgBytes ||
          static_cast<size_t>(d.arg_offset) + static_cast<size_t>(d.arg_size) >
              seq.arg_blob.size()) {
        [enc endEncoding];
        err = "Catalyst-Metal: replay_sequence arg slice out of bounds for " + d.kernel->name;
        return false;
      }
      if (!serial_enc && d.barrier && executed > 0u) {
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
      }
      if (d.kernel->pso != last_pso) {
        id<MTLComputePipelineState> pso =
            (__bridge id<MTLComputePipelineState>)d.kernel->pso;
        [enc setComputePipelineState:pso];
        last_pso = d.kernel->pso;
      }
      if (d.arg_size > 0u) {
        [enc setBytes:(seq.arg_blob.data() + d.arg_offset) length:d.arg_size atIndex:0];
      }
      [enc dispatchThreadgroups:MTLSizeMake(d.gx, d.gy, d.gz)
          threadsPerThreadgroup:MTLSizeMake(d.bx, d.by, d.bz)];
      ++executed;
    }

    [enc endEncoding];
    [cb commit];
    if (wait_completion) {
      [cb waitUntilCompleted];
      {
        std::lock_guard<std::mutex> lock(impl_->inflight_mu);
        impl_->last_inflight = nil;
      }
      if (cb.status != MTLCommandBufferStatusCompleted || cb.error != nil) {
        err = "Catalyst-Metal: replay command buffer failed: " + ns_error_to_string(cb.error);
        return false;
      }
    } else {
      std::lock_guard<std::mutex> lock(impl_->inflight_mu);
      impl_->last_inflight = cb;
    }
    return true;
  }
}

// ---------------------------------------------------------------------------
// MetalModule
// ---------------------------------------------------------------------------

struct MetalModule::Impl {
  std::vector<id<MTLLibrary>> libraries;
  std::vector<id<MTLComputePipelineState>> psos;
  std::unordered_map<std::string, std::unique_ptr<MetalKernelInfo>> kernels;

  bool register_library(
      id<MTLDevice> device, id<MTLLibrary> lib, const std::string& label, std::string& err) {
    NSArray<NSString*>* names = [lib functionNames];
    size_t added = 0u;
    for (NSString* ns_name in names) {
      id<MTLFunction> fn = [lib newFunctionWithName:ns_name];
      if (fn == nil || fn.functionType != MTLFunctionTypeKernel) continue;
      const std::string kname([ns_name UTF8String]);
      if (kernels.find(kname) != kernels.end()) {
        err = "Catalyst-Metal: duplicate kernel name '" + kname + "' in " + label;
        return false;
      }
      NSError* pso_err = nil;
      id<MTLComputePipelineState> pso =
          [device newComputePipelineStateWithFunction:fn error:&pso_err];
      if (pso == nil) {
        err = "Catalyst-Metal: failed to build PSO for '" + kname + "' (" + label + "): " +
              ns_error_to_string(pso_err);
        return false;
      }
      auto info = std::make_unique<MetalKernelInfo>();
      info->name = kname;
      info->pso = (__bridge void*)pso;
      info->max_threads_per_threadgroup =
          static_cast<uint32_t>([pso maxTotalThreadsPerThreadgroup]);
      info->thread_execution_width = static_cast<uint32_t>([pso threadExecutionWidth]);
      psos.push_back(pso);
      kernels.emplace(kname, std::move(info));
      ++added;
    }
    if (added > 0u) {
      libraries.push_back(lib);
    }
    return true;
  }
};

MetalModule::MetalModule() : impl_(std::make_unique<Impl>()) {}
MetalModule::~MetalModule() { unload(); }

bool MetalModule::append_source(
    MetalDevice& dev,
    const std::string& source,
    const std::string& label,
    std::string& err) {
  if (!dev.is_initialized() || dev.raw_device() == nullptr) {
    err = "Catalyst-Metal: cannot compile shaders on uninitialized MetalDevice";
    return false;
  }
  @autoreleasepool {
    id<MTLDevice> device = (__bridge id<MTLDevice>)dev.raw_device();
    NSString* ns_src = [[NSString alloc] initWithBytes:source.data()
                                                length:source.size()
                                              encoding:NSUTF8StringEncoding];
    if (ns_src == nil) {
      err = "Catalyst-Metal: shader source is not valid UTF-8 (" + label + ")";
      return false;
    }
    id<MTLLibrary> lib = nil;
    NSError* ns_err = nil;
    if (device_wants_msl41(device)) {
      constexpr MTLLanguageVersion kMsl41 = static_cast<MTLLanguageVersion>((4u << 16u) + 1u);
      MTLCompileOptions* opts41 = make_msl_compile_options(kMsl41);
      lib = [device newLibraryWithSource:ns_src options:opts41 error:&ns_err];
      if (lib == nil) {
        std::fprintf(stderr,
                     "Catalyst-Metal: MSL 4.1 compile failed (%s); falling back to MSL 3.1: %s\n",
                     label.c_str(), ns_error_to_string(ns_err).c_str());
      }
    }
    if (lib == nil) {
      MTLCompileOptions* opts = make_msl_compile_options(MTLLanguageVersion3_1);
      ns_err = nil;
      lib = [device newLibraryWithSource:ns_src options:opts error:&ns_err];
    }
    if (lib == nil) {
      err = "Catalyst-Metal: failed to compile MSL (" + label + "): " +
            ns_error_to_string(ns_err);
      return false;
    }

    return impl_->register_library(device, lib, label, err);
  }
}

bool MetalModule::load_from_source(
    MetalDevice& dev,
    const std::string& source,
    const std::string& label,
    std::string& err) {
  unload();
  if (!append_source(dev, source, label, err)) {
    unload();
    return false;
  }
  if (impl_->kernels.empty()) {
    unload();
    err = "Catalyst-Metal: no compute kernels found in " + label;
    return false;
  }
  return true;
}

bool MetalModule::load_directory(
    MetalDevice& dev, const std::string& dir_path, std::string& err) {
  unload();
  std::error_code ec;
  const std::filesystem::path dir(dir_path);
  if (!std::filesystem::is_directory(dir, ec)) {
    err = "Catalyst-Metal: shader directory does not exist: " + dir_path;
    return false;
  }

  std::string common_src;
  const std::filesystem::path common_path = dir / "metal_common.metal";
  if (std::filesystem::is_regular_file(common_path, ec)) {
    if (!read_text_file(common_path, common_src, err)) {
      return false;
    }
    common_src.push_back('\n');
  }

  std::vector<std::filesystem::path> module_files;
  for (const auto& entry : std::filesystem::directory_iterator(dir, ec)) {
    if (ec) break;
    if (!entry.is_regular_file(ec)) continue;
    const auto p = entry.path();
    if (p.extension() != ".metal") continue;
    if (p.filename() == "metal_common.metal") continue;
    module_files.push_back(p);
  }
  std::sort(module_files.begin(), module_files.end());

  if (module_files.empty()) {
    err = "Catalyst-Metal: no .metal kernel files found in " + dir_path;
    return false;
  }

  for (const auto& p : module_files) {
    std::string body;
    if (!read_text_file(p, body, err)) {
      unload();
      return false;
    }
    std::string combined;
    combined.reserve(common_src.size() + body.size() + 64u);
    combined.append(common_src);
    combined.append("// --- module: ");
    combined.append(p.filename().string());
    combined.append(" ---\n");
    combined.append(body);
    if (!append_source(dev, combined, p.filename().string(), err)) {
      unload();
      return false;
    }
  }

  if (impl_->kernels.empty()) {
    unload();
    err = "Catalyst-Metal: compiled 0 kernels from " + dir_path;
    return false;
  }
  return true;
}

bool MetalModule::load_default_directory(
    MetalDevice& dev, std::string& err, const std::string& override_dir) {
  std::vector<std::filesystem::path> candidates;
  if (!override_dir.empty()) {
    candidates.emplace_back(override_dir);
  }
  if (const char* env_dir = std::getenv("ANNUL_CATALYST_METAL_DIR"); env_dir && *env_dir) {
    candidates.emplace_back(env_dir);
  }
  const std::filesystem::path exe_dir = current_executable_dir();
  if (!exe_dir.empty()) {
    candidates.push_back(exe_dir / "metal");
    candidates.push_back(exe_dir / "keel" / "src" / "metal");
    candidates.push_back(exe_dir.parent_path() / "keel" / "src" / "metal");
  }
#if defined(ANNUL_CATALYST_METAL_DEFAULT_DIR)
  candidates.emplace_back(ANNUL_CATALYST_METAL_DEFAULT_DIR);
#endif
  candidates.emplace_back("keel/src/metal");

  std::error_code ec;
  for (const auto& c : candidates) {
    if (!c.empty() && std::filesystem::is_directory(c, ec)) {
      return load_directory(dev, c.string(), err);
    }
  }

  err = "Catalyst-Metal: shader directory not found (searched";
  for (const auto& c : candidates) {
    err += " " + c.string() + ",";
  }
  err += " set ANNUL_CATALYST_METAL_DIR)";
  return false;
}

bool MetalModule::load_metallib_file(
    MetalDevice& dev, const std::string& path, std::string& err) {
  unload();
  if (!dev.is_initialized() || dev.raw_device() == nullptr) {
    err = "Catalyst-Metal: cannot load metallib on uninitialized MetalDevice";
    return false;
  }
  @autoreleasepool {
    id<MTLDevice> device = (__bridge id<MTLDevice>)dev.raw_device();
    NSString* ns_path = [NSString stringWithUTF8String:path.c_str()];
    if (ns_path == nil) {
      err = "Catalyst-Metal: invalid metallib path encoding";
      return false;
    }
    NSURL* url = [NSURL fileURLWithPath:ns_path];
    NSError* ns_err = nil;
    id<MTLLibrary> lib = [device newLibraryWithURL:url error:&ns_err];
    if (lib == nil) {
      err = "Catalyst-Metal: failed to load metallib (" + path + "): " +
            ns_error_to_string(ns_err);
      return false;
    }
    if (!impl_->register_library(device, lib, path, err)) {
      unload();
      return false;
    }
    if (impl_->kernels.empty()) {
      unload();
      err = "Catalyst-Metal: no compute kernels found in metallib " + path;
      return false;
    }
    return true;
  }
}

bool MetalModule::resolve(
    const char* name, const MetalKernelInfo*& out, std::string& err) const {
  out = nullptr;
  if (name == nullptr || *name == '\0') {
    err = "Catalyst-Metal: resolve called with empty kernel name";
    return false;
  }
  auto it = impl_->kernels.find(name);
  if (it == impl_->kernels.end() || !it->second || !it->second->valid()) {
    err = std::string("Catalyst-Metal: unresolved kernel '") + name + "'";
    return false;
  }
  out = it->second.get();
  return true;
}

const MetalKernelInfo* MetalModule::find(const char* name) const noexcept {
  if (!name || !*name || !impl_) return nullptr;
  auto it = impl_->kernels.find(name);
  return (it != impl_->kernels.end()) ? it->second.get() : nullptr;
}

size_t MetalModule::kernel_count() const noexcept {
  return impl_ ? impl_->kernels.size() : 0u;
}

std::vector<std::string> MetalModule::kernel_names() const {
  std::vector<std::string> names;
  if (!impl_) return names;
  names.reserve(impl_->kernels.size());
  for (const auto& kv : impl_->kernels) {
    names.push_back(kv.first);
  }
  std::sort(names.begin(), names.end());
  return names;
}

bool MetalModule::valid() const noexcept {
  return impl_ && !impl_->kernels.empty();
}

void MetalModule::unload() noexcept {
  if (!impl_) return;
  @autoreleasepool {
    impl_->kernels.clear();
    impl_->psos.clear();
    impl_->libraries.clear();
  }
}

// ---------------------------------------------------------------------------
// MetalSharedEvent
// ---------------------------------------------------------------------------

struct MetalSharedEvent::Impl {
  id<MTLSharedEvent> event = nil;
};
MetalSharedEvent::MetalSharedEvent() : impl_(std::make_unique<Impl>()) {}
MetalSharedEvent::~MetalSharedEvent() = default;

bool MetalSharedEvent::init(MetalDevice& dev, std::string& err) {
  impl_->event = [(__bridge id<MTLDevice>)dev.raw_device() newSharedEvent];
  if (impl_->event == nil) err = "Catalyst-Metal: newSharedEvent failed";
  return impl_->event != nil;
}
uint64_t MetalSharedEvent::value() const noexcept { return impl_->event.signaledValue; }
void MetalSharedEvent::raise_to(uint64_t value) noexcept { impl_->event.signaledValue = value; }
bool MetalSharedEvent::wait_for(uint64_t value, uint32_t timeout_ms) const noexcept {
  return [impl_->event waitUntilSignaledValue:value timeoutMS:timeout_ms];
}
void* MetalSharedEvent::raw() const noexcept { return (__bridge void*)impl_->event; }

// ---------------------------------------------------------------------------
// MetalBurstBuilder
// ---------------------------------------------------------------------------

struct MetalBurstBuilder::Impl {
  Impl(MetalDevice& d, bool side_by_side) : dev(d), overlap(side_by_side || !use_serial_compute_encoder()) {}

  MetalDevice& dev;
  const bool overlap;
  id<MTLCommandBuffer> cb = nil;
  id<MTLComputeCommandEncoder> enc = nil;
  NSMutableArray<id<MTLCommandBuffer>>* sent = [NSMutableArray array];  // earlier parts of this burst
  const void* last_pso = nullptr;
  size_t dispatches = 0u;

  // Waits for the parts already sent. False, and why, if one of them failed.
  bool settle(std::string* err) {
    bool ok = true;
    for (id<MTLCommandBuffer> part in sent) {
      [part waitUntilCompleted];
      if (part.status != MTLCommandBufferStatusCompleted || part.error != nil) {
        if (ok && err) *err = "Catalyst-Metal: command buffer failed: " + ns_error_to_string(part.error);
        ok = false;
      }
    }
    [sent removeAllObjects];
    return ok;
  }
};

MetalBurstBuilder::MetalBurstBuilder(MetalDevice& dev, bool side_by_side)
    : impl_(std::make_unique<Impl>(dev, side_by_side)) {}
MetalBurstBuilder::~MetalBurstBuilder() { reset(); }

bool MetalBurstBuilder::begin(std::string& err) {
  if (impl_->enc != nil) return true;
  if (!impl_->dev.is_initialized() || impl_->dev.raw_queue() == nullptr) {
    err = "Catalyst-Metal: MetalBurstBuilder::begin on uninitialized MetalDevice";
    return false;
  }
  @autoreleasepool {
    id<MTLCommandQueue> q = (__bridge id<MTLCommandQueue>)impl_->dev.raw_queue();
    id<MTLCommandBuffer> cb = [q commandBuffer];
    if (cb == nil) {
      err = "Catalyst-Metal: commandBuffer creation failed";
      return false;
    }
    impl_->cb = cb;
    return open_encoder(err);
  }
}

bool MetalBurstBuilder::open_encoder(std::string& err) {
  id<MTLComputeCommandEncoder> enc =
      [impl_->cb computeCommandEncoderWithDispatchType:(impl_->overlap ? MTLDispatchTypeConcurrent
                                                                       : MTLDispatchTypeSerial)];
  if (enc == nil) {
    err = "Catalyst-Metal: computeCommandEncoder creation failed";
    return false;
  }
  impl_->dev.bind_active_slabs_to_encoder((__bridge void*)enc);
  impl_->enc = enc;
  impl_->last_pso = nullptr;
  impl_->dispatches = 0u;
  return true;
}

bool MetalBurstBuilder::close_encoder(std::string& err) {
  if (impl_->enc == nil && !begin(err)) return false;
  [impl_->enc endEncoding];
  impl_->enc = nil;
  return true;
}

bool MetalBurstBuilder::raise_event(const MetalSharedEvent& event, uint64_t value, std::string& err) {
  @autoreleasepool {
    if (!close_encoder(err)) return false;
    [impl_->cb encodeSignalEvent:(__bridge id<MTLSharedEvent>)event.raw() value:value];
    // What follows in the same command buffer would hold the signal back until it is done itself, and
    // whoever waits for it would work after the GPU instead of beside it. So this part goes now.
    [impl_->cb commit];
    [impl_->sent addObject:impl_->cb];
    impl_->cb = nil;
    return begin(err);
  }
}

bool MetalBurstBuilder::wait_event(const MetalSharedEvent& event, uint64_t value, std::string& err) {
  @autoreleasepool {
    if (!close_encoder(err)) return false;
    [impl_->cb encodeWaitForEvent:(__bridge id<MTLSharedEvent>)event.raw() value:value];
    return open_encoder(err);
  }
}

bool MetalBurstBuilder::push(
    const MetalKernelInfo& k,
    uint32_t gx,
    uint32_t gy,
    uint32_t gz,
    uint32_t bx,
    uint32_t by,
    uint32_t bz,
    const void* arg_bytes,
    size_t arg_size,
    bool barrier,
    std::string& err) {
  if (!k.valid()) {
    err = "Catalyst-Metal: push called with invalid MetalKernelInfo";
    return false;
  }
  if (gx == 0u || gy == 0u || gz == 0u || bx == 0u || by == 0u || bz == 0u) {
    err = "Catalyst-Metal: zero grid or threadgroup dimension for " + k.name;
    return false;
  }
  const uint64_t tg_threads =
      static_cast<uint64_t>(bx) * static_cast<uint64_t>(by) * static_cast<uint64_t>(bz);
  if (tg_threads > k.max_threads_per_threadgroup) {
    err = "Catalyst-Metal: threadgroup size " + std::to_string(tg_threads) +
          " exceeds maxTotalThreadsPerThreadgroup (" +
          std::to_string(k.max_threads_per_threadgroup) + ") for " + k.name;
    return false;
  }
  if (arg_size > kMaxInlineArgBytes) {
    err = "Catalyst-Metal: arg_size " + std::to_string(arg_size) +
          " exceeds setBytes 4096 B limit for " + k.name;
    return false;
  }
  if (arg_size > 0u && arg_bytes == nullptr) {
    err = "Catalyst-Metal: null arg_bytes with non-zero arg_size for " + k.name;
    return false;
  }
  if (impl_->enc == nil && !begin(err)) {
    return false;
  }

  if (impl_->overlap && barrier && impl_->dispatches > 0u) {
    [impl_->enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
  }
  if (k.pso != impl_->last_pso) {
    id<MTLComputePipelineState> pso = (__bridge id<MTLComputePipelineState>)k.pso;
    [impl_->enc setComputePipelineState:pso];
    impl_->last_pso = k.pso;
  }
  if (arg_size > 0u) {
    [impl_->enc setBytes:arg_bytes length:arg_size atIndex:0];
  }
  [impl_->enc dispatchThreadgroups:MTLSizeMake(gx, gy, gz)
             threadsPerThreadgroup:MTLSizeMake(bx, by, bz)];
  ++impl_->dispatches;
  if (auto* clock = KernelClock::get()) {
    id<MTLCommandBuffer> cb = impl_->cb;
    if (!submit_and_wait(err)) return false;
    clock->add(k.name, gx, gy, gz, cb.GPUEndTime - cb.GPUStartTime);
    return begin(err);
  }
  return true;
}

bool MetalBurstBuilder::submit_and_wait(std::string& err) {
  if (impl_->enc == nil) {
    return impl_->dev.synchronize(err);
  }
  @autoreleasepool {
    id<MTLCommandBuffer> cb = impl_->cb;
    [impl_->enc endEncoding];
    impl_->enc = nil;
    impl_->cb = nil;
    impl_->last_pso = nullptr;
    impl_->dispatches = 0u;

    [cb commit];
    [cb waitUntilCompleted];
    impl_->dev.set_last_inflight_cb(nullptr);
    if (!impl_->settle(&err)) return false;
    if (cb.status != MTLCommandBufferStatusCompleted || cb.error != nil) {
      err = "Catalyst-Metal: command buffer failed: " + ns_error_to_string(cb.error);
      return false;
    }
    return true;
  }
}

bool MetalBurstBuilder::submit_async(std::string& err) {
  if (impl_->enc == nil) {
    return true;
  }
  @autoreleasepool {
    id<MTLCommandBuffer> cb = impl_->cb;
    [impl_->enc endEncoding];
    impl_->enc = nil;
    impl_->cb = nil;
    impl_->last_pso = nullptr;
    impl_->dispatches = 0u;

    [cb commit];
    impl_->dev.set_last_inflight_cb((__bridge_retained void*)cb);
    (void)err;
    return true;
  }
}

void MetalBurstBuilder::reset() noexcept {
  if (!impl_) return;
  @autoreleasepool {
    if (impl_->enc != nil) {
      [impl_->enc endEncoding];
      impl_->enc = nil;
    }
    impl_->cb = nil;
    impl_->settle(nullptr);
    impl_->last_pso = nullptr;
    impl_->dispatches = 0u;
  }
}

size_t MetalBurstBuilder::dispatch_count() const noexcept {
  return impl_ ? impl_->dispatches : 0u;
}

}  // namespace kps::keel::catalyst_metal
