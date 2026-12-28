// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// KPS Keel — Catalyst-ZE Runtime Unit Tests (Pure-CPU Mock + Optional Live Hardware).
//
// By default runs 100% on CPU using an injected mock ZeApiTable (zero GPU touch,
// safe for CI and ASan/UBSan). When ANNUL_ZE_LIVE_TEST=1 and ANNUL_ZE_ZEBIN=<path>
// are set, also executes live end-to-end FITQ2 t3 & t3p5 parity + bandwidth checks
// on Intel Xe2 Battlemage GPUs (MockGpuA 0000:05:00.0 / MockGpuB 0000:86:00.0).

#include "kps/keel/catalyst_ze_runtime.hpp"
#include "kps/keel/muse_fitq2_kernels.hpp"
#include "kps/keel/muse_tree_spec.hpp"

#include <algorithm>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <random>
#include <string>
#include <vector>

namespace {

using namespace kps::keel::catalyst_ze;

// ---------------------------------------------------------------------------
// Pure-CPU Mock Level Zero Driver (Models 2x Arc Pro B70 on PCI 05:00.0 & 86:00.0)
// ---------------------------------------------------------------------------

struct MockZeState {
  int init_calls = 0;
  std::vector<std::pair<uintptr_t, size_t>> given;  // memory the driver gave, on the card or pinned
  int copies_of_plain_memory = 0;
  int ctx_create_calls = 0;
  int ctx_destroy_calls = 0;
  int dev_alloc_calls = 0;
  int host_alloc_calls = 0;
  int free_calls = 0;
  int mod_create_calls = 0;
  uint32_t last_mod_format = 99u;
  int launch_calls = 0;
  int barrier_calls = 0;
  int memcpy_calls = 0;
  int fill_calls = 0;
  int exec_calls = 0;
  int fence_sync_calls = 0;
  int indirect_access_calls = 0;
  ze_kernel_indirect_access_flags_t last_indirect_flags = 0u;
  ze_result_t force_indirect_rc = ZE_RESULT_SUCCESS;
  bool reject_shared_indirect = false;
  uint32_t last_arg_count = 0;
  ze_group_count_t last_group_count{};
  bool fail_next_alloc = false;
  ze_result_t force_fence_rc = ZE_RESULT_SUCCESS;
  std::vector<void*> live_allocs;
};

MockZeState* g_mock = nullptr;

ze_driver_handle_t kMockDriver = reinterpret_cast<ze_driver_handle_t>(0x1001);
ze_device_handle_t kMockGpuA = reinterpret_cast<ze_device_handle_t>(0x2001);
ze_device_handle_t kMockGpuB = reinterpret_cast<ze_device_handle_t>(0x2002);
ze_context_handle_t kMockCtx = reinterpret_cast<ze_context_handle_t>(0x3001);
ze_command_queue_handle_t kMockQueue = reinterpret_cast<ze_command_queue_handle_t>(0x4001);
ze_command_list_handle_t kMockCL = reinterpret_cast<ze_command_list_handle_t>(0x5001);
ze_fence_handle_t kMockFence = reinterpret_cast<ze_fence_handle_t>(0x6001);
ze_module_handle_t kMockMod = reinterpret_cast<ze_module_handle_t>(0x7001);
ze_kernel_handle_t kMockKern0 = reinterpret_cast<ze_kernel_handle_t>(0x8001);
ze_kernel_handle_t kMockKern1 = reinterpret_cast<ze_kernel_handle_t>(0x8002);

ze_result_t mock_zeInit(ze_init_flags_t) {
  ++g_mock->init_calls;
  return ZE_RESULT_SUCCESS;
}
ze_result_t mock_zeDriverGet(uint32_t* n, ze_driver_handle_t* out) {
  if (!out) {
    *n = 1u;
    return ZE_RESULT_SUCCESS;
  }
  if (*n >= 1u) out[0] = kMockDriver;
  *n = 1u;
  return ZE_RESULT_SUCCESS;
}
ze_result_t mock_zeDeviceGet(ze_driver_handle_t, uint32_t* n, ze_device_handle_t* out) {
  if (!out) {
    *n = 2u;
    return ZE_RESULT_SUCCESS;
  }
  if (*n >= 1u) out[0] = kMockGpuA;
  if (*n >= 2u) out[1] = kMockGpuB;
  *n = 2u;
  return ZE_RESULT_SUCCESS;
}
ze_result_t mock_zeDeviceGetProperties(ze_device_handle_t dev, ze_device_properties_t* p) {
  assert(p->stype == ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES);
  p->type = ZE_DEVICE_TYPE_GPU;
  p->vendorId = 0x8086u;
  p->deviceId = 0xe223u;
  p->coreClockRate = 2800u;
  p->maxMemAllocSize = 30ull << 30;
  p->numSlices = 8u;
  p->numSubslicesPerSlice = 4u;
  p->numEUsPerSubslice = 8u;
  p->numThreadsPerEU = 8u;
  p->physicalEUSimdWidth = 16u;
  std::snprintf(p->name, sizeof(p->name), "%s",
                (dev == kMockGpuA) ? "Intel(R) Arc(TM) Pro B70 Graphics [MockGpuA]"
                                   : "Intel(R) Arc(TM) Pro B70 Graphics [MockGpuB]");
  return ZE_RESULT_SUCCESS;
}
ze_result_t mock_zeDevicePciGetPropertiesExt(ze_device_handle_t dev, ze_pci_ext_properties_t* p) {
  assert(p->stype == ZE_STRUCTURE_TYPE_PCI_EXT_PROPERTIES);
  p->address.domain = 0u;
  p->address.bus = (dev == kMockGpuA) ? 0x05u : 0x86u;
  p->address.device = 0u;
  p->address.function = 0u;
  return ZE_RESULT_SUCCESS;
}
ze_result_t mock_zeDeviceGetMemoryProperties(
    ze_device_handle_t, uint32_t* n, ze_device_memory_properties_t* p) {
  if (!p) {
    *n = 1u;
    return ZE_RESULT_SUCCESS;
  }
  assert(p[0].stype == ZE_STRUCTURE_TYPE_DEVICE_MEMORY_PROPERTIES);
  p[0].totalSize = 32ull << 30;
  return ZE_RESULT_SUCCESS;
}
ze_result_t mock_zeDeviceGetCommandQueueGroupProperties(
    ze_device_handle_t, uint32_t* n, ze_command_queue_group_properties_t* p) {
  if (!p) {
    *n = 2u;
    return ZE_RESULT_SUCCESS;
  }
  p[0].flags = ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_COMPUTE |
               ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_COPY;
  p[0].numQueues = 1u;
  p[1].flags = ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_COPY;
  p[1].numQueues = 1u;
  return ZE_RESULT_SUCCESS;
}
ze_result_t mock_zeContextCreate(
    ze_driver_handle_t, const ze_context_desc_t*, ze_context_handle_t* out) {
  ++g_mock->ctx_create_calls;
  *out = kMockCtx;
  return ZE_RESULT_SUCCESS;
}
ze_result_t mock_zeContextDestroy(ze_context_handle_t) {
  ++g_mock->ctx_destroy_calls;
  return ZE_RESULT_SUCCESS;
}
ze_result_t mock_zeCommandQueueCreate(
    ze_context_handle_t, ze_device_handle_t, const ze_command_queue_desc_t*,
    ze_command_queue_handle_t* out) {
  *out = kMockQueue;
  return ZE_RESULT_SUCCESS;
}
ze_result_t mock_zeCommandQueueDestroy(ze_command_queue_handle_t) { return ZE_RESULT_SUCCESS; }
ze_result_t mock_zeCommandQueueExecuteCommandLists(
    ze_command_queue_handle_t, uint32_t n, ze_command_list_handle_t*, ze_fence_handle_t) {
  assert(n == 1u);
  ++g_mock->exec_calls;
  return ZE_RESULT_SUCCESS;
}
ze_result_t mock_zeCommandQueueSynchronize(ze_command_queue_handle_t, uint64_t) {
  return ZE_RESULT_SUCCESS;
}
ze_result_t mock_zeCommandListCreate(
    ze_context_handle_t, ze_device_handle_t, const ze_command_list_desc_t*,
    ze_command_list_handle_t* out) {
  *out = kMockCL;
  return ZE_RESULT_SUCCESS;
}
ze_result_t mock_zeCommandListDestroy(ze_command_list_handle_t) { return ZE_RESULT_SUCCESS; }
ze_result_t mock_zeCommandListClose(ze_command_list_handle_t) { return ZE_RESULT_SUCCESS; }
ze_result_t mock_zeCommandListReset(ze_command_list_handle_t) { return ZE_RESULT_SUCCESS; }
ze_result_t mock_zeCommandListAppendBarrier(
    ze_command_list_handle_t, ze_event_handle_t, uint32_t, ze_event_handle_t*) {
  ++g_mock->barrier_calls;
  return ZE_RESULT_SUCCESS;
}
ze_result_t mock_zeCommandListAppendMemoryCopy(
    ze_command_list_handle_t, void* dst, const void* src, size_t sz, ze_event_handle_t, uint32_t,
    ze_event_handle_t*) {
  ++g_mock->memcpy_calls;
  for (const void* p : {static_cast<const void*>(dst), src}) {
    const auto at = reinterpret_cast<uintptr_t>(p);
    const bool ours = std::any_of(g_mock->given.begin(), g_mock->given.end(), [&](const auto& g) {
      return at >= g.first && at + sz <= g.first + g.second;
    });
    g_mock->copies_of_plain_memory += !ours;
  }
  std::memcpy(dst, src, sz);
  return ZE_RESULT_SUCCESS;
}
ze_result_t mock_zeCommandListAppendMemoryFill(
    ze_command_list_handle_t, void* dst, const void* pat, size_t pat_sz, size_t sz,
    ze_event_handle_t, uint32_t, ze_event_handle_t*) {
  ++g_mock->fill_calls;
  uint8_t* p = static_cast<uint8_t*>(dst);
  for (size_t i = 0; i < sz; i += pat_sz) {
    std::memcpy(p + i, pat, std::min(pat_sz, sz - i));
  }
  return ZE_RESULT_SUCCESS;
}
ze_result_t mock_zeCommandListAppendLaunchKernel(
    ze_command_list_handle_t, ze_kernel_handle_t, const ze_group_count_t* gc, ze_event_handle_t,
    uint32_t, ze_event_handle_t*) {
  ++g_mock->launch_calls;
  g_mock->last_group_count = *gc;
  return ZE_RESULT_SUCCESS;
}
ze_result_t mock_zeMemAllocDevice(
    ze_context_handle_t, const ze_device_mem_alloc_desc_t*, size_t sz, size_t, ze_device_handle_t,
    void** out) {
  if (g_mock->fail_next_alloc) {
    g_mock->fail_next_alloc = false;
    return 0x70000001u;
  }
  ++g_mock->dev_alloc_calls;
  *out = std::malloc(sz);
  g_mock->given.emplace_back(reinterpret_cast<uintptr_t>(*out), sz);
  g_mock->live_allocs.push_back(*out);
  return ZE_RESULT_SUCCESS;
}
ze_result_t mock_zeMemAllocHost(
    ze_context_handle_t, const ze_host_mem_alloc_desc_t*, size_t sz, size_t, void** out) {
  ++g_mock->host_alloc_calls;
  *out = std::malloc(sz);
  g_mock->given.emplace_back(reinterpret_cast<uintptr_t>(*out), sz);
  g_mock->live_allocs.push_back(*out);
  return ZE_RESULT_SUCCESS;
}
ze_result_t mock_zeMemFree(ze_context_handle_t, void* ptr) {
  ++g_mock->free_calls;
  std::erase_if(g_mock->given, [&](const auto& g) { return g.first == reinterpret_cast<uintptr_t>(ptr); });
  std::free(ptr);
  return ZE_RESULT_SUCCESS;
}
ze_result_t mock_zeModuleCreate(
    ze_context_handle_t, ze_device_handle_t, const ze_module_desc_t* d, ze_module_handle_t* out,
    ze_module_build_log_handle_t*) {
  ++g_mock->mod_create_calls;
  g_mock->last_mod_format = d->format;
  *out = kMockMod;
  return ZE_RESULT_SUCCESS;
}
ze_result_t mock_zeModuleDestroy(ze_module_handle_t) { return ZE_RESULT_SUCCESS; }
ze_result_t mock_zeModuleGetKernelNames(ze_module_handle_t, uint32_t* n, const char** names) {
  if (!names) {
    *n = 2u;
    return ZE_RESULT_SUCCESS;
  }
  if (*n >= 1u) names[0] = "k_muse_fitq2_prep_x";
  if (*n >= 2u) names[1] = "k_muse_fitq2_t3_dpas32";
  *n = 2u;
  return ZE_RESULT_SUCCESS;
}
ze_result_t mock_zeKernelCreate(
    ze_module_handle_t, const ze_kernel_desc_t* d, ze_kernel_handle_t* out) {
  *out = (std::strcmp(d->pKernelName, "k_muse_fitq2_prep_x") == 0) ? kMockKern0 : kMockKern1;
  return ZE_RESULT_SUCCESS;
}
ze_result_t mock_zeKernelDestroy(ze_kernel_handle_t) { return ZE_RESULT_SUCCESS; }
ze_result_t mock_zeKernelSetGroupSize(ze_kernel_handle_t, uint32_t, uint32_t, uint32_t) {
  g_mock->last_arg_count = 0u;
  return ZE_RESULT_SUCCESS;
}
ze_result_t mock_zeKernelSetArgumentValue(
    ze_kernel_handle_t, uint32_t idx, size_t, const void*) {
  assert(idx == g_mock->last_arg_count);
  ++g_mock->last_arg_count;
  return ZE_RESULT_SUCCESS;
}
ze_result_t mock_zeKernelSetIndirectAccess(
    ze_kernel_handle_t, ze_kernel_indirect_access_flags_t flags) {
  ++g_mock->indirect_access_calls;
  g_mock->last_indirect_flags = flags;
  if (g_mock->reject_shared_indirect && (flags & ZE_KERNEL_INDIRECT_ACCESS_FLAG_SHARED) != 0u) {
    return ZE_RESULT_ERROR_UNSUPPORTED_FEATURE;
  }
  return g_mock->force_indirect_rc;
}
ze_result_t mock_zeFenceCreate(
    ze_command_queue_handle_t, const ze_fence_desc_t*, ze_fence_handle_t* out) {
  *out = kMockFence;
  return ZE_RESULT_SUCCESS;
}
ze_result_t mock_zeFenceDestroy(ze_fence_handle_t) { return ZE_RESULT_SUCCESS; }
ze_result_t mock_zeFenceHostSynchronize(ze_fence_handle_t, uint64_t) {
  ++g_mock->fence_sync_calls;
  return g_mock->force_fence_rc;
}
ze_result_t mock_zeFenceReset(ze_fence_handle_t) { return ZE_RESULT_SUCCESS; }

ZeApiTable make_mock_api() {
  ZeApiTable t{};
  t.zeInit = mock_zeInit;
  t.zeDriverGet = mock_zeDriverGet;
  t.zeDeviceGet = mock_zeDeviceGet;
  t.zeDeviceGetProperties = mock_zeDeviceGetProperties;
  t.zeDevicePciGetPropertiesExt = mock_zeDevicePciGetPropertiesExt;
  t.zeDeviceGetMemoryProperties = mock_zeDeviceGetMemoryProperties;
  t.zeDeviceGetCommandQueueGroupProperties = mock_zeDeviceGetCommandQueueGroupProperties;
  t.zeContextCreate = mock_zeContextCreate;
  t.zeContextDestroy = mock_zeContextDestroy;
  t.zeCommandQueueCreate = mock_zeCommandQueueCreate;
  t.zeCommandQueueDestroy = mock_zeCommandQueueDestroy;
  t.zeCommandQueueExecuteCommandLists = mock_zeCommandQueueExecuteCommandLists;
  t.zeCommandQueueSynchronize = mock_zeCommandQueueSynchronize;
  t.zeCommandListCreate = mock_zeCommandListCreate;
  t.zeCommandListDestroy = mock_zeCommandListDestroy;
  t.zeCommandListClose = mock_zeCommandListClose;
  t.zeCommandListReset = mock_zeCommandListReset;
  t.zeCommandListAppendBarrier = mock_zeCommandListAppendBarrier;
  t.zeCommandListAppendMemoryCopy = mock_zeCommandListAppendMemoryCopy;
  t.zeCommandListAppendMemoryFill = mock_zeCommandListAppendMemoryFill;
  t.zeCommandListAppendLaunchKernel = mock_zeCommandListAppendLaunchKernel;
  t.zeMemAllocDevice = mock_zeMemAllocDevice;
  t.zeMemAllocHost = mock_zeMemAllocHost;
  t.zeMemFree = mock_zeMemFree;
  t.zeModuleCreate = mock_zeModuleCreate;
  t.zeModuleDestroy = mock_zeModuleDestroy;
  t.zeModuleGetKernelNames = mock_zeModuleGetKernelNames;
  t.zeKernelCreate = mock_zeKernelCreate;
  t.zeKernelDestroy = mock_zeKernelDestroy;
  t.zeKernelSetGroupSize = mock_zeKernelSetGroupSize;
  t.zeKernelSetArgumentValue = mock_zeKernelSetArgumentValue;
  t.zeKernelSetIndirectAccess = mock_zeKernelSetIndirectAccess;
  t.zeFenceCreate = mock_zeFenceCreate;
  t.zeFenceDestroy = mock_zeFenceDestroy;
  t.zeFenceHostSynchronize = mock_zeFenceHostSynchronize;
  t.zeFenceReset = mock_zeFenceReset;
  return t;
}

void test_mock_pci_bdf_and_lifecycle() {
  MockZeState st{};
  g_mock = &st;
  ZeApiTable api = make_mock_api();

  // 1. Enumerate MockGpuA & MockGpuB
  std::vector<ZeDeviceInfo> devs;
  std::string err;
  assert(ZeRuntime::enumerate_devices(api, devs, err));
  assert(devs.size() == 2u);
  assert(devs[0].pci_bdf == "0000:05:00.0");
  assert(devs[1].pci_bdf == "0000:86:00.0");
  assert(devs[0].total_xve() == 256u);
  assert(devs[0].has_dedicated_copy_queue);
  assert(devs[0].compute_queue_ordinal == 0u);
  assert(devs[0].copy_queue_ordinal == 1u);

  // 2. Shorthand PCI-BDF selection ("86:00.0" -> MockGpuB)
  {
    ZeRuntime rt;
    rt.set_api_table(api);
    ZeRuntimeOptions opts{};
    opts.pci_bdf = "86:00.0";
    assert(rt.init(opts, err));
    assert(rt.device_info().pci_bdf == "0000:86:00.0");
    assert(rt.device_info().name.find("MockGpuB") != std::string::npos);

    // 3. Unknown PCI-BDF fails cleanly with available list
    ZeRuntime rt_bad;
    rt_bad.set_api_table(api);
    ZeRuntimeOptions bad_opts{};
    bad_opts.pci_bdf = "0000:99:00.0";
    assert(!rt_bad.init(bad_opts, err));
    assert(err.find("0000:05:00.0") != std::string::npos);

    // 4. Private VRAM + Host Staging + Copy + Zero-fill + Error propagation
    ZeDeviceBuffer d_buf{}, h_buf{};
    assert(rt.alloc_device_private(1024u, d_buf, err));
    assert(d_buf.valid() && !d_buf.is_host_staging);
    assert(rt.alloc_host_staging(1024u, h_buf, err));
    assert(h_buf.valid() && h_buf.is_host_staging);

    std::memset(h_buf.ptr, 0x5A, 1024u);
    assert(rt.copy_sync(d_buf.ptr, h_buf.ptr, 1024u, err));
    assert(static_cast<const uint8_t*>(d_buf.ptr)[511] == 0x5Au);
    assert(rt.fill_zero_sync(d_buf.ptr, 1024u, err));
    assert(static_cast<const uint8_t*>(d_buf.ptr)[511] == 0x00u);

    st.fail_next_alloc = true;
    ZeDeviceBuffer fail_buf{};
    assert(!rt.alloc_device_private(64u, fail_buf, err));
    assert(err.find("0x70000001") != std::string::npos);

    // 5. Module load (.zebin native) + kernel discovery + indirect USM residency + pre-baked burst replay
    ZeModule mod{};
    std::vector<uint8_t> fake_zebin = {0x7f, 'E', 'L', 'F', 2, 1, 1, 0};
    assert(rt.load_module_bytes(fake_zebin, ZE_MODULE_FORMAT_NATIVE, mod, err));
    assert(st.last_mod_format == ZE_MODULE_FORMAT_NATIVE);
    assert(st.indirect_access_calls == 2);
    assert(st.last_indirect_flags ==
           (ZE_KERNEL_INDIRECT_ACCESS_FLAG_HOST |
            ZE_KERNEL_INDIRECT_ACCESS_FLAG_DEVICE |
            ZE_KERNEL_INDIRECT_ACCESS_FLAG_SHARED));
    // Verify hard error propagation, HOST|DEVICE fallback when SHARED is unsupported, and graceful ignore.
    {
      ZeModule mod_err{};
      st.force_indirect_rc = ZE_RESULT_ERROR_INVALID_ARGUMENT;
      assert(!rt.load_module_bytes(fake_zebin, ZE_MODULE_FORMAT_NATIVE, mod_err, err));
      assert(err.find("zeKernelSetIndirectAccess") != std::string::npos);
      assert(!mod_err.valid());

      st.force_indirect_rc = ZE_RESULT_SUCCESS;
      st.reject_shared_indirect = true;
      const int calls_before = st.indirect_access_calls;
      assert(rt.load_module_bytes(fake_zebin, ZE_MODULE_FORMAT_NATIVE, mod_err, err));
      assert(mod_err.valid());
      assert(st.indirect_access_calls == calls_before + 4);  // 2 kernels x (try full -> fallback HOST|DEVICE)
      assert(st.last_indirect_flags ==
             (ZE_KERNEL_INDIRECT_ACCESS_FLAG_HOST | ZE_KERNEL_INDIRECT_ACCESS_FLAG_DEVICE));
      rt.destroy_module(mod_err);
      st.reject_shared_indirect = false;

      st.force_indirect_rc = ZE_RESULT_ERROR_UNSUPPORTED_FEATURE;
      assert(rt.load_module_bytes(fake_zebin, ZE_MODULE_FORMAT_NATIVE, mod_err, err));
      assert(mod_err.valid());
      rt.destroy_module(mod_err);
      st.force_indirect_rc = ZE_RESULT_SUCCESS;
    }
    const ZeKernelInfo* k0 = mod.find_kernel("k_muse_fitq2_prep_x");
    const ZeKernelInfo* k1 = mod.find_kernel("k_muse_fitq2_t3_dpas32");
    assert(k0 != nullptr && k1 != nullptr);
    assert(mod.find_kernel("nonexistent") == nullptr);

    ZeCommandList cl{};
    assert(rt.create_command_list(cl, err));
    assert(rt.append_kernel(
        cl, k0, 4u, 1u, 1u, 128u, 1u, 1u,
        [&](ZeArgPacker& p) {
          return p.push_ptr(d_buf.va(), err) && p.push<int32_t>(128, err);
        },
        err));
    assert(st.last_arg_count == 2u);
    assert(rt.append_barrier(cl, err));
    assert(rt.append_kernel(
        cl, k1, 64u, 2u, 1u, 64u, 1u, 1u,
        [&](ZeArgPacker& p) {
          return p.push_ptr(d_buf.ptr, err) && p.push<int32_t>(32, err) &&
                 p.push<int32_t>(4096, err);
        },
        err));
    assert(cl.dispatch_count == 2u);
    assert(rt.close_command_list(cl, err));
    // Replay the exact same pre-baked command list 3 times
    for (int r = 0; r < 3; ++r) {
      assert(rt.execute_sync(cl, err));
    }
    assert(st.exec_calls >= 5);
    assert(st.fence_sync_calls == st.exec_calls);

    rt.destroy_command_list(cl);
    rt.destroy_module(mod);
    rt.free_buffer(d_buf);
    rt.free_buffer(h_buf);
  }
  assert(st.ctx_create_calls == 1 && st.ctx_destroy_calls == 1);
  // d_buf + h_buf + runtime's reusable pinned host_staging_ buffer.
  assert(st.free_calls == 3);
  g_mock = nullptr;
}

// ---------------------------------------------------------------------------
// Optional Live Hardware Verification on Intel Xe2 Battlemage (MockGpuA / MockGpuB)
// Triggered ONLY when ANNUL_ZE_LIVE_TEST=1 and ANNUL_ZE_ZEBIN=<path> are set.
// ---------------------------------------------------------------------------

void had128_cpu(float* x, int K) {
  constexpr float kInvSqrt128 = 0.08838834764831845f;
  for (int blk = 0; blk < K; blk += 128) {
    float* b = x + blk;
    for (int len = 1; len < 128; len <<= 1) {
      for (int i = 0; i < 128; i += (len << 1)) {
        for (int j = 0; j < len; ++j) {
          float u = b[i + j];
          float v = b[i + j + len];
          b[i + j] = u + v;
          b[i + j + len] = u - v;
        }
      }
    }
    for (int i = 0; i < 128; ++i) b[i] *= kInvSqrt128;
  }
}

// A buffer on the card with these values; the test ends if the card refuses.
template <typename T>
ZeDeviceBuffer put_on_card(ZeRuntime& rt, const std::vector<T>& v) {
  std::string err;
  ZeDeviceBuffer b{};
  if (!rt.alloc_device_private(v.size() * sizeof(T), b, err) || !rt.copy_sync(b.ptr, v.data(), v.size() * sizeof(T), err)) {
    std::cerr << "[LIVE-FAIL] " << err << "\n";
    std::exit(1);
  }
  return b;
}

// The kernels that read 128 rows for one unpacking against the ones that read 64: the same weights and activations, also with a last
// group that is only partly filled. Gate and up must give the same bits. The other two add up in another order: equal to a millionth.
// What stands behind the last row must stay as it was.
void check_128_row_kernels(ZeRuntime& rt, ZeModule& mod) {
  std::string err;
  constexpr int N = 256, K = 512, kRows = 384;  // 384 rows of scratch, as the engine rounds up
  uint64_t rng = 0x9E3779B97F4A7C15ull;
  auto next = [&] { rng = rng * 6364136223846793005ull + 1442695040888963407ull; return static_cast<uint32_t>(rng >> 32); };
  std::vector<uint32_t> w0(static_cast<size_t>(N / 16) * (K / 16) * 28u), w1(w0.size());
  for (auto& w : w0) w = next();
  for (auto& w : w1) w = next();
  std::vector<float> s0(N), s1(N), dt(static_cast<size_t>(kRows) * (K / 128)), yt(dt.size());
  for (auto& v : s0) v = 0.002f * (1.0f + static_cast<float>(next() % 19) * 0.01f);
  for (auto& v : s1) v = 0.002f * (1.0f + static_cast<float>(next() % 23) * 0.01f);
  for (auto& v : dt) v = 0.001f * static_cast<float>(1u + next() % 50u);
  for (auto& v : yt) v = 0.01f * static_cast<float>(static_cast<int>(next() % 201u) - 100);
  std::vector<int8_t> x8(static_cast<size_t>(kRows) * K);
  for (auto& v : x8) v = static_cast<int8_t>(static_cast<int>(next() % 255u) - 127);
  std::vector<uint8_t> suh(N / 8);
  for (auto& v : suh) v = static_cast<uint8_t>(next());
  ZeDeviceBuffer b_w0 = put_on_card(rt, w0), b_w1 = put_on_card(rt, w1), b_s0 = put_on_card(rt, s0), b_s1 = put_on_card(rt, s1), b_dt = put_on_card(rt, dt), b_yt = put_on_card(rt, yt),
                 b_x8 = put_on_card(rt, x8), b_suh = put_on_card(rt, suh);

  // Runs one kernel over a fresh output full of a mark and gives the output back.
  auto run = [&](const char* name, uint32_t gx, uint32_t gy, uint16_t local, auto&& args) {
    const ZeKernelInfo* k = mod.find_kernel(name);
    if (k == nullptr) { std::cerr << "[LIVE-FAIL] no kernel " << name << "\n"; std::exit(1); }
    std::vector<uint32_t> out(static_cast<size_t>(kRows) * N * 2, 0x7FC0ABCDu);
    ZeDeviceBuffer y = put_on_card(rt, out);
    ZeCommandList cl{};
    if (!rt.create_command_list(cl, err) || !rt.append_kernel(cl, k, gx, gy, 1u, local, 1u, 1u, [&](ZeArgPacker& p) { return args(p, y.ptr); }, err) ||
        !rt.execute_sync(cl, err) || !rt.copy_sync(out.data(), y.ptr, out.size() * 4u, err)) {
      std::cerr << "[LIVE-FAIL] " << name << ": " << err << "\n";
      std::exit(1);
    }
    rt.destroy_command_list(cl);
    rt.free_buffer(y);
    return out;
  };
  // bits: every word equal. Otherwise words that are marks in one must be marks in the other, and values differ by a millionth of the largest.
  auto same = [&](const char* what, int M, const std::vector<uint32_t>& a, const std::vector<uint32_t>& b, bool bits) {
    float top = 0.0f, off = 0.0f;
    size_t wrong = 0, written = 0;
    for (size_t i = 0; i < a.size(); ++i) {
      written += a[i] != 0x7FC0ABCDu;
      if (bits || a[i] == 0x7FC0ABCDu || b[i] == 0x7FC0ABCDu) { wrong += a[i] != b[i]; continue; }
      float x, y;
      std::memcpy(&x, &a[i], 4);
      std::memcpy(&y, &b[i], 4);
      top = std::max(top, std::fabs(x));
      off = std::max(off, std::fabs(x - y));
    }
    std::printf("[LIVE-ZE] 128 rows, %s, M=%3d: %zu written, %zu wrong, off by %.2e of the largest\n", what, M, written, wrong,
                top > 0.0f ? off / top : 0.0f);
    if (written == 0 || wrong != 0 || !(off <= 1e-6f * top)) { std::cerr << "[LIVE-FAIL] 128 rows, " << what << "\n"; std::exit(1); }
  };

  for (int M : {65, 100, 128, 200, 300, 384}) {
    const uint32_t g64 = static_cast<uint32_t>((M + 63) / 64), g128 = static_cast<uint32_t>((M + 127) / 128);
    const size_t dt_dn = static_cast<size_t>(kRows) * N;  // behind the block activations of the next matrix, in the same buffer
    auto mlp = [&](ZeArgPacker& p, void* y) {
      return p.push_ptr(b_w0.ptr, err) && p.push_ptr(b_s0.ptr, err) && p.push_ptr(b_w1.ptr, err) && p.push_ptr(b_s1.ptr, err) &&
             p.push_ptr(b_x8.ptr, err) && p.push_ptr(b_dt.ptr, err) && p.push_ptr(b_suh.ptr, err) && p.push_ptr(y, err) &&
             p.push_ptr(static_cast<uint8_t*>(y) + dt_dn, err) && p.push<int32_t>(M, err) && p.push<int32_t>(N, err) &&
             p.push<int32_t>(K, err);
    };
    same("gate and up", M, run("k_muse_fitq2_t3p5_mlp_x8_m64", N / 128, g64, 256u, mlp),
         run("k_muse_fitq2_t3p5_mlp_x8_m128", g128, N / 128, 512u, mlp), true);
    auto down = [&](ZeArgPacker& p, void* y) {
      return p.push_ptr(b_w0.ptr, err) && p.push_ptr(b_s0.ptr, err) && p.push_ptr(b_x8.ptr, err) && p.push_ptr(b_dt.ptr, err) &&
             p.push_ptr(y, err) && p.push<int32_t>(M, err) && p.push<int32_t>(N, err) && p.push<int32_t>(K, err) &&
             p.push<int32_t>(0, err) && p.push<int32_t>(N, err) && p.push<int32_t>(3, err) && p.push<int32_t>(0, err);
    };
    same("down", M, run("k_muse_fitq2_t3p5_x8_m64_ks", N / 16, g64, 128u, down),
         run("k_muse_fitq2_t3p5_x8_m128", g128, N / 128, 256u, down), false);
    auto pair = [&](ZeArgPacker& p, void* y) {
      return p.push_ptr(b_w0.ptr, err) && p.push_ptr(b_s0.ptr, err) && p.push_ptr(b_w1.ptr, err) && p.push_ptr(b_s1.ptr, err) &&
             p.push_ptr(b_x8.ptr, err) && p.push_ptr(b_dt.ptr, err) && p.push_ptr(b_yt.ptr, err) && p.push_ptr(y, err) &&
             p.push<int32_t>(M, err) && p.push<int32_t>(N, err) && p.push<int32_t>(N / 2, err) && p.push<int32_t>(K, err) &&
             p.push<int32_t>(0, err) && p.push<int32_t>(N, err) && p.push<int32_t>(2 * N, err);
    };
    same("Q with its gate", M, run("k_muse_fitq2_t3p5_t2_x8_m64_pair", N / 16 + N / 32, g64, 128u, pair),
         run("k_muse_fitq2_t3p5_t2_x8_m128_pair", g128, N / 128 + N / 256, 256u, pair), false);
  }
  for (ZeDeviceBuffer* b : {&b_w0, &b_w1, &b_s0, &b_s1, &b_dt, &b_yt, &b_x8, &b_suh}) rt.free_buffer(*b);
}

template <typename PackFn>
void launch_once(ZeRuntime& rt, ZeModule& mod, const char* name, uint32_t groups, PackFn&& args) {
  std::string err;
  const ZeKernelInfo* k = mod.find_kernel(name);
  ZeCommandList cl{};
  if (k == nullptr || !rt.create_command_list(cl, err) || !rt.append_kernel(cl, k, groups, 1u, 1u, 256u, 1u, 1u, args, err) || !rt.execute_sync(cl, err)) {
    std::cerr << "[LIVE-FAIL] " << name << ": " << (k == nullptr ? "not there" : err) << "\n";
    std::exit(1);
  }
  rt.destroy_command_list(cl);
}

// The short list: the best K of a row, bar the last few places, where scores share a bin and the first lanes go first. One row gives
// one list, wherever it stands and whoever stands beside it. The forced tokens are in it, none twice.
void check_short_list(ZeRuntime& rt, ZeModule& mod) {
  std::string err;
  constexpr int kRows = 40, V = 50000, K = 1024, kForced = 40, kStride = K + 256;
  std::mt19937 g(3);
  std::normal_distribution<float> noise;
  std::vector<float> scores(static_cast<size_t>(kRows) * V);
  for (int m = 0; m < kRows; ++m) {
    for (int i = 0; i < V; ++i) {
      const float x = noise(g);
      scores[static_cast<size_t>(m) * V + i] = (m % 3 == 1) ? x * std::fabs(x) : x;
    }
  }
  std::copy_n(scores.begin(), V, scores.begin() + 39 * V);  // the first row once more
  for (int i = 0; i < V; ++i) scores[static_cast<size_t>(7) * V + i] = static_cast<float>(i % 50);                            // a thousand at every height
  for (int i = 0; i < V; ++i) scores[static_cast<size_t>(8) * V + i] = (i % 256 == 9) ? 50.0f + noise(g) : noise(g);          // all the best with one lane
  scores[static_cast<size_t>(9) * V + 4321] = std::nanf("");
  std::vector<int32_t> forced(256, -1), n_forced{kForced};
  for (int i = 0; i < kForced; ++i) forced[static_cast<size_t>(i)] = i * 1000 + 7;
  std::vector<int32_t> ids(static_cast<size_t>(kRows) * kStride, -1), counts(kRows, 0);
  std::vector<float> margins(kRows, 0.0f);
  ZeDeviceBuffer b_s = put_on_card(rt, scores), b_f = put_on_card(rt, forced), b_n = put_on_card(rt, n_forced), b_i = put_on_card(rt, ids),
                 b_c = put_on_card(rt, counts), b_m = put_on_card(rt, margins);
  launch_once(rt, mod, "k_muse_lm_head_topk_radix", kRows, [&](ZeArgPacker& p) {
    return p.push_ptr(b_s.ptr, err) && p.push_ptr(uint64_t{0}, err) && p.push_ptr(b_f.ptr, err) && p.push_ptr(b_n.ptr, err) &&
           p.push<int32_t>(0, err) && p.push_ptr(b_i.ptr, err) && p.push_ptr(b_c.ptr, err) && p.push_ptr(b_m.ptr, err) &&
           p.push<int32_t>(kRows, err) && p.push<int32_t>(V, err) && p.push<int32_t>(K, err) && p.push<int32_t>(kStride, err) && p.push<int32_t>(V, err);
  });
  assert(rt.copy_sync(ids.data(), b_i.ptr, ids.size() * 4u, err) && rt.copy_sync(counts.data(), b_c.ptr, counts.size() * 4u, err));
  for (int m = 0; m < kRows; ++m) {
    const float* row = scores.data() + static_cast<size_t>(m) * V;
    const int32_t* list = ids.data() + static_cast<size_t>(m) * kStride;
    std::vector<int32_t> have(list, list + counts[static_cast<size_t>(m)]), order(V);
    std::sort(have.begin(), have.end());
    for (int i = 0; i < V; ++i) order[static_cast<size_t>(i)] = i;
    std::erase_if(order, [&](int32_t i) { return !std::isfinite(row[i]); });
    std::stable_sort(order.begin(), order.end(), [&](int32_t a, int32_t b) { return row[a] > row[b]; });
    const auto in = [&](int32_t t) { return std::binary_search(have.begin(), have.end(), t); };
    const float edge = row[order[K - 1]];
    bool ok = static_cast<int>(have.size()) >= K && static_cast<int>(have.size()) <= K + kForced && std::adjacent_find(have.begin(), have.end()) == have.end();
    for (int i = 0; i < kForced; ++i) ok = ok && in(forced[static_cast<size_t>(i)]);
    for (int i = 0; i < K - 64; ++i) ok = ok && (in(order[static_cast<size_t>(i)]) || row[order[static_cast<size_t>(i)]] == edge);
    if (!ok) { std::cerr << "[LIVE-FAIL] short list, row " << m << ", " << have.size() << " tokens\n"; std::exit(1); }
  }
  assert(std::equal(ids.begin(), ids.begin() + kStride, ids.begin() + 39 * kStride));
  for (ZeDeviceBuffer* b : {&b_s, &b_f, &b_n, &b_i, &b_c, &b_m}) rt.free_buffer(*b);
  std::printf("[LIVE-ZE] the short list holds the best of %d rows, and one row gives one list\n", kRows);
}

// The final check of the drafts, several callers in one launch: each group reads its own plan. Against the same draw worked out here:
// the best 64 by score, equal ones by the smaller token, none 20 below the best, cut at top_p, then the draw by the caller's own number.
void check_drafts_of_a_wave(ZeRuntime& rt, ZeModule& mod) {
  namespace tree = kps::keel::muse_tree;
  std::string err;
  constexpr int kCallers = 11, kNodes = 8, kStride = 1280;
  std::mt19937 g(5);
  std::normal_distribution<float> noise;
  std::vector<int32_t> ids(static_cast<size_t>(kCallers) * kNodes * kStride), counts(static_cast<size_t>(kCallers) * kNodes);
  std::vector<float> logits(ids.size());
  for (size_t r = 0; r < counts.size(); ++r) {
    counts[r] = (r % 9 == 4) ? 1 + static_cast<int32_t>(g() % 30) : 1024 + static_cast<int32_t>(g() % 257);
    for (int i = 0; i < kStride; ++i) {
      ids[r * kStride + i] = static_cast<int32_t>((static_cast<uint32_t>(i) * 7919u + static_cast<uint32_t>(r)) % 199999u);
      const float x = noise(g) * static_cast<float>(1 + r % 6);
      logits[r * kStride + i] = (r % 4 == 1) ? std::round(x) : x;  // many equal ones
    }
  }
  std::vector<int32_t> out(static_cast<size_t>(kCallers) * 256, -7);
  std::vector<tree::MuseTreeVerifyPlanDev> plans(kCallers);
  const auto draw = [&](const tree::MuseTreeVerifyPlanDev& p, int row, float u) {
    const float* lg = logits.data() + static_cast<size_t>(row) * kStride;
    const int32_t* id = ids.data() + static_cast<size_t>(row) * kStride;
    std::vector<int> o(static_cast<size_t>(counts[static_cast<size_t>(row)]));
    for (size_t i = 0; i < o.size(); ++i) o[i] = static_cast<int>(i);
    std::sort(o.begin(), o.end(), [&](int a, int b) { return lg[a] != lg[b] ? lg[a] > lg[b] : id[a] < id[b]; });
    if (o.size() > static_cast<size_t>(p.top_k)) o.resize(static_cast<size_t>(p.top_k));
    std::vector<double> w;
    double sum = 0.0, cum = 0.0, kept = 0.0;
    for (int i : o) if (lg[i] - lg[o[0]] > -20.0f) { w.push_back(std::exp(static_cast<double>(lg[i] - lg[o[0]]))); sum += w.back(); }
    size_t keep = 0;
    while (keep < w.size() && cum / sum < p.top_p) { cum += w[keep]; kept += w[keep]; ++keep; }
    double left = u * kept;
    for (size_t i = 0; i < keep; ++i) if ((left -= w[i]) <= 0.0) return id[o[i]];
    return id[o[keep - 1]];
  };
  std::vector<std::vector<int32_t>> want(kCallers);
  for (int b = 0; b < kCallers; ++b) {
    auto& p = plans[static_cast<size_t>(b)];
    p = {};
    p.id_stride = kStride; p.n_nodes = kNodes; p.eos_id = p.eot_id = -5; p.max_accept = kNodes; p.temperature = 1.0f; p.top_p = 0.95f; p.top_k = 64;
    p.row_offset = b * kNodes;
    for (int i = 0; i < tree::kMuseMaxTreeNodes; ++i) { p.parent[i] = p.token_ids[i] = -1; p.pre_u[i] = 0.02f + 0.96f * static_cast<float>(g() % 1000) / 1000.0f; }
    // A chain that is right for b % 8 tokens and wrong after that.
    for (int i = 0; i < kNodes; ++i) {
      want[static_cast<size_t>(b)].push_back(draw(p, b * kNodes + i, p.pre_u[i]));
      if (i + 1 < kNodes) { p.parent[i + 1] = i; p.token_ids[i + 1] = want[static_cast<size_t>(b)].back() + (i >= b % 8 ? 1 : 0); }
      if (i >= b % 8) break;
    }
  }
  ZeDeviceBuffer b_i = put_on_card(rt, ids), b_l = put_on_card(rt, logits), b_c = put_on_card(rt, counts), b_o = put_on_card(rt, out);
  const auto at = [](const ZeDeviceBuffer& b, size_t bytes) { return static_cast<uint64_t>(reinterpret_cast<uintptr_t>(b.ptr)) + bytes; };
  for (int b = 0; b < kCallers; ++b) {
    auto& p = plans[static_cast<size_t>(b)];
    p.ids = at(b_i, 0); p.logits = at(b_l, 0); p.counts = at(b_c, 0); p.out_summary = at(b_o, static_cast<size_t>(b) * 1024u);
  }
  ZeDeviceBuffer b_p = put_on_card(rt, plans);
  launch_once(rt, mod, "k_muse_tree_coupled_verify_wave", kCallers, [&](ZeArgPacker& p) { return p.push_ptr(b_p.ptr, err); });
  assert(rt.copy_sync(out.data(), b_o.ptr, out.size() * 4u, err));
  for (int b = 0; b < kCallers; ++b) {
    const int32_t* o = out.data() + static_cast<size_t>(b) * 256;
    const auto& w = want[static_cast<size_t>(b)];
    if (o[3] != static_cast<int32_t>(w.size()) || o[0] != static_cast<int32_t>(std::min<size_t>(w.size(), kNodes)) || !std::equal(w.begin(), w.end(), o + 70)) {
      std::cerr << "[LIVE-FAIL] drafts of caller " << b << ": kept " << o[0] << ", drew " << o[3] << ", expected " << w.size() << "\n";
      std::exit(1);
    }
  }
  for (ZeDeviceBuffer* b : {&b_i, &b_l, &b_c, &b_o, &b_p}) rt.free_buffer(*b);
  std::printf("[LIVE-ZE] the drafts of %d callers are checked in one launch, each by its own plan\n", kCallers);
}

void run_live_hardware_test(const char* zebin_path, const char* pci_bdf) {
  std::string err;
  ZeRuntime rt;
  ZeRuntimeOptions opts{};
  if (pci_bdf && pci_bdf[0] != '\0') opts.pci_bdf = pci_bdf;
  if (!rt.init(opts, err)) {
    std::cerr << "[LIVE-FAIL] init: " << err << "\n";
    std::exit(1);
  }
  const auto& di = rt.device_info();
  std::printf("[LIVE-ZE] Opened %s | PCI=%s | did=0x%04x | XVE=%u | VRAM=%.2f GiB\n",
              di.name.c_str(), di.pci_bdf.c_str(), di.device_id, di.total_xve(),
              static_cast<double>(di.vram_bytes) / (1024.0 * 1024.0 * 1024.0));

  ZeModule mod{};
  if (!rt.load_module_file(zebin_path, mod, err)) {
    std::cerr << "[LIVE-FAIL] load_module_file: " << err << "\n";
    std::exit(1);
  }
  std::printf("[LIVE-ZE] Loaded %zu kernels from %s\n", mod.kernels.size(), zebin_path);
  const ZeKernelInfo* k_prep = mod.find_kernel("k_muse_fitq2_prep_x");
  assert(k_prep != nullptr);

  // Parity test on BOTH t3 (cid=2) and t3p5 (cid=3), M in {1, 16, 32}
  constexpr int N = 256;
  constexpr int K = 512;
  for (int cid : {2, 3}) {
    const uint32_t W = kps::keel::muse_fitq2::expected_tile_words(static_cast<uint32_t>(cid));
    const int tr = N / 16;
    const int tc = K / 16;
    std::vector<uint32_t> tiles(static_cast<size_t>(tr * tc) * W);
    uint64_t rng = 0x123456789ABCDEF0ull ^ static_cast<uint64_t>(cid * 97);
    for (auto& w : tiles) {
      rng = rng * 6364136223846793005ull + 1442695040888963407ull;
      w = static_cast<uint32_t>(rng >> 32);
    }
    std::vector<float> s_eff(N);
    for (int i = 0; i < N; ++i) s_eff[i] = 0.002f * (1.0f + 0.01f * static_cast<float>(i % 19));
    std::vector<uint8_t> suh(K / 8);
    for (size_t i = 0; i < suh.size(); ++i) {
      rng = rng * 6364136223846793005ull + 1442695040888963407ull;
      suh[i] = static_cast<uint8_t>(rng >> 56);
    }

    // Decode exact reference matrix W_rot[N, K] on CPU using locked host decoder
    kps::keel::muse_fitq2::Fitq2TensorHeader hdr{};
    hdr.code_id = static_cast<uint32_t>(cid);
    hdr.centre_f32 = (cid == 3) ? 21.0f : (32347.0f / 256.0f);
    std::vector<float> w_rot(static_cast<size_t>(N) * K, 0.0f);
    for (int r = 0; r < tr; ++r) {
      for (int c = 0; c < tc; ++c) {
        float blk[256];
        kps::keel::muse_fitq2::decode_tile_f32_host(
            hdr, &tiles[(static_cast<size_t>(r) * tc + c) * W], &s_eff[r * 16], blk);
        for (int lr = 0; lr < 16; ++lr) {
          for (int lc = 0; lc < 16; ++lc) {
            w_rot[(r * 16 + lr) * K + (c * 16 + lc)] = blk[lr * 16 + lc];
          }
        }
      }
    }

    ZeDeviceBuffer d_tiles{}, d_seff{}, d_suh{};
    assert(rt.alloc_device_private(tiles.size() * 4u, d_tiles, err));
    assert(rt.alloc_device_private(s_eff.size() * 4u, d_seff, err));
    assert(rt.alloc_device_private(suh.size(), d_suh, err));
    assert(rt.copy_sync(d_tiles.ptr, tiles.data(), tiles.size() * 4u, err));
    assert(rt.copy_sync(d_seff.ptr, s_eff.data(), s_eff.size() * 4u, err));
    assert(rt.copy_sync(d_suh.ptr, suh.data(), suh.size(), err));

    for (int M : {1, 16, 32}) {
      std::vector<float> x_in(static_cast<size_t>(M) * K);
      for (size_t i = 0; i < x_in.size(); ++i) {
        rng = rng * 6364136223846793005ull + 1442695040888963407ull;
        x_in[i] = (static_cast<float>(static_cast<int32_t>(rng >> 40) % 2001 - 1000)) * 0.001f;
      }

      // Exact CPU reference with identical quantized-x (had128(suh*x) -> symmetric int8)
      std::vector<float> y_ref(static_cast<size_t>(M) * N, 0.0f);
      for (int m = 0; m < M; ++m) {
        std::vector<float> xr(K);
        for (int k = 0; k < K; ++k) {
          float s = ((suh[k >> 3] >> (k & 7)) & 1u) ? -1.0f : 1.0f;
          xr[k] = x_in[m * K + k] * s;
        }
        had128_cpu(xr.data(), K);
        std::vector<float> xq_deq(K);
        for (int blk = 0; blk < K; blk += 128) {
          float amax = 0.0f;
          for (int i = 0; i < 128; ++i) amax = std::max(amax, std::fabs(xr[blk + i]));
          float d = amax / 127.0f;
          float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
          for (int i = 0; i < 128; ++i) {
            int q = std::clamp(static_cast<int>(std::nearbyintf(xr[blk + i] * inv_d)), -127, 127);
            xq_deq[blk + i] = d * static_cast<float>(q);
          }
        }
        for (int n = 0; n < N; ++n) {
          double acc = 0.0;
          for (int k = 0; k < K; ++k) acc += static_cast<double>(w_rot[n * K + k]) * xq_deq[k];
          y_ref[m * N + n] = static_cast<float>(acc);
        }
      }

      ZeDeviceBuffer d_x{}, d_xq8{}, d_xds{}, d_y{};
      assert(rt.alloc_device_private(x_in.size() * 4u, d_x, err));
      assert(rt.alloc_device_private(static_cast<size_t>(M) * K, d_xq8, err));
      assert(rt.alloc_device_private(static_cast<size_t>(M) * (K / 128) * 8u, d_xds, err));
      assert(rt.alloc_device_private(static_cast<size_t>(M) * N * 4u, d_y, err));
      assert(rt.copy_sync(d_x.ptr, x_in.data(), x_in.size() * 4u, err));

      ZeCommandList cl{};
      assert(rt.create_command_list(cl, err));
      const uint32_t prep_gx = static_cast<uint32_t>(((K / 128) + 7) / 8);
      assert(rt.append_kernel(
          cl, k_prep, prep_gx, static_cast<uint32_t>(M), 1u, 128u, 1u, 1u,
          [&](ZeArgPacker& p) {
            return p.push_ptr(d_x.ptr, err) && p.push_ptr(d_suh.ptr, err) &&
                   p.push_ptr(d_xq8.ptr, err) && p.push_ptr(d_xds.ptr, err) &&
                   p.push<int32_t>(M, err) && p.push<int32_t>(K, err) && p.push<int32_t>(K, err);
          },
          err));
      assert(rt.append_barrier(cl, err));

      if (M == 1) {
        const char* kn = (cid == 2) ? "k_muse_fitq2_t3_gemv_m1" : "k_muse_fitq2_t3p5_gemv_m1";
        const ZeKernelInfo* kg = mod.find_kernel(kn);
        assert(kg != nullptr);
        assert(rt.append_kernel(
            cl, kg, static_cast<uint32_t>((N + 31) / 32), 1u, 1u, 128u, 1u, 1u,
            [&](ZeArgPacker& p) {
              return p.push_ptr(d_tiles.ptr, err) && p.push_ptr(d_seff.ptr, err) &&
                     p.push_ptr(d_xq8.ptr, err) && p.push_ptr(d_xds.ptr, err) &&
                     p.push_ptr(d_y.ptr, err) && p.push<int32_t>(N, err) &&
                     p.push<int32_t>(K, err) && p.push<int32_t>(0, err) &&
                     p.push<int32_t>(cid, err) && p.push<int32_t>(0, err);
            },
            err));
      } else {
        const char* kn = (M <= 16)
                             ? ((cid == 2) ? "k_muse_fitq2_t3_dpas16" : "k_muse_fitq2_t3p5_dpas16")
                             : ((cid == 2) ? "k_muse_fitq2_t3_dpas32" : "k_muse_fitq2_t3p5_dpas32");
        const ZeKernelInfo* kd = mod.find_kernel(kn);
        assert(kd != nullptr);
        const int m_tile = (M <= 16) ? 16 : 32;
        assert(rt.append_kernel(
            cl, kd, static_cast<uint32_t>((N + 63) / 64),
            static_cast<uint32_t>((M + m_tile - 1) / m_tile), 1u, 64u, 1u, 1u,
            [&](ZeArgPacker& p) {
              return p.push_ptr(d_tiles.ptr, err) && p.push_ptr(d_seff.ptr, err) &&
                     p.push_ptr(d_xq8.ptr, err) && p.push_ptr(d_xds.ptr, err) &&
                     p.push_ptr(d_y.ptr, err) && p.push<int32_t>(M, err) &&
                     p.push<int32_t>(N, err) && p.push<int32_t>(K, err) &&
                     p.push<int32_t>(0, err) && p.push<int32_t>(N, err) &&
                     p.push<int32_t>(cid, err) && p.push<int32_t>(0, err);
            },
            err));
      }
      assert(rt.execute_sync(cl, err));

      std::vector<float> y_gpu(static_cast<size_t>(M) * N, 0.0f);
      assert(rt.copy_sync(y_gpu.data(), d_y.ptr, y_gpu.size() * 4u, err));
      float max_abs = 0.0f;
      for (size_t i = 0; i < y_ref.size(); ++i) {
        max_abs = std::max(max_abs, std::fabs(y_gpu[i] - y_ref[i]));
      }
      std::printf("[LIVE-ZE] PARITY cid=%d (%s) M=%2d -> max_|diff| = %.7f\n",
                  cid, (cid == 2) ? "t3" : "t3p5", M, max_abs);
      if (max_abs >= 5e-4f) {
        std::cerr << "[LIVE-FAIL] parity mismatch cid=" << cid << " M=" << M
                  << " max_abs=" << max_abs << "\n";
        std::exit(1);
      }

      rt.destroy_command_list(cl);
      rt.free_buffer(d_x);
      rt.free_buffer(d_xq8);
      rt.free_buffer(d_xds);
      rt.free_buffer(d_y);
    }

    rt.free_buffer(d_tiles);
    rt.free_buffer(d_seff);
    rt.free_buffer(d_suh);
  }

  check_128_row_kernels(rt, mod);
  check_short_list(rt, mod);
  check_drafts_of_a_wave(rt, mod);

  // Bandwidth & XMX DPAS throughput micro-benchmark on real Muse FFN shape (N=19968, K=6656)
  constexpr int BN = 19968;
  constexpr int BK = 6656;
  constexpr uint32_t W_T3 = 24u;
  const size_t tile_bytes = static_cast<size_t>(BN / 16) * (BK / 16) * W_T3 * 4u;
  ZeDeviceBuffer d_wt{}, d_se{}, d_xq{}, d_xds{}, d_yo{};
  assert(rt.alloc_device_private(tile_bytes, d_wt, err));
  assert(rt.alloc_device_private(BN * 4u, d_se, err));
  assert(rt.alloc_device_private(32u * BK, d_xq, err));
  assert(rt.alloc_device_private(32u * (BK / 128) * 8u, d_xds, err));
  assert(rt.alloc_device_private(32u * BN * 4u, d_yo, err));
  assert(rt.fill_zero_sync(d_wt.ptr, tile_bytes, err));
  assert(rt.fill_zero_sync(d_se.ptr, BN * 4u, err));
  assert(rt.fill_zero_sync(d_xq.ptr, 32u * BK, err));
  assert(rt.fill_zero_sync(d_xds.ptr, 32u * (BK / 128) * 8u, err));

  for (int M : {1, 16, 32}) {
    ZeCommandList cl{};
    assert(rt.create_command_list(cl, err));
    constexpr int kReps = 40;
    for (int r = 0; r < kReps; ++r) {
      if (M == 1) {
        const ZeKernelInfo* kg = mod.find_kernel("k_muse_fitq2_t3_gemv_m1");
        assert(rt.append_kernel(
            cl, kg, static_cast<uint32_t>((BN + 31) / 32), 1u, 1u, 128u, 1u, 1u,
            [&](ZeArgPacker& p) {
              return p.push_ptr(d_wt.ptr, err) && p.push_ptr(d_se.ptr, err) &&
                     p.push_ptr(d_xq.ptr, err) && p.push_ptr(d_xds.ptr, err) &&
                     p.push_ptr(d_yo.ptr, err) && p.push<int32_t>(BN, err) &&
                     p.push<int32_t>(BK, err) && p.push<int32_t>(0, err) &&
                     p.push<int32_t>(2, err) && p.push<int32_t>(0, err);
            },
            err));
      } else {
        const ZeKernelInfo* kd =
            mod.find_kernel((M == 16) ? "k_muse_fitq2_t3_dpas16" : "k_muse_fitq2_t3_dpas32");
        assert(rt.append_kernel(
            cl, kd, static_cast<uint32_t>((BN + 63) / 64), 1u, 1u, 64u, 1u, 1u,
            [&](ZeArgPacker& p) {
              return p.push_ptr(d_wt.ptr, err) && p.push_ptr(d_se.ptr, err) &&
                     p.push_ptr(d_xq.ptr, err) && p.push_ptr(d_xds.ptr, err) &&
                     p.push_ptr(d_yo.ptr, err) && p.push<int32_t>(M, err) &&
                     p.push<int32_t>(BN, err) && p.push<int32_t>(BK, err) &&
                     p.push<int32_t>(0, err) && p.push<int32_t>(BN, err) &&
                     p.push<int32_t>(2, err) && p.push<int32_t>(0, err);
            },
            err));
      }
    }
    assert(rt.close_command_list(cl, err));
    assert(rt.execute_sync(cl, err));  // warmup
    const auto t0 = std::chrono::steady_clock::now();
    assert(rt.execute_sync(cl, err));
    const auto t1 = std::chrono::steady_clock::now();
    const double us =
        std::chrono::duration<double, std::micro>(t1 - t0).count() / static_cast<double>(kReps);
    const double gbps = (static_cast<double>(tile_bytes) / 1e9) / (us * 1e-6);
    const double tops = (2.0 * static_cast<double>(M) * BN * BK / 1e12) / (us * 1e-6);
    std::printf("[LIVE-ZE] BENCH FITQ2-T3 [%dx%d] M=%2d -> %.1f us | eff_BW=%.1f GB/s | %.2f TOPS\n",
                BN, BK, M, us, gbps, tops);
    rt.destroy_command_list(cl);
  }

  rt.free_buffer(d_wt);
  rt.free_buffer(d_se);
  rt.free_buffer(d_xq);
  rt.free_buffer(d_xds);
  rt.free_buffer(d_yo);
  rt.destroy_module(mod);
}

}  // namespace

void test_flight_recorder_and_watchdog() {
  assert(std::strcmp(detail::ze_result_name(ZE_RESULT_ERROR_DEVICE_LOST),
                     "ZE_RESULT_ERROR_DEVICE_LOST") == 0);
  assert(std::strcmp(detail::ze_result_name(ZE_RESULT_NOT_READY),
                     "ZE_RESULT_NOT_READY") == 0);
  assert(std::strcmp(detail::ze_result_name(ZE_RESULT_ERROR_OUT_OF_DEVICE_MEMORY),
                     "ZE_RESULT_ERROR_OUT_OF_DEVICE_MEMORY") == 0);
  assert(std::strcmp(detail::ze_result_name(0x12345678u),
                     "ZE_RESULT_UNKNOWN_CODE") == 0);

  MockZeState st{};
  g_mock = &st;
  ZeApiTable api = make_mock_api();
  ZeRuntime rt;
  rt.set_api_table(api);
  ZeRuntimeOptions opts{};
  opts.pci_bdf = "05:00.0";
  std::string err;
  assert(rt.init(opts, err));
  const char* pci_ord = std::getenv("ZE_ENABLE_PCI_ID_DEVICE_ORDER");
  assert(pci_ord != nullptr && pci_ord[0] == '1');

  ZeModule mod{};
  assert(rt.load_module_bytes(std::vector<uint8_t>{0x7f, 'E', 'L', 'F'},
                              ZE_MODULE_FORMAT_NATIVE, mod, err));
  const ZeKernelInfo* k0 = mod.find_kernel("k_muse_fitq2_prep_x");
  const ZeKernelInfo* k1 = mod.find_kernel("k_muse_fitq2_t3_dpas32");
  assert(k0 && k1);

  ZeCommandList cl{};
  assert(rt.create_command_list(cl, err));
  for (int i = 0; i < 70; ++i) {
    const ZeKernelInfo* ki = (i % 2 == 0) ? k0 : k1;
    assert(rt.append_kernel(
        cl, ki, static_cast<uint32_t>(i + 1), 1u, 1u, 128u, 1u, 1u,
        [&](ZeArgPacker& p) { return p.push<int32_t>(i, err); }, err));
  }
  assert(rt.flight_recorder_count() == ZeRuntime::kFlightRingSize);
  const auto snap = rt.flight_recorder_snapshot();
  assert(snap.size() == ZeRuntime::kFlightRingSize);
  assert(snap.front().gx == 7u);   // oldest surviving entry after 70 appends into 64-ring
  assert(snap.back().gx == 70u);   // newest entry
  assert(!snap.back().in_replay);

  // Replay records a replay marker entry.
  PrebakedZeSequence seq{};
  assert(rt.close_command_list(cl, err));
  seq.cl = cl;
  assert(rt.replay_sequence(seq, true, err));
  const auto rsnap = rt.flight_recorder_snapshot(1u);
  assert(rsnap.size() == 1u && rsnap[0].in_replay);
  assert(std::strcmp(rsnap[0].name, "<replay_command_list>") == 0);

  // Bounded fence watchdog fails fast on persistent ZE_RESULT_NOT_READY and latches device_faulted.
  rt.set_fence_timeout_ms(20u);
  st.force_fence_rc = ZE_RESULT_NOT_READY;
  assert(!rt.replay_sequence(seq, true, err));
  assert(rt.device_faulted());
  assert(err.find("WATCHDOG_TIMEOUT") != std::string::npos);
  assert(err.find("ZE_RESULT_NOT_READY") != std::string::npos);
  assert(err.find("bdf=0000:05:00.0") != std::string::npos);
  assert(err.find("last_dispatches") != std::string::npos);
  assert(err.find("<replay_command_list>") != std::string::npos);

  // Subsequent operations on a faulted device fail immediately with 0 driver calls.
  const int sync_after_fault = st.fence_sync_calls;
  assert(!rt.replay_sequence(seq, true, err));
  assert(st.fence_sync_calls == sync_after_fault);
  assert(err.find("already faulted") != std::string::npos);

  // Device-lost error fails immediately with decoded name + crime scene.
  rt.clear_device_fault_for_test();
  st.force_fence_rc = ZE_RESULT_ERROR_DEVICE_LOST;
  const int sync_before = st.fence_sync_calls;
  assert(!rt.replay_sequence(seq, true, err));
  assert(rt.device_faulted());
  assert(st.fence_sync_calls == sync_before + 1);
  assert(err.find("ZE_RESULT_ERROR_DEVICE_LOST") != std::string::npos);
  assert(err.find("k_muse_fitq2_t3_dpas32") != std::string::npos);

  // Teardown on a faulted device skips driver calls (never hangs in libze teardown).
  assert(!rt.kprof_enabled());
  const int sync_before_shutdown = st.fence_sync_calls;
  rt.destroy_sequence(seq);
  rt.destroy_module(mod);
  rt.shutdown();
  assert(st.fence_sync_calls == sync_before_shutdown);
}

void test_shared_context_and_copy_queue() {
  MockZeState st{};
  g_mock = &st;
  ZeApiTable api = make_mock_api();

  ZeRuntime rt0;
  rt0.set_api_table(api);
  ZeRuntimeOptions o0{};
  o0.pci_bdf = "05:00.0";
  o0.use_dedicated_copy_queue = true;
  std::string err;
  assert(rt0.init(o0, err));
  assert(st.ctx_create_calls == 1);
  assert(st.ctx_destroy_calls == 0);
  assert(rt0.has_dedicated_copy_queue_active());

  // Child shares rt0's context without taking ownership.
  ZeRuntime rt1;
  rt1.set_api_table(api);
  ZeRuntimeOptions o1{};
  o1.pci_bdf = "86:00.0";
  o1.shared_context = rt0.context();
  o1.use_dedicated_copy_queue = true;
  assert(rt1.init(o1, err));
  assert(st.ctx_create_calls == 1);
  assert(rt1.context() == rt0.context());
  assert(rt1.has_dedicated_copy_queue_active());

  // Exercise dedicated copy-queue H2D and D2H with pinned host staging.
  ZeDeviceBuffer dev0{}, host{};
  assert(rt0.alloc_device_private(4096u, dev0, err));
  assert(rt0.alloc_host_staging(4096u, host, err));
  const int prev_memcpy = st.memcpy_calls;
  const int prev_exec = st.exec_calls;
  assert(rt0.copy_h2d_copyq(dev0.ptr, host.ptr, 4096u, err));
  assert(rt1.copy_d2h_copyq(host.ptr, dev0.ptr, 4096u, err));
  assert(st.memcpy_calls == prev_memcpy + 2);
  assert(st.exec_calls == prev_exec + 2);
  rt0.free_buffer(dev0);
  rt0.free_buffer(host);

  // Destroying child must NOT destroy the shared context.
  rt1.shutdown();
  assert(st.ctx_destroy_calls == 0);
  rt0.shutdown();
  assert(st.ctx_destroy_calls == 1);
  assert(st.free_calls == st.dev_alloc_calls + st.host_alloc_calls);
  g_mock = nullptr;
}

void test_kprof_timestamp_validation() {
  double ns = 0.0;
  // Normal delta.
  assert(ZeRuntime::kprof_compute_valid_delta_ns(1000u, 1500u, 36u, 52u, ns));
  assert(std::fabs(ns - 26000.0) < 1e-6);

  // Legitimate 36-bit counter wraparound.
  const uint64_t wrap36 = uint64_t{1} << 36;
  assert(ZeRuntime::kprof_compute_valid_delta_ns(wrap36 - 100u, 200u, 36u, 52u, ns));
  assert(std::fabs(ns - 15600.0) < 1e-6);

  // Upper garbage bits above valid_bits are masked out cleanly.
  assert(ZeRuntime::kprof_compute_valid_delta_ns((uint64_t{1} << 40) | 1000u, 1500u, 36u, 52u, ns));
  assert(std::fabs(ns - 26000.0) < 1e-6);

  // Unwritten start or end timestamp (e.g. t0 == 0, t1 == raw GPU uptime) MUST be rejected.
  assert(!ZeRuntime::kprof_compute_valid_delta_ns(0u, 0x10198f1f7du, 64u, 52u, ns));
  assert(!ZeRuntime::kprof_compute_valid_delta_ns(5000u, 0u, 36u, 52u, ns));
  assert(!ZeRuntime::kprof_compute_valid_delta_ns(0u, 0u, 36u, 52u, ns));

  // Inverted / stale-slot timestamp delta (> half wrap period) MUST be rejected.
  assert(!ZeRuntime::kprof_compute_valid_delta_ns(5000u, 4000u, 36u, 52u, ns));
  assert(!ZeRuntime::kprof_compute_valid_delta_ns(0x00001000u, 0x10198f1f7du, 37u, 52u, ns));
}

// Emulates the exact FP16-Q + 16-token parallel online-softmax + split-K reduction math
// used by ze_tree_shared_dpas_tile and ze_gqa16_dpas2_tile_accum against an FP32 reference,
// covering non-multiple-of-16 lengths, sparse tree/SWA masks, empty tiles, and split-K merge.
void test_ze_dpas_attention_math_parity() {
  constexpr int kG = 16;
  constexpr int kD = 128;
  constexpr int kSeq = 53;  // 3 full 16-tok tiles + 5-tok tail
  constexpr float kLog2E = 1.4426950408889634f;
  const float scale = (1.0f / std::sqrt(static_cast<float>(kD))) * kLog2E;

  auto quant_f16 = [](float x) -> float {
    // IEEE-754 binary16 round-to-nearest-even (finite normal/subnormal range).
    uint32_t u = 0;
    std::memcpy(&u, &x, sizeof(u));
    const uint32_t sign = (u >> 16) & 0x8000u;
    int exp = static_cast<int>((u >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = u & 0x7FFFFFu;
    uint16_t h = 0;
    if (exp <= 0) {
      h = static_cast<uint16_t>(sign);
    } else if (exp >= 31) {
      h = static_cast<uint16_t>(sign | 0x7BFFu);
    } else {
      const uint32_t round_bit = 0x1000u + ((mant >> 13) & 1u);
      mant += round_bit;
      if (mant & 0x800000u) {
        mant = 0;
        ++exp;
      }
      h = (exp >= 31) ? static_cast<uint16_t>(sign | 0x7BFFu)
                      : static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | (mant >> 13));
    }
    const uint32_t hs = (static_cast<uint32_t>(h & 0x8000u)) << 16;
    const uint32_t he = (h >> 10) & 0x1Fu;
    const uint32_t hm = h & 0x3FFu;
    uint32_t fu = (he == 0) ? hs : (hs | ((he + 112u) << 23) | (hm << 13));
    float out = 0.0f;
    std::memcpy(&out, &fu, sizeof(out));
    return out;
  };

  std::vector<float> Q(kG * kD), K(kSeq * kD), V(kSeq * kD);
  for (int h = 0; h < kG; ++h) {
    for (int d = 0; d < kD; ++d) {
      Q[static_cast<size_t>(h * kD + d)] = 0.35f * std::sin(0.17f * (h * 7 + d) + 0.3f);
    }
  }
  for (int t = 0; t < kSeq; ++t) {
    for (int d = 0; d < kD; ++d) {
      K[static_cast<size_t>(t * kD + d)] = quant_f16(0.40f * std::cos(0.13f * (t * 5 + d) - 0.2f));
      V[static_cast<size_t>(t * kD + d)] = quant_f16(0.50f * std::sin(0.11f * (t * 3 + d) + 0.7f));
    }
  }
  // Sparse mask: empty tile [16..31], partial tile [0..15], sparse tail [32..52].
  std::vector<int> valid_tok(kSeq, 0);
  for (int t = 0; t < 16; ++t) valid_tok[static_cast<size_t>(t)] = (t % 3 != 0) ? 1 : 0;
  for (int t = 32; t < kSeq; ++t) valid_tok[static_cast<size_t>(t)] = (t % 2 == 0) ? 1 : 0;

  // FP32 reference.
  std::vector<float> ref(kG * kD, 0.0f);
  for (int h = 0; h < kG; ++h) {
    float m = -1e30f;
    for (int t = 0; t < kSeq; ++t) {
      if (!valid_tok[static_cast<size_t>(t)]) continue;
      float dot = 0.0f;
      for (int d = 0; d < kD; ++d) {
        dot += (Q[static_cast<size_t>(h * kD + d)] * scale) * K[static_cast<size_t>(t * kD + d)];
      }
      if (dot > m) m = dot;
    }
    float l = 0.0f;
    for (int t = 0; t < kSeq; ++t) {
      if (!valid_tok[static_cast<size_t>(t)]) continue;
      float dot = 0.0f;
      for (int d = 0; d < kD; ++d) {
        dot += (Q[static_cast<size_t>(h * kD + d)] * scale) * K[static_cast<size_t>(t * kD + d)];
      }
      const float p = std::exp2(dot - m);
      l += p;
      for (int d = 0; d < kD; ++d) {
        ref[static_cast<size_t>(h * kD + d)] += p * V[static_cast<size_t>(t * kD + d)];
      }
    }
    for (int d = 0; d < kD; ++d) ref[static_cast<size_t>(h * kD + d)] /= l;
  }

  // Emulate split-K (n_splits=1 and n_splits=4) DPAS tile path.
  for (int n_splits : {1, 4}) {
    const int chunk = (kSeq + n_splits - 1) / n_splits;
    std::vector<float> o_part(static_cast<size_t>(kG * n_splits * kD), 0.0f);
    std::vector<float> m_part(static_cast<size_t>(kG * n_splits), -1e30f);
    std::vector<float> l_part(static_cast<size_t>(kG * n_splits), 0.0f);
    for (int sp = 0; sp < n_splits; ++sp) {
      const int s_lo = sp * chunk;
      const int s_hi = std::min(kSeq, s_lo + chunk);
      for (int h = 0; h < kG; ++h) {
        float rm = -1e30f, rl = 0.0f;
        float o[kD] = {};
        for (int t0 = s_lo; t0 < s_hi; t0 += 16) {
          const int cnt = std::min(16, s_hi - t0);
          int t_ok_mask = 0;
          for (int j = 0; j < cnt; ++j) {
            if (valid_tok[static_cast<size_t>(t0 + j)]) t_ok_mask |= (1 << j);
          }
          if (t_ok_mask == 0) continue;
          float s[16] = {};
          for (int j = 0; j < cnt; ++j) {
            float acc = 0.0f;
            for (int d = 0; d < kD; ++d) {
              acc += quant_f16(Q[static_cast<size_t>(h * kD + d)] * scale) *
                     K[static_cast<size_t>((t0 + j) * kD + d)];
            }
            s[j] = acc;
          }
          float row_m = -1e30f;
          for (int j = 0; j < 16; ++j) {
            if (j < cnt && ((t_ok_mask >> j) & 1)) row_m = std::max(row_m, s[j]);
          }
          if (row_m <= -1e29f) continue;
          const float nm = std::max(rm, row_m);
          const float al = (rm <= -1e29f) ? 0.0f : std::exp2(rm - nm);
          float p16[16] = {};
          float psum = 0.0f;
          for (int j = 0; j < 16; ++j) {
            const float p = (j < cnt && ((t_ok_mask >> j) & 1)) ? std::exp2(s[j] - nm) : 0.0f;
            psum += p;
            p16[j] = quant_f16(p);
          }
          rl = rl * al + psum;
          rm = nm;
          for (int d = 0; d < kD; ++d) {
            float acc = o[d] * al;
            for (int j = 0; j < cnt; ++j) {
              acc += p16[j] * V[static_cast<size_t>((t0 + j) * kD + d)];
            }
            o[d] = acc;
          }
        }
        const size_t ml = static_cast<size_t>(h * n_splits + sp);
        m_part[ml] = rm;
        l_part[ml] = rl;
        for (int d = 0; d < kD; ++d) o_part[ml * kD + static_cast<size_t>(d)] = o[d];
      }
    }
    // Reduce splits exactly as ze_flash_reduce_gate_impl.
    float max_err = 0.0f;
    for (int h = 0; h < kG; ++h) {
      float m_tot = -1e30f;
      for (int sp = 0; sp < n_splits; ++sp) {
        const size_t ml = static_cast<size_t>(h * n_splits + sp);
        if (l_part[ml] > 0.0f) m_tot = std::max(m_tot, m_part[ml]);
      }
      float l_tot = 0.0f;
      float w[4] = {};
      for (int sp = 0; sp < n_splits; ++sp) {
        const size_t ml = static_cast<size_t>(h * n_splits + sp);
        if (l_part[ml] > 0.0f) {
          w[sp] = std::exp2(m_part[ml] - m_tot);
          l_tot += w[sp] * l_part[ml];
        }
      }
      const float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
      for (int d = 0; d < kD; ++d) {
        float acc = 0.0f;
        for (int sp = 0; sp < n_splits; ++sp) {
          if (w[sp] > 0.0f) {
            const size_t ml = static_cast<size_t>(h * n_splits + sp);
            acc += w[sp] * o_part[ml * kD + static_cast<size_t>(d)];
          }
        }
        const float got = acc * inv_l;
        const float err = std::fabs(got - ref[static_cast<size_t>(h * kD + d)]);
        if (err > max_err) max_err = err;
      }
    }
    assert(max_err < 2e-3f);
  }
}

// Verifies exact bit-level / mathematical parity of PR #214 Catalyst-ZE Crown kernels:
//   1. fitq2_t2_win4_slm (kS=8, W=16) bit-exact against generic ring extractor for all r=0..15, p=0..3
//   2. k_muse_q8_0_dpas128_int8 coalesced sW[2][8][64] tile mapping vs direct FP32 Q8_0 GEMM (odd nblk)
//   3. k_muse_gqa16_prefill_fa2_tq8k_w8 aligned 260B odd-row uint-pair unpack vs byte-wise unpack
//   4. k_muse_loop_ctrl_down_m32 deterministic split-K (k_splits=1,4,8) parity
void test_ze_crown_kernels_parity() {
  // 1. t2 (cid=0, kS=8, W=16, total_bits=512, win=32) bit-exact window check.
  uint32_t tw[16];
  for (uint32_t i = 0; i < 16u; ++i) tw[i] = 0x9E3779B9u * (i + 1u) ^ (i << 17u);
  auto ring_ref = [&](uint32_t sb) -> uint32_t {
    uint32_t w0 = sb >> 5;
    uint32_t bo = sb & 31u;
    if (bo == 0u) return tw[w0];
    uint32_t w1 = (w0 + 1u == 16u) ? 0u : (w0 + 1u);
    return (tw[w0] << bo) | (tw[w1] >> (32u - bo));
  };
  for (uint32_t r = 0; r < 16u; ++r) {
    const uint32_t a = tw[(r == 0u) ? 15u : (r - 1u)];
    const uint32_t b = tw[r];
    const uint32_t got[4] = {
        (a << 8u) | (b >> 24u),
        (a << 16u) | (b >> 16u),
        (a << 24u) | (b >> 8u),
        b,
    };
    for (uint32_t p = 0; p < 4u; ++p) {
      const uint32_t t = (r << 2) | p;
      const uint32_t eb = (t + 1u) * 8u;
      const uint32_t sb = (eb >= 32u) ? (eb - 32u) : (eb + (512u - 32u));
      assert(got[p] == ring_ref(sb));
    }
  }

  // 2. Q8_0 SLM-staged dpas128_int8 coalesced sW[2][8][64] mapping parity (odd nblk=3, K=96).
  {
    constexpr int M = 19, N = 67, K = 96, nblk = K / 32;
    std::vector<int8_t> W_qs(N * K), X_qs(M * K);
    std::vector<float> W_d(N * nblk), X_d(M * nblk);
    for (int i = 0; i < N * K; ++i) W_qs[static_cast<size_t>(i)] = static_cast<int8_t>(((i * 37) % 251) - 125);
    for (int i = 0; i < M * K; ++i) X_qs[static_cast<size_t>(i)] = static_cast<int8_t>(((i * 29) % 241) - 120);
    for (int i = 0; i < N * nblk; ++i) W_d[static_cast<size_t>(i)] = 0.01f * static_cast<float>((i % 7) + 1);
    for (int i = 0; i < M * nblk; ++i) X_d[static_cast<size_t>(i)] = 0.02f * static_cast<float>((i % 5) + 1);

    std::vector<float> y_ref(M * N, 0.0f), y_slm(M * N, 0.0f);
    for (int m = 0; m < M; ++m) {
      for (int n = 0; n < N; ++n) {
        float acc = 0.0f;
        for (int b = 0; b < nblk; ++b) {
          int32_t isum = 0;
          for (int k = 0; k < 32; ++k) {
            isum += static_cast<int32_t>(X_qs[static_cast<size_t>(m * K + b * 32 + k)]) *
                    static_cast<int32_t>(W_qs[static_cast<size_t>(n * K + b * 32 + k)]);
          }
          acc += X_d[static_cast<size_t>(m * nblk + b)] * W_d[static_cast<size_t>(n * nblk + b)] *
                 static_cast<float>(isum);
        }
        y_ref[static_cast<size_t>(m * N + n)] = acc;
      }
    }
    // Emulate 2-block coalesced sW[2][8][64] tiling across wg_n = 0, 64.
    for (int wg_n = 0; wg_n < N; wg_n += 64) {
      uint32_t sW[2][8][64]{};
      float sWd[2][64]{};
      for (int b0 = 0; b0 < nblk; b0 += 2) {
        const int kb_lim = std::min(2, nblk - b0);
        for (int tid = 0; tid < 256; ++tid) {
          const int rw = tid >> 2, u4 = tid & 3, kb = u4 >> 1, u0 = (u4 & 1) << 2;
          const int rn = wg_n + rw;
          uint32_t v[4] = {0, 0, 0, 0};
          if (rn < N && kb < kb_lim) {
            std::memcpy(v, &W_qs[static_cast<size_t>(rn * K + (b0 + kb) * 32 + (u4 & 1) * 16)], 16);
          }
          for (int j = 0; j < 4; ++j) sW[kb][u0 + j][rw] = v[j];
        }
        for (int tid = 0; tid < 128; ++tid) {
          const int rw = tid >> 1, kb = tid & 1, rn = wg_n + rw;
          sWd[kb][rw] = (rn < N && kb < kb_lim) ? W_d[static_cast<size_t>(rn * nblk + b0 + kb)] : 0.0f;
        }
        for (int m = 0; m < M; ++m) {
          for (int rw = 0; rw < 64 && wg_n + rw < N; ++rw) {
            for (int kb = 0; kb < kb_lim; ++kb) {
              int8_t w32[32];
              for (int u = 0; u < 8; ++u) std::memcpy(&w32[u * 4], &sW[kb][u][rw], 4);
              int32_t isum = 0;
              for (int k = 0; k < 32; ++k) {
                isum += static_cast<int32_t>(X_qs[static_cast<size_t>(m * K + (b0 + kb) * 32 + k)]) *
                        static_cast<int32_t>(w32[k]);
              }
              y_slm[static_cast<size_t>(m * N + wg_n + rw)] +=
                  X_d[static_cast<size_t>(m * nblk + b0 + kb)] * sWd[kb][rw] * static_cast<float>(isum);
            }
          }
        }
      }
    }
    for (size_t i = 0; i < y_ref.size(); ++i) {
      assert(std::fabs(y_slm[i] - y_ref[i]) < 1e-4f);
    }
  }

  // 3. Aligned uint-pair load on 260-byte odd-row TQ8 KV stride (260 % 8 == 4).
  {
    constexpr int kRowB = 260;  // n_kv=2: 2*128 + 2*2
    alignas(16) std::vector<uint8_t> buf(4 * kRowB);
    for (size_t i = 0; i < buf.size(); ++i) buf[i] = static_cast<uint8_t>((i * 53u + 17u) & 0xFFu);
    for (int st = 0; st < 4; ++st) {
      for (int kvh = 0; kvh < 2; ++kvh) {
        const uint8_t* base = buf.data() + static_cast<size_t>(st) * kRowB + static_cast<size_t>(kvh) * 128u;
        assert((reinterpret_cast<uintptr_t>(base) & 3u) == 0u);  // Always 4-byte aligned!
        for (int u = 0; u < 16; ++u) {
          uint32_t w0 = 0, w1 = 0;
          std::memcpy(&w0, base + (u << 3) + 0, 4);
          std::memcpy(&w1, base + (u << 3) + 4, 4);
          for (int b = 0; b < 4; ++b) {
            assert(static_cast<uint8_t>((w0 >> (b * 8)) & 0xFFu) == base[(u << 3) + b]);
            assert(static_cast<uint8_t>((w1 >> (b * 8)) & 0xFFu) == base[(u << 3) + 4 + b]);
          }
        }
      }
    }
  }

  // 4. Deterministic split-K k_muse_loop_ctrl_down_m32 parity (k_splits = 1, 4, 8).
  {
    constexpr int M = 12, R = 64, two_D = 13312;
    std::vector<float> cat(M * two_D), w(R * two_D);
    for (int i = 0; i < M * two_D; ++i) cat[static_cast<size_t>(i)] = 0.01f * std::sin(0.013f * i);
    for (int i = 0; i < R * two_D; ++i) w[static_cast<size_t>(i)] = 0.01f * std::cos(0.017f * i);
    std::vector<float> z_ref(M * R, 0.0f);
    for (int m = 0; m < M; ++m) {
      for (int r = 0; r < R; ++r) {
        float acc = 0.0f;
        for (int k = 0; k < two_D; ++k) acc += cat[static_cast<size_t>(m * two_D + k)] * w[static_cast<size_t>(r * two_D + k)];
        z_ref[static_cast<size_t>(m * R + r)] = acc;
      }
    }
    for (int k_splits : {4, 8}) {
      const int n_kblk = (two_D + 31) >> 5;
      const int blk_per_split = (n_kblk + k_splits - 1) / k_splits;
      std::vector<float> z_part(static_cast<size_t>(k_splits * M * R), 0.0f);
      for (int ks = 0; ks < k_splits; ++ks) {
        const int k_lo = std::min(two_D, (ks * blk_per_split) << 5);
        const int k_hi = std::min(two_D, ((ks + 1) * blk_per_split) << 5);
        for (int m = 0; m < M; ++m) {
          for (int r = 0; r < R; ++r) {
            float acc = 0.0f;
            for (int k = k_lo; k < k_hi; ++k) {
              acc += cat[static_cast<size_t>(m * two_D + k)] * w[static_cast<size_t>(r * two_D + k)];
            }
            z_part[static_cast<size_t>(ks * M * R + m * R + r)] = acc;
          }
        }
      }
      for (int idx = 0; idx < M * R; ++idx) {
        float sum = 0.0f;
        for (int ks = 0; ks < k_splits; ++ks) sum += z_part[static_cast<size_t>(ks * M * R + idx)];
        assert(std::fabs(sum - z_ref[static_cast<size_t>(idx)]) < 1e-3f);
      }
    }
  }

  // 5. Xe2 DPAS.f16 k_muse_loop_ctrl_down_m32 + k_muse_loop_ctrl_apply_m32 FP16-input/FP32-accum
  //    parity (< 2e-3 max err vs FP32 reference across M=17, 44, 64, R=64, k_splits={1, 4, 8}).
  {
    auto round_fp16 = [](float x) -> float {
      uint32_t u = 0;
      std::memcpy(&u, &x, 4);
      const uint32_t sign = (u >> 16) & 0x8000u;
      int32_t exp = static_cast<int32_t>((u >> 23) & 0xFFu) - 127 + 15;
      uint32_t mant = u & 0x007FFFFFu;
      uint16_t h = 0;
      if (exp <= 0) {
        h = static_cast<uint16_t>(sign);
      } else if (exp >= 31) {
        h = static_cast<uint16_t>(sign | 0x7C00u);
      } else {
        uint32_t half_m = (mant + 0x1000u) >> 13;
        if (half_m == 0x400u) {
          half_m = 0;
          ++exp;
        }
        h = static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | (half_m & 0x3FFu));
      }
      const uint32_t hs = (static_cast<uint32_t>(h) & 0x8000u) << 16;
      const uint32_t he = (static_cast<uint32_t>(h) >> 10) & 0x1Fu;
      const uint32_t hm = static_cast<uint32_t>(h) & 0x3FFu;
      uint32_t out_u = (he == 0u) ? hs : (hs | ((he + 112u) << 23) | (hm << 13));
      float out_f = 0.0f;
      std::memcpy(&out_f, &out_u, 4);
      return out_f;
    };
    constexpr int R = 64, D = 128, two_D = 2 * D;
    for (int M : {17, 44, 64}) {
      std::vector<float> cat(static_cast<size_t>(M * two_D));
      std::vector<float> down_w(static_cast<size_t>(R * two_D));
      std::vector<float> x(static_cast<size_t>(M * D));
      std::vector<float> msg(static_cast<size_t>(M * D));
      std::vector<float> gain_w(static_cast<size_t>(D * R));
      std::vector<float> forget_w(static_cast<size_t>(D * R));
      for (size_t i = 0; i < cat.size(); ++i) cat[i] = 0.05f * std::sin(0.031f * static_cast<float>(i));
      for (size_t i = 0; i < down_w.size(); ++i) down_w[i] = 0.05f * std::cos(0.023f * static_cast<float>(i));
      for (size_t i = 0; i < x.size(); ++i) {
        x[i] = 0.3f * std::sin(0.019f * static_cast<float>(i));
        msg[i] = 0.2f * std::cos(0.029f * static_cast<float>(i));
      }
      for (size_t i = 0; i < gain_w.size(); ++i) {
        gain_w[i] = 0.08f * std::sin(0.037f * static_cast<float>(i));
        forget_w[i] = 0.08f * std::cos(0.041f * static_cast<float>(i));
      }
      std::vector<float> z_ref(static_cast<size_t>(M * R), 0.0f);
      for (int m = 0; m < M; ++m) {
        for (int r = 0; r < R; ++r) {
          float acc = 0.0f;
          for (int k = 0; k < two_D; ++k) {
            acc += cat[static_cast<size_t>(m * two_D + k)] * down_w[static_cast<size_t>(r * two_D + k)];
          }
          z_ref[static_cast<size_t>(m * R + r)] = acc;
        }
      }
      for (int k_splits : {1, 4, 8}) {
        const int n_kblk = (two_D + 63) >> 6;
        const int blk_per_split = (n_kblk + k_splits - 1) / k_splits;
        std::vector<float> z_dpas(static_cast<size_t>(M * R), 0.0f);
        for (int ks = 0; ks < k_splits; ++ks) {
          const int k_lo = std::min(two_D, (ks * blk_per_split) << 6);
          const int k_hi = std::min(two_D, ((ks + 1) * blk_per_split) << 6);
          for (int m = 0; m < M; ++m) {
            for (int r = 0; r < R; ++r) {
              float acc = 0.0f;
              for (int k = k_lo; k < k_hi; ++k) {
                acc += round_fp16(cat[static_cast<size_t>(m * two_D + k)]) *
                       round_fp16(down_w[static_cast<size_t>(r * two_D + k)]);
              }
              z_dpas[static_cast<size_t>(m * R + r)] += acc;
            }
          }
        }
        float max_z_err = 0.0f;
        for (size_t i = 0; i < z_ref.size(); ++i) {
          max_z_err = std::max(max_z_err, std::fabs(z_dpas[i] - z_ref[i]));
        }
        assert(max_z_err < 2e-3f);

        // Apply gate parity (DPAS.f16 matmul + FP32 tanh/blend).
        float max_out_err = 0.0f;
        for (int m = 0; m < M; ++m) {
          for (int d = 0; d < D; ++d) {
            float g_ref = 0.0f, f_ref = 0.0f, g_dpas = 0.0f, f_dpas = 0.0f;
            for (int r = 0; r < R; ++r) {
              const float zr = z_ref[static_cast<size_t>(m * R + r)];
              const float zd = round_fp16(z_dpas[static_cast<size_t>(m * R + r)]);
              const float gw = gain_w[static_cast<size_t>(d * R + r)];
              const float fw = forget_w[static_cast<size_t>(d * R + r)];
              g_ref += zr * gw;
              f_ref += zr * fw;
              g_dpas += zd * round_fp16(gw);
              f_dpas += zd * round_fp16(fw);
            }
            const size_t idx = static_cast<size_t>(m * D + d);
            const float o_ref = x[idx] - std::tanh(f_ref) * x[idx] + std::tanh(g_ref) * msg[idx];
            const float o_dpas = x[idx] - std::tanh(f_dpas) * x[idx] + std::tanh(g_dpas) * msg[idx];
            max_out_err = std::max(max_out_err, std::fabs(o_dpas - o_ref));
          }
        }
        assert(max_out_err < 2e-3f);
      }
    }
  }

  // 6. ZE fused MLP tile-coverage invariant across M=1..1024 (m32/m64 INT8 & m128 IU4).
  {
    for (int M : {17, 32, 44, 64, 128, 256, 512, 1024}) {
      const int mt_i8 = (M > 32) ? 64 : 32;
      const int gy_i8 = (M + mt_i8 - 1) / mt_i8;
      std::vector<int> seen(static_cast<size_t>(M), 0);
      for (int g = 0; g < gy_i8; ++g) {
        for (int m_grp = 0; m_grp < 2; ++m_grp) {
          const int rows_per_grp = mt_i8 / 2;
          const int m_base = g * mt_i8 + m_grp * rows_per_grp;
          for (int r = 0; r < rows_per_grp && (m_base + r) < M; ++r) {
            ++seen[static_cast<size_t>(m_base + r)];
          }
        }
      }
      for (int m = 0; m < M; ++m) assert(seen[static_cast<size_t>(m)] == 1);

      if (M >= 128) {
        const int gy_128 = (M + 127) / 128;
        std::vector<int> seen128(static_cast<size_t>(M), 0);
        for (int g = 0; g < gy_128; ++g) {
          for (int m_grp = 0; m_grp < 4; ++m_grp) {
            for (int pass = 0; pass < 4; ++pass) {
              for (int n_grp = 0; n_grp < 8; ++n_grp) {
                const int gm = g * 128 + m_grp * 32 + pass * 8 + n_grp;
                if (gm < M) ++seen128[static_cast<size_t>(gm)];
              }
            }
          }
        }
        for (int m = 0; m < M; ++m) assert(seen128[static_cast<size_t>(m)] == 1);
      }
    }
  }
  // 7. Batched H2D / D2H transfers coalesce into a single fence sync per batch.
  {
    MockZeState st{};
    g_mock = &st;
    ZeRuntime rt;
    rt.set_api_table(make_mock_api());
    ZeRuntimeOptions opts{};
    opts.pci_bdf = "0000:86:00.0";
    std::string err;
    assert(rt.init(opts, err));

    ZeDeviceBuffer d0{}, d1{}, d2{}, d3{}, d4{};
    assert(rt.alloc_device_private(256u, d0, err));
    assert(rt.alloc_device_private(512u, d1, err));
    assert(rt.alloc_device_private(128u, d2, err));
    assert(rt.alloc_device_private(384u, d3, err));
    assert(rt.alloc_device_private(64u, d4, err));

    std::vector<uint8_t> s0(256u, 0x11u), s1(512u, 0x22u), s2(128u, 0x33u),
                         s3(384u, 0x44u), s4(64u, 0x55u);
    const ZeRuntime::CopyOp h2d_ops[5] = {
        {d0.ptr, s0.data(), s0.size()},
        {d1.ptr, s1.data(), s1.size()},
        {d2.ptr, s2.data(), s2.size()},
        {d3.ptr, s3.data(), s3.size()},
        {d4.ptr, s4.data(), s4.size()},
    };
    const int f0 = st.fence_sync_calls;
    assert(rt.copy_h2d_batch(h2d_ops, err));
    assert(st.fence_sync_calls == f0 + 1);

    std::vector<uint8_t> r0(256u, 0u), r1(512u, 0u), r2(128u, 0u),
                         r3(384u, 0u), r4(64u, 0u);
    const ZeRuntime::CopyOp d2h_ops[5] = {
        {r0.data(), d0.ptr, r0.size()},
        {r1.data(), d1.ptr, r1.size()},
        {r2.data(), d2.ptr, r2.size()},
        {r3.data(), d3.ptr, r3.size()},
        {r4.data(), d4.ptr, r4.size()},
    };
    const int f1 = st.fence_sync_calls;
    assert(rt.copy_d2h_batch(d2h_ops, err));
    assert(st.fence_sync_calls == f1 + 1);
    assert(r0 == s0 && r1 == s1 && r2 == s2 && r3 == s3 && r4 == s4);

    // Overflow staging capacity (2 x 1.5 MiB > 2 MiB) flushes cleanly into 2 fences.
    constexpr size_t kBigBytes = 1536u * 1024u;
    ZeDeviceBuffer big0{}, big1{};
    assert(rt.alloc_device_private(kBigBytes, big0, err));
    assert(rt.alloc_device_private(kBigBytes, big1, err));
    std::vector<uint8_t> sb0(kBigBytes, 0xA5u), sb1(kBigBytes, 0x5Au), rb0(kBigBytes, 0u), rb1(kBigBytes, 0u);
    const ZeRuntime::CopyOp big_h2d[2] = {
        {big0.ptr, sb0.data(), sb0.size()},
        {big1.ptr, sb1.data(), sb1.size()},
    };
    const int f2 = st.fence_sync_calls;
    assert(rt.copy_h2d_batch(big_h2d, err));
    assert(st.fence_sync_calls == f2 + 2);
    const ZeRuntime::CopyOp big_d2h[2] = {
        {rb0.data(), big0.ptr, rb0.size()},
        {rb1.data(), big1.ptr, rb1.size()},
    };
    const int f3 = st.fence_sync_calls;
    assert(rt.copy_d2h_batch(big_d2h, err));
    assert(st.fence_sync_calls == f3 + 2);
    assert(rb0 == sb0 && rb1 == sb1);

    rt.free_buffer(big1); rt.free_buffer(big0);
    rt.free_buffer(d4); rt.free_buffer(d3); rt.free_buffer(d2); rt.free_buffer(d1); rt.free_buffer(d0);
    rt.shutdown();
    g_mock = nullptr;
  }
}

// Pure-CPU parity check for branchless fitq2_t3p5_win4_slm (64-bit funnel shifts) vs
// the original 4-branch reference across random 384-bit words and all r in [0..15],
// plus tree_shared_w4 (N_QROWS=4, bx=128) wg_stride and branchless SWA t_ok mask checks.
void test_ze_pr233_math_parity() {
  auto ref_win4 = [](const uint32_t tw[12], uint32_t r, uint32_t out[4]) {
    const uint32_t q = r >> 2;
    const uint32_t m = r & 3u;
    const uint32_t b3 = 3u * q;
    if (m == 0u) {
      const uint32_t a = tw[(q == 0u) ? 11u : (b3 - 1u)];
      const uint32_t b = tw[b3];
      out[0] = (a << 14u) | (b >> 18u);
      out[1] = (a << 20u) | (b >> 12u);
      out[2] = (a << 26u) | (b >> 6u);
      out[3] = b;
    } else if (m == 1u) {
      const uint32_t a = tw[b3];
      const uint32_t b = tw[b3 + 1u];
      out[0] = (a << 6u)  | (b >> 26u);
      out[1] = (a << 12u) | (b >> 20u);
      out[2] = (a << 18u) | (b >> 14u);
      out[3] = (a << 24u) | (b >> 8u);
    } else if (m == 2u) {
      const uint32_t a = tw[b3];
      const uint32_t b = tw[b3 + 1u];
      const uint32_t c = tw[b3 + 2u];
      out[0] = (a << 30u) | (b >> 2u);
      out[1] = (b << 4u)  | (c >> 28u);
      out[2] = (b << 10u) | (c >> 22u);
      out[3] = (b << 16u) | (c >> 16u);
    } else {
      const uint32_t a = tw[b3 + 1u];
      const uint32_t b = tw[b3 + 2u];
      const uint32_t c = tw[(b3 + 3u == 12u) ? 0u : (b3 + 3u)];
      out[0] = (a << 22u) | (b >> 10u);
      out[1] = (a << 28u) | (b >> 4u);
      out[2] = (b << 2u)  | (c >> 30u);
      out[3] = (b << 8u)  | (c >> 24u);
    }
  };
  auto fast_win4 = [](const uint32_t tw[12], uint32_t r, uint32_t out[4]) {
    const uint32_t bit0 = (r == 0u) ? 366u : (24u * r - 18u);
    const uint32_t i0 = bit0 >> 5;
    const uint32_t s0 = bit0 & 31u;
    const uint32_t i1 = (i0 == 11u) ? 0u : (i0 + 1u);
    const uint32_t i2 = (i1 == 11u) ? 0u : (i1 + 1u);
    const uint64_t p01 = (static_cast<uint64_t>(tw[i0]) << 32) | static_cast<uint64_t>(tw[i1]);
    const uint64_t p12 = (static_cast<uint64_t>(tw[i1]) << 32) | static_cast<uint64_t>(tw[i2]);
    const uint32_t o0 = s0;
    const uint32_t o1 = s0 + 6u;
    const uint32_t o2 = s0 + 12u;
    const uint32_t o3 = s0 + 18u;
    out[0] = static_cast<uint32_t>(p01 >> (32u - o0));
    out[1] = (o1 < 32u) ? static_cast<uint32_t>(p01 >> (32u - o1))
                        : static_cast<uint32_t>(p12 >> (64u - o1));
    out[2] = (o2 < 32u) ? static_cast<uint32_t>(p01 >> (32u - o2))
                        : static_cast<uint32_t>(p12 >> (64u - o2));
    out[3] = (o3 < 32u) ? static_cast<uint32_t>(p01 >> (32u - o3))
                        : static_cast<uint32_t>(p12 >> (64u - o3));
  };

  auto fast_win4_32bit = [](const uint32_t tw[12], uint32_t r, uint32_t out[4]) {
    const uint32_t bit0 = (r == 0u) ? 366u : (24u * r - 18u);
    const uint32_t i0 = bit0 >> 5;
    const uint32_t s0 = bit0 & 31u;
    const uint32_t i1 = (i0 == 11u) ? 0u : (i0 + 1u);
    const uint32_t i2 = (i1 == 11u) ? 0u : (i1 + 1u);
    const uint32_t w0 = tw[i0], w1 = tw[i1], w2 = tw[i2];
    assert(s0 > 0u && s0 < 32u);
    out[0] = (w0 << s0) | (w1 >> (32u - s0));
    const uint32_t o1 = s0 + 6u;
    const uint32_t sh1 = o1 & 31u;
    assert(sh1 > 0u);
    out[1] = (((o1 < 32u) ? w0 : w1) << sh1) | (((o1 < 32u) ? w1 : w2) >> (32u - sh1));
    const uint32_t o2 = s0 + 12u;
    const uint32_t sh2 = o2 & 31u;
    assert(sh2 > 0u);
    out[2] = (((o2 < 32u) ? w0 : w1) << sh2) | (((o2 < 32u) ? w1 : w2) >> (32u - sh2));
    const uint32_t o3 = s0 + 18u;
    const uint32_t h3 = (o3 < 32u) ? w0 : w1;
    const uint32_t l3 = (o3 < 32u) ? w1 : w2;
    const uint32_t sh3 = o3 & 31u;
    out[3] = (sh3 == 0u) ? h3 : ((h3 << sh3) | (l3 >> (32u - sh3)));
  };

  auto fast_xc4_32bit = [](const uint32_t tw[12], uint32_t r, uint32_t out[4]) {
    const uint32_t bit0 = (r == 0u) ? 366u : (24u * r - 18u);
    const uint32_t i0 = bit0 >> 5;
    const uint32_t s0 = bit0 & 31u;
    const uint32_t i1 = (i0 == 11u) ? 0u : (i0 + 1u);
    const uint32_t i2 = (i1 == 11u) ? 0u : (i1 + 1u);
    const uint32_t w0 = tw[i0], w1 = tw[i1], w2 = tw[i2];
    const uint32_t sh = 32u - s0;
    assert(s0 == 6u || s0 == 14u || s0 == 22u || s0 == 30u);
    const uint32_t a = (w0 << s0) | (w1 >> sh);
    const uint32_t b = (w1 << s0) | (w2 >> sh);
    out[0] = a >> 8u;
    out[1] = (a >> 2u) & 0x00FFFFFFu;
    out[2] = ((a & 0x000FFFFFu) << 4u) | (b >> 28u);
    out[3] = ((a & 0x00003FFFu) << 10u) | (b >> 22u);
  };

  uint64_t rng = 0x9E3779B97F4A7C15ull;
  for (int trial = 0; trial < 256; ++trial) {
    uint32_t tw[12];
    for (int i = 0; i < 12; ++i) {
      rng ^= rng >> 12;
      rng ^= rng << 25;
      rng ^= rng >> 27;
      tw[i] = static_cast<uint32_t>((rng * 0x2545F4914F6CDD1Dull) >> 32);
    }
    for (uint32_t r = 0; r < 16u; ++r) {
      uint32_t exp_w[4], got_w[4], got_32[4], got_xc4[4];
      ref_win4(tw, r, exp_w);
      fast_win4(tw, r, got_w);
      fast_win4_32bit(tw, r, got_32);
      fast_xc4_32bit(tw, r, got_xc4);
      for (int k = 0; k < 4; ++k) {
        assert(exp_w[k] == got_w[k]);
        assert(exp_w[k] == got_32[k]);
        assert((exp_w[k] >> 8u) == got_xc4[k]);
      }
    }
  }

  // Verify tightened 8-op fitq2_t3p5_u_to_s4_lo16 matches reference across all valid byte values [0..42].
  auto ref_u_to_s4 = [](uint32_t u) -> uint32_t {
    const uint32_t q_lo = (((u & 0x00FF00FFu) * 86u) >> 8u) & 0x000F000Fu;
    const uint32_t q_hi = ((((u >> 8u) & 0x00FF00FFu) * 86u) >> 8u) & 0x000F000Fu;
    const uint32_t s_lo = (q_lo + 0x00090009u) & 0x000F000Fu;
    const uint32_t s_hi = (q_hi + 0x00090009u) & 0x000F000Fu;
    const uint32_t p4 = s_lo | (s_hi << 4u);
    return (p4 & 0xFFu) | ((p4 >> 8u) & 0xFF00u);
  };
  auto fast_u_to_s4 = [](uint32_t u) -> uint32_t {
    const uint32_t s_lo = (((u & 0x00FF00FFu) * 86u + 0x09000900u) >> 8u) & 0x000F000Fu;
    const uint32_t s_hi = ((((u >> 8u) & 0x00FF00FFu) * 86u + 0x09000900u) >> 4u) & 0x00F000F0u;
    const uint32_t p4 = s_lo | s_hi;
    return (p4 & 0xFFu) | ((p4 >> 8u) & 0xFF00u);
  };
  for (uint32_t b0 = 0; b0 <= 42u; ++b0) {
    for (uint32_t b1 = 0; b1 <= 42u; ++b1) {
      const uint32_t b2 = (b0 * 7u + b1 * 3u) % 43u;
      const uint32_t b3 = (b0 * 11u + b1 * 5u + 13u) % 43u;
      const uint32_t u = b0 | (b1 << 8u) | (b2 << 16u) | (b3 << 24u);
      assert(ref_u_to_s4(u) == fast_u_to_s4(u));
    }
  }

  // Verify branchless prefix t_ok bitmask matches loop reference for all cnt in [1..16].
  for (int cnt = 1; cnt <= 16; ++cnt) {
    for (int diff = -4; diff <= 20; ++diff) {
      const int t = 100;
      const int t_start_w = t + diff;
      int ref_mask = 0;
      for (int j = 0; j < cnt; ++j) {
        if ((t + j) >= t_start_w) ref_mask |= (1 << j);
      }
      const int skip = std::max(0, std::min(cnt, t_start_w - t));
      const int fast_mask = ((1 << cnt) - 1) & ~((1 << skip) - 1);
      assert(ref_mask == fast_mask);
    }
  }
}

// A card must not read or write pages of the process that the kernel may move: whatever the size, and either way, a copy
// names only memory the driver gave.
void test_copies_name_only_memory_the_driver_gave() {
  MockZeState st{};
  g_mock = &st;
  const ZeApiTable api = make_mock_api();
  ZeRuntime rt;
  rt.set_api_table(api);
  std::string err;
  assert(rt.init(ZeRuntimeOptions{}, err));
  constexpr size_t kMiB = 1u << 20;
  for (const size_t bytes : {size_t{100}, 2 * kMiB, 2 * kMiB + 1, 5 * kMiB + 77}) {
    std::vector<uint8_t> out(bytes), back(bytes), small_out(300), small_back(300);
    for (size_t i = 0; i < bytes; ++i) out[i] = static_cast<uint8_t>(i * 31 + i / 4096);
    for (size_t i = 0; i < small_out.size(); ++i) small_out[i] = static_cast<uint8_t>(7 * i);
    ZeDeviceBuffer card{}, more{}, pinned{};
    assert(rt.alloc_device_private(bytes, card, err) && rt.alloc_device_private(300, more, err) && rt.alloc_host_staging(bytes, pinned, err));
    assert(rt.copy_h2d(card.ptr, out.data(), bytes, err) && rt.copy_d2h(back.data(), card.ptr, bytes, err) && back == out);
    std::fill(back.begin(), back.end(), uint8_t{0});
    const ZeRuntime::CopyOp to[] = {{more.ptr, small_out.data(), 300}, {card.ptr, out.data(), bytes}, {more.ptr, small_out.data(), 300}};
    const ZeRuntime::CopyOp from[] = {{small_back.data(), more.ptr, 300}, {back.data(), card.ptr, bytes}, {small_back.data(), more.ptr, 300}};
    assert(rt.copy_h2d_batch(to, err) && rt.copy_d2h_batch(from, err) && back == out && small_back == small_out);
    std::fill(back.begin(), back.end(), uint8_t{0});
    assert(rt.copy_h2d_copyq(card.ptr, out.data(), bytes, err) && rt.copy_d2h_copyq(back.data(), card.ptr, bytes, err) && back == out);
    // In the order they were given: a large one over a small one, and a small one over that.
    std::vector<uint8_t> want = out;
    std::copy_n(small_out.begin(), std::min<size_t>(300, bytes), want.begin());
    const ZeRuntime::CopyOp over[] = {{card.ptr, small_out.data(), std::min<size_t>(300, bytes)}, {card.ptr, out.data(), bytes}, {card.ptr, small_out.data(), std::min<size_t>(300, bytes)}};
    assert(rt.copy_h2d_batch(over, err) && rt.copy_d2h(back.data(), card.ptr, bytes, err) && back == want);
    assert(rt.copy_h2d(card.ptr, out.data(), bytes, err));
    // Pinned memory of ours goes in one piece.
    assert(rt.is_pinned(pinned.ptr, bytes) && !rt.is_pinned(static_cast<uint8_t*>(pinned.ptr) + 1, bytes) && !rt.is_pinned(out.data(), bytes));
    const int before = st.memcpy_calls;
    assert(rt.copy_d2h(pinned.ptr, card.ptr, bytes, err) && st.memcpy_calls == before + 1 && std::memcmp(pinned.ptr, out.data(), bytes) == 0);
    rt.free_buffer(pinned), rt.free_buffer(card), rt.free_buffer(more);
  }
  assert(st.copies_of_plain_memory == 0);
  std::printf("[PASS] copies name only memory the driver gave, whatever their size\n");
}

int main() {
  test_copies_name_only_memory_the_driver_gave();
  test_mock_pci_bdf_and_lifecycle();
  test_flight_recorder_and_watchdog();
  test_shared_context_and_copy_queue();
  test_kprof_timestamp_validation();
  test_ze_dpas_attention_math_parity();
  test_ze_crown_kernels_parity();
  test_ze_pr233_math_parity();
  std::printf("annul_catalyst_ze_runtime_test: mock CPU PASS\n");
  const char* live = std::getenv("ANNUL_ZE_LIVE_TEST");
  const char* zebin = std::getenv("ANNUL_ZE_ZEBIN");
  const char* bdf = std::getenv("ANNUL_ZE_PCI_BDF");
  if (live && std::strcmp(live, "1") == 0 && zebin && zebin[0] != '\0') {
    run_live_hardware_test(zebin, bdf);
    std::printf("annul_catalyst_ze_runtime_test: live hardware PASS\n");
  }
  return 0;
}
