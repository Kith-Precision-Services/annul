// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// Standalone Level Zero multi-GPU P2P & host-bounce microbenchmark probe.
//
// Clean-room C++20 binary (zero third-party SDK headers): reuses Annul's
// catalyst_ze_uapi.hpp / catalyst_ze_runtime.hpp ABI definitions and loads
// libze_loader.so.1 dynamically via dlopen().
//
// Measures for every ordered GPU pair (i -> j):
//   1. zeDeviceCanAccessPeer(dev_i, dev_j) capability matrix
//   2. Small-payload round-trip latency (default 13,312 B = dim=6656 FP16 hidden state)
//      via direct P2P push, direct P2P pull, and pinned-host USM bounce (i -> host -> j -> host -> i)
//   3. Slab bandwidth (default 4 MiB = KV/weight chunk) via direct P2P push/pull,
//      pinned-host bounce (i -> host -> j), and standalone D2H / H2D baselines
//
// Build (CPU-only, no SDK required):
//   g++ -std=c++20 -O2 -Wall -Wextra -Ikeel/include tools/ze_p2p_probe.cpp -ldl -o ze_p2p_probe

#include "kps/keel/catalyst_ze_runtime.hpp"

#include <dlfcn.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <string_view>
#include <vector>

namespace {

using namespace kps::keel::catalyst_ze;

using ze_bool_t = uint8_t;
using FnCanAccessPeer = ze_result_t (*)(ze_device_handle_t, ze_device_handle_t, ze_bool_t*);

constexpr uint64_t kFenceTimeoutMs = 30000u;
constexpr uint64_t kFenceSliceNs = 500000000ull;  // 500 ms

struct ProbeConfig {
  int iters = 200;
  int warmup = 20;
  int bw_iters = 32;
  int bw_warmup = 4;
  size_t lat_bytes = 6656u * 2u;         // 13,312 B (1 token, dim=6656, FP16)
  size_t bw_bytes = 4u * 1024u * 1024u;  // 4 MiB slab
  bool use_copy_queue = false;
  bool force_p2p = false;
  bool list_only = false;
  std::vector<std::string> bdf_filter;
};

struct DevCtx {
  ZeDeviceInfo info{};
  uint32_t q_ordinal = 0;
  ze_command_queue_handle_t queue = nullptr;
  ze_fence_handle_t fence = nullptr;
  ze_command_list_handle_t scratch_cl = nullptr;
  void* dev_buf_a = nullptr;  // max(lat_bytes, bw_bytes)
  void* dev_buf_b = nullptr;  // max(lat_bytes, bw_bytes)
};

struct Stats {
  double median_us = 0.0;
  double p95_us = 0.0;
  double min_us = 0.0;
  double mean_us = 0.0;
};

bool parse_u64(const char* s, uint64_t& out) {
  if (!s || !*s) return false;
  char* endp = nullptr;
  const unsigned long long v = std::strtoull(s, &endp, 10);
  if (endp == s || *endp != '\0') return false;
  out = static_cast<uint64_t>(v);
  return true;
}

std::vector<std::string> split_csv(std::string_view sv) {
  std::vector<std::string> out;
  size_t pos = 0;
  while (pos <= sv.size()) {
    const size_t comma = sv.find(',', pos);
    const std::string_view tok =
        (comma == std::string_view::npos) ? sv.substr(pos) : sv.substr(pos, comma - pos);
    if (!tok.empty()) out.emplace_back(tok);
    if (comma == std::string_view::npos) break;
    pos = comma + 1;
  }
  return out;
}

bool parse_args(int argc, char** argv, ProbeConfig& cfg) {
  for (int i = 1; i < argc; ++i) {
    const std::string_view arg(argv[i]);
    auto next_val = [&](const char* flag) -> const char* {
      if (i + 1 >= argc) {
        std::fprintf(stderr, "missing value for %s\n", flag);
        return nullptr;
      }
      return argv[++i];
    };
    if (arg == "--iters") {
      uint64_t v = 0;
      const char* s = next_val("--iters");
      if (!s || !parse_u64(s, v) || v == 0) return false;
      cfg.iters = static_cast<int>(v);
    } else if (arg == "--bw-iters") {
      uint64_t v = 0;
      const char* s = next_val("--bw-iters");
      if (!s || !parse_u64(s, v) || v == 0) return false;
      cfg.bw_iters = static_cast<int>(v);
    } else if (arg == "--lat-bytes") {
      uint64_t v = 0;
      const char* s = next_val("--lat-bytes");
      if (!s || !parse_u64(s, v) || v == 0) return false;
      cfg.lat_bytes = static_cast<size_t>(v);
    } else if (arg == "--bw-bytes") {
      uint64_t v = 0;
      const char* s = next_val("--bw-bytes");
      if (!s || !parse_u64(s, v) || v == 0) return false;
      cfg.bw_bytes = static_cast<size_t>(v);
    } else if (arg == "--bdfs") {
      const char* s = next_val("--bdfs");
      if (!s) return false;
      cfg.bdf_filter = split_csv(s);
    } else if (arg == "--copy-queue") {
      cfg.use_copy_queue = true;
    } else if (arg == "--force-p2p") {
      cfg.force_p2p = true;
    } else if (arg == "--list") {
      cfg.list_only = true;
    } else if (arg == "--help" || arg == "-h") {
      std::printf(
          "Usage: %s [options]\n"
          "  --iters N       Latency RTT iterations (default 200)\n"
          "  --bw-iters N    Bandwidth slab iterations (default 32)\n"
          "  --lat-bytes B   Latency payload bytes (default 13312)\n"
          "  --bw-bytes B    Bandwidth payload bytes (default 4194304)\n"
          "  --bdfs a,b,c    Optional PCI BDF filter (e.g. 05:00.0,09:00.0,86:00.0)\n"
          "  --copy-queue    Use dedicated copy queue ordinal when available\n"
          "  --force-p2p     Attempt direct P2P copy even if zeDeviceCanAccessPeer returns 0\n"
          "  --list          Enumerate devices and zeDeviceCanAccessPeer matrix only\n",
          argv[0]);
      std::exit(0);
    } else {
      std::fprintf(stderr, "unknown option: %s\n", argv[i]);
      return false;
    }
  }
  return true;
}

bool wait_fence_bounded(const ZeApiTable& api, ze_fence_handle_t fence, const char* what) {
  const auto t0 = std::chrono::steady_clock::now();
  for (;;) {
    const ze_result_t rc = api.zeFenceHostSynchronize(fence, kFenceSliceNs);
    if (rc == ZE_RESULT_SUCCESS) return true;
    const double ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    if (rc != ZE_RESULT_NOT_READY) {
      std::fprintf(stderr, "ERROR: %s zeFenceHostSynchronize failed: %s\n", what,
                   detail::ze_result_hex(rc).c_str());
      return false;
    }
    if (ms >= static_cast<double>(kFenceTimeoutMs)) {
      std::fprintf(stderr, "ERROR: %s zeFenceHostSynchronize timeout after %.1f ms\n", what, ms);
      return false;
    }
  }
}

bool exec_cl_sync(
    const ZeApiTable& api,
    ze_command_queue_handle_t queue,
    ze_fence_handle_t fence,
    ze_command_list_handle_t cl,
    const char* what) {
  ze_result_t rc = api.zeFenceReset(fence);
  if (rc != ZE_RESULT_SUCCESS) {
    std::fprintf(stderr, "ERROR: %s zeFenceReset failed: %s\n", what,
                 detail::ze_result_hex(rc).c_str());
    return false;
  }
  ze_command_list_handle_t h = cl;
  rc = api.zeCommandQueueExecuteCommandLists(queue, 1u, &h, fence);
  if (rc != ZE_RESULT_SUCCESS) {
    std::fprintf(stderr, "ERROR: %s zeCommandQueueExecuteCommandLists failed: %s\n", what,
                 detail::ze_result_hex(rc).c_str());
    return false;
  }
  return wait_fence_bounded(api, fence, what);
}

bool record_copy_cl(
    const ZeApiTable& api,
    ze_context_handle_t ctx,
    ze_device_handle_t dev,
    uint32_t q_ord,
    void* dst,
    const void* src,
    size_t bytes,
    ze_command_list_handle_t& out_cl,
    const char* what) {
  ze_command_list_desc_t desc{};
  desc.stype = ZE_STRUCTURE_TYPE_COMMAND_LIST_DESC;
  desc.commandQueueGroupOrdinal = q_ord;
  desc.flags = ZE_COMMAND_LIST_FLAG_IN_ORDER;
  ze_result_t rc = api.zeCommandListCreate(ctx, dev, &desc, &out_cl);
  if (rc != ZE_RESULT_SUCCESS || !out_cl) {
    std::fprintf(stderr, "ERROR: %s zeCommandListCreate failed: %s\n", what,
                 detail::ze_result_hex(rc).c_str());
    return false;
  }
  rc = api.zeCommandListAppendMemoryCopy(out_cl, dst, src, bytes, nullptr, 0u, nullptr);
  if (rc != ZE_RESULT_SUCCESS) {
    std::fprintf(stderr, "ERROR: %s zeCommandListAppendMemoryCopy failed: %s\n", what,
                 detail::ze_result_hex(rc).c_str());
    api.zeCommandListDestroy(out_cl);
    out_cl = nullptr;
    return false;
  }
  rc = api.zeCommandListClose(out_cl);
  if (rc != ZE_RESULT_SUCCESS) {
    std::fprintf(stderr, "ERROR: %s zeCommandListClose failed: %s\n", what,
                 detail::ze_result_hex(rc).c_str());
    api.zeCommandListDestroy(out_cl);
    out_cl = nullptr;
    return false;
  }
  return true;
}

bool sync_copy(
    const ZeApiTable& api,
    const DevCtx& d,
    void* dst,
    const void* src,
    size_t bytes,
    const char* what) {
  if (api.zeCommandListReset(d.scratch_cl) != ZE_RESULT_SUCCESS) return false;
  if (api.zeCommandListAppendMemoryCopy(d.scratch_cl, dst, src, bytes, nullptr, 0u, nullptr) !=
      ZE_RESULT_SUCCESS) {
    return false;
  }
  if (api.zeCommandListClose(d.scratch_cl) != ZE_RESULT_SUCCESS) return false;
  return exec_cl_sync(api, d.queue, d.fence, d.scratch_cl, what);
}

bool sync_fill_zero(const ZeApiTable& api, const DevCtx& d, void* dst, size_t bytes, const char* what) {
  if (api.zeCommandListReset(d.scratch_cl) != ZE_RESULT_SUCCESS) return false;
  const uint32_t zero = 0u;
  const size_t pat_sz = ((bytes & 3u) == 0u) ? 4u : 1u;
  if (api.zeCommandListAppendMemoryFill(d.scratch_cl, dst, &zero, pat_sz, bytes, nullptr, 0u,
                                        nullptr) != ZE_RESULT_SUCCESS) {
    return false;
  }
  if (api.zeCommandListClose(d.scratch_cl) != ZE_RESULT_SUCCESS) return false;
  return exec_cl_sync(api, d.queue, d.fence, d.scratch_cl, what);
}

void fill_pattern(uint8_t* ptr, size_t bytes, uint8_t seed) {
  for (size_t i = 0; i < bytes; ++i) {
    ptr[i] = static_cast<uint8_t>((i * 131u + seed * 17u + 0x5au) & 0xffu);
  }
}

bool verify_pattern(const uint8_t* ptr, size_t bytes, uint8_t seed, size_t& bad_idx) {
  for (size_t i = 0; i < bytes; ++i) {
    const uint8_t exp = static_cast<uint8_t>((i * 131u + seed * 17u + 0x5au) & 0xffu);
    if (ptr[i] != exp) {
      bad_idx = i;
      return false;
    }
  }
  return true;
}

Stats compute_stats(std::vector<double>& samples_us) {
  Stats st{};
  if (samples_us.empty()) return st;
  std::sort(samples_us.begin(), samples_us.end());
  st.min_us = samples_us.front();
  st.median_us = samples_us[samples_us.size() / 2u];
  const size_t p95_idx = std::min(samples_us.size() - 1u, (samples_us.size() * 95u) / 100u);
  st.p95_us = samples_us[p95_idx];
  double sum = 0.0;
  for (double v : samples_us) sum += v;
  st.mean_us = sum / static_cast<double>(samples_us.size());
  return st;
}

bool device_matches_filter(const ZeDeviceInfo& d, const std::vector<std::string>& filter) {
  if (filter.empty()) return true;
  for (const auto& f : filter) {
    if (detail::pci_bdf_matches(d.pci_bdf, f)) return true;
  }
  return false;
}

}  // namespace

int main(int argc, char** argv) {
  ProbeConfig cfg{};
  if (!parse_args(argc, argv, cfg)) return 2;

  detail::ze_apply_safe_env_defaults();
  ZeApiTable api{};
  std::vector<ZeDeviceInfo> all_devs;
  std::string err;
  if (!ZeRuntime::enumerate_devices(api, all_devs, err, /*intel_gpu_only=*/true)) {
    std::fprintf(stderr, "ERROR: %s\n", err.c_str());
    return 1;
  }
  auto* fn_can_access_peer =
      reinterpret_cast<FnCanAccessPeer>(::dlsym(api.dl_handle, "zeDeviceCanAccessPeer"));
  if (!fn_can_access_peer) {
    std::fprintf(stderr, "ERROR: libze_loader missing zeDeviceCanAccessPeer\n");
    return 1;
  }

  std::vector<ZeDeviceInfo> selected;
  for (const auto& d : all_devs) {
    if (device_matches_filter(d, cfg.bdf_filter)) selected.push_back(d);
  }
  if (selected.empty()) {
    std::fprintf(stderr, "ERROR: no matching Intel Level Zero GPU devices found\n");
    return 1;
  }

  std::printf("=== Level Zero GPU Devices (%zu selected of %zu Intel GPUs) ===\n",
              selected.size(), all_devs.size());
  for (size_t i = 0; i < selected.size(); ++i) {
    const auto& d = selected[i];
    std::printf(
        "  [%zu] bdf=%s name='%s' dev_id=0x%04x vram=%.2f GiB xve=%u compute_q=%u copy_q=%u dedicated_copy=%d\n",
        i, d.pci_bdf.empty() ? "unknown" : d.pci_bdf.c_str(), d.name.c_str(), d.device_id,
        static_cast<double>(d.vram_bytes) / (1024.0 * 1024.0 * 1024.0), d.total_xve(),
        d.compute_queue_ordinal, d.copy_queue_ordinal, d.has_dedicated_copy_queue ? 1 : 0);
  }

  // Group-check same driver handle (shared context requires same driver).
  const ze_driver_handle_t driver = selected[0].driver;
  for (size_t i = 1; i < selected.size(); ++i) {
    if (selected[i].driver != driver) {
      std::fprintf(stderr,
                   "WARNING: device %zu has a different ze_driver_handle_t; shared context P2P unavailable\n",
                   i);
    }
  }

  const size_t n = selected.size();
  std::vector<std::vector<uint8_t>> can_peer(n, std::vector<uint8_t>(n, 0u));
  std::printf("\n=== zeDeviceCanAccessPeer(row -> col) ===\n      ");
  for (size_t j = 0; j < n; ++j) std::printf("  %-8s", selected[j].pci_bdf.c_str());
  std::printf("\n");
  for (size_t i = 0; i < n; ++i) {
    std::printf("  [%zu]", i);
    for (size_t j = 0; j < n; ++j) {
      if (i == j) {
        std::printf("  %-8s", "self");
        continue;
      }
      ze_bool_t val = 0u;
      const ze_result_t rc = fn_can_access_peer(selected[i].device, selected[j].device, &val);
      if (rc != ZE_RESULT_SUCCESS) {
        std::printf("  E%02x     ", rc & 0xffu);
      } else {
        can_peer[i][j] = val ? 1u : 0u;
        std::printf("  %-8u", static_cast<unsigned>(can_peer[i][j]));
      }
    }
    std::printf("  (%s)\n", selected[i].pci_bdf.c_str());
  }

  if (cfg.list_only || n < 2u) {
    if (api.dl_handle) ::dlclose(api.dl_handle);
    return 0;
  }

  // Create one shared Level Zero context across all selected devices on driver[0].
  ze_context_desc_t ctx_desc{};
  ctx_desc.stype = ZE_STRUCTURE_TYPE_CONTEXT_DESC;
  ze_context_handle_t ctx = nullptr;
  ze_result_t rc = api.zeContextCreate(driver, &ctx_desc, &ctx);
  if (rc != ZE_RESULT_SUCCESS || !ctx) {
    std::fprintf(stderr, "ERROR: zeContextCreate failed: %s\n", detail::ze_result_hex(rc).c_str());
    return 1;
  }

  const size_t buf_bytes = std::max(cfg.lat_bytes, cfg.bw_bytes);
  std::vector<DevCtx> devs(n);
  void* host_stage = nullptr;
  void* host_src = nullptr;
  void* host_chk = nullptr;

  auto cleanup = [&]() {
    for (auto& d : devs) {
      if (d.dev_buf_a) (void)api.zeMemFree(ctx, d.dev_buf_a);
      if (d.dev_buf_b) (void)api.zeMemFree(ctx, d.dev_buf_b);
      if (d.scratch_cl) (void)api.zeCommandListDestroy(d.scratch_cl);
      if (d.fence) (void)api.zeFenceDestroy(d.fence);
      if (d.queue) (void)api.zeCommandQueueDestroy(d.queue);
    }
    if (host_stage) (void)api.zeMemFree(ctx, host_stage);
    if (host_src) (void)api.zeMemFree(ctx, host_src);
    if (host_chk) (void)api.zeMemFree(ctx, host_chk);
    if (ctx) (void)api.zeContextDestroy(ctx);
    if (api.dl_handle) ::dlclose(api.dl_handle);
  };

  ze_host_mem_alloc_desc_t hdesc{};
  hdesc.stype = ZE_STRUCTURE_TYPE_HOST_MEM_ALLOC_DESC;
  if (api.zeMemAllocHost(ctx, &hdesc, buf_bytes, 4096u, &host_stage) != ZE_RESULT_SUCCESS ||
      api.zeMemAllocHost(ctx, &hdesc, buf_bytes, 4096u, &host_src) != ZE_RESULT_SUCCESS ||
      api.zeMemAllocHost(ctx, &hdesc, buf_bytes, 4096u, &host_chk) != ZE_RESULT_SUCCESS) {
    std::fprintf(stderr, "ERROR: zeMemAllocHost(%zu B) failed\n", buf_bytes);
    cleanup();
    return 1;
  }
  std::memset(host_stage, 0, buf_bytes);
  std::memset(host_chk, 0, buf_bytes);

  for (size_t i = 0; i < n; ++i) {
    auto& d = devs[i];
    d.info = selected[i];
    d.q_ordinal = (cfg.use_copy_queue && d.info.has_dedicated_copy_queue)
                      ? d.info.copy_queue_ordinal
                      : d.info.compute_queue_ordinal;
    ze_command_queue_desc_t qd{};
    qd.stype = ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC;
    qd.ordinal = d.q_ordinal;
    qd.mode = ZE_COMMAND_QUEUE_MODE_ASYNCHRONOUS;
    qd.priority = ZE_COMMAND_QUEUE_PRIORITY_NORMAL;
    rc = api.zeCommandQueueCreate(ctx, d.info.device, &qd, &d.queue);
    if (rc != ZE_RESULT_SUCCESS || !d.queue) {
      std::fprintf(stderr, "ERROR: dev %zu zeCommandQueueCreate failed: %s\n", i,
                   detail::ze_result_hex(rc).c_str());
      cleanup();
      return 1;
    }
    ze_fence_desc_t fd{};
    fd.stype = ZE_STRUCTURE_TYPE_FENCE_DESC;
    rc = api.zeFenceCreate(d.queue, &fd, &d.fence);
    if (rc != ZE_RESULT_SUCCESS || !d.fence) {
      std::fprintf(stderr, "ERROR: dev %zu zeFenceCreate failed: %s\n", i,
                   detail::ze_result_hex(rc).c_str());
      cleanup();
      return 1;
    }
    ze_command_list_desc_t cld{};
    cld.stype = ZE_STRUCTURE_TYPE_COMMAND_LIST_DESC;
    cld.commandQueueGroupOrdinal = d.q_ordinal;
    cld.flags = ZE_COMMAND_LIST_FLAG_IN_ORDER;
    rc = api.zeCommandListCreate(ctx, d.info.device, &cld, &d.scratch_cl);
    if (rc != ZE_RESULT_SUCCESS || !d.scratch_cl) {
      std::fprintf(stderr, "ERROR: dev %zu zeCommandListCreate failed: %s\n", i,
                   detail::ze_result_hex(rc).c_str());
      cleanup();
      return 1;
    }
    ze_device_mem_alloc_desc_t dd{};
    dd.stype = ZE_STRUCTURE_TYPE_DEVICE_MEM_ALLOC_DESC;
    if (api.zeMemAllocDevice(ctx, &dd, buf_bytes, 4096u, d.info.device, &d.dev_buf_a) !=
            ZE_RESULT_SUCCESS ||
        api.zeMemAllocDevice(ctx, &dd, buf_bytes, 4096u, d.info.device, &d.dev_buf_b) !=
            ZE_RESULT_SUCCESS) {
      std::fprintf(stderr, "ERROR: dev %zu zeMemAllocDevice(%zu B) failed\n", i, buf_bytes);
      cleanup();
      return 1;
    }
  }

  std::printf("\n=== Probe Config ===\n");
  std::printf("  queue_mode=%s  lat_bytes=%zu  bw_bytes=%zu  iters=%d  bw_iters=%d\n",
              cfg.use_copy_queue ? "dedicated_copy_if_avail" : "compute",
              cfg.lat_bytes, cfg.bw_bytes, cfg.iters, cfg.bw_iters);

  // Per-device H2D / D2H baseline over pinned host USM.
  std::printf("\n=== Per-Device Pinned-Host Baseline (%zu B) ===\n", cfg.bw_bytes);
  for (size_t i = 0; i < n; ++i) {
    ze_command_list_handle_t cl_h2d = nullptr;
    ze_command_list_handle_t cl_d2h = nullptr;
    if (!record_copy_cl(api, ctx, devs[i].info.device, devs[i].q_ordinal, devs[i].dev_buf_a,
                        host_stage, cfg.bw_bytes, cl_h2d, "base_h2d") ||
        !record_copy_cl(api, ctx, devs[i].info.device, devs[i].q_ordinal, host_stage,
                        devs[i].dev_buf_a, cfg.bw_bytes, cl_d2h, "base_d2h")) {
      if (cl_h2d) api.zeCommandListDestroy(cl_h2d);
      if (cl_d2h) api.zeCommandListDestroy(cl_d2h);
      cleanup();
      return 1;
    }
    for (int w = 0; w < cfg.bw_warmup; ++w) {
      (void)exec_cl_sync(api, devs[i].queue, devs[i].fence, cl_h2d, "base_h2d_w");
      (void)exec_cl_sync(api, devs[i].queue, devs[i].fence, cl_d2h, "base_d2h_w");
    }
    std::vector<double> h2d_us, d2h_us;
    h2d_us.reserve(cfg.bw_iters);
    d2h_us.reserve(cfg.bw_iters);
    for (int k = 0; k < cfg.bw_iters; ++k) {
      auto t0 = std::chrono::steady_clock::now();
      if (!exec_cl_sync(api, devs[i].queue, devs[i].fence, cl_h2d, "base_h2d")) break;
      auto t1 = std::chrono::steady_clock::now();
      if (!exec_cl_sync(api, devs[i].queue, devs[i].fence, cl_d2h, "base_d2h")) break;
      auto t2 = std::chrono::steady_clock::now();
      h2d_us.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
      d2h_us.push_back(std::chrono::duration<double, std::micro>(t2 - t1).count());
    }
    api.zeCommandListDestroy(cl_h2d);
    api.zeCommandListDestroy(cl_d2h);
    const Stats hs = compute_stats(h2d_us);
    const Stats ds = compute_stats(d2h_us);
    const double h_gbps = (static_cast<double>(cfg.bw_bytes) / 1e9) / (hs.median_us / 1e6);
    const double d_gbps = (static_cast<double>(cfg.bw_bytes) / 1e9) / (ds.median_us / 1e6);
    std::printf("  [%zu %s] q_ord=%u  H2D median=%.1f us (%.2f GB/s)  D2H median=%.1f us (%.2f GB/s)\n",
                i, devs[i].info.pci_bdf.c_str(), devs[i].q_ordinal,
                hs.median_us, h_gbps, ds.median_us, d_gbps);
  }

  // Pairwise measurements for all 6 directed pairs (i -> j).
  std::printf("\n=== Pairwise Transfers (6+ Directed Pairs) ===\n");
  for (size_t i = 0; i < n; ++i) {
    for (size_t j = 0; j < n; ++j) {
      if (i == j) continue;
      const auto& di = devs[i];
      const auto& dj = devs[j];
      const uint8_t seed = static_cast<uint8_t>(1u + i * 7u + j * 13u);
      fill_pattern(static_cast<uint8_t*>(host_src), buf_bytes, seed);
      if (!sync_copy(api, di, di.dev_buf_a, host_src, buf_bytes, "seed_src")) {
        cleanup();
        return 1;
      }

      std::printf("\n--- Pair [%zu %s] -> [%zu %s] (can_access=%u) ---\n",
                  i, di.info.pci_bdf.c_str(), j, dj.info.pci_bdf.c_str(),
                  static_cast<unsigned>(can_peer[i][j]));

      // 1. Pinned-host bounce (always supported): i -> host_stage -> j (and back for RTT).
      {
        ze_command_list_handle_t cl_i2h_l = nullptr, cl_h2j_l = nullptr;
        ze_command_list_handle_t cl_j2h_l = nullptr, cl_h2i_l = nullptr;
        ze_command_list_handle_t cl_i2h_b = nullptr, cl_h2j_b = nullptr;
        bool ok =
            record_copy_cl(api, ctx, di.info.device, di.q_ordinal, host_stage, di.dev_buf_a,
                           cfg.lat_bytes, cl_i2h_l, "hb_i2h_l") &&
            record_copy_cl(api, ctx, dj.info.device, dj.q_ordinal, dj.dev_buf_a, host_stage,
                           cfg.lat_bytes, cl_h2j_l, "hb_h2j_l") &&
            record_copy_cl(api, ctx, dj.info.device, dj.q_ordinal, host_stage, dj.dev_buf_a,
                           cfg.lat_bytes, cl_j2h_l, "hb_j2h_l") &&
            record_copy_cl(api, ctx, di.info.device, di.q_ordinal, di.dev_buf_b, host_stage,
                           cfg.lat_bytes, cl_h2i_l, "hb_h2i_l") &&
            record_copy_cl(api, ctx, di.info.device, di.q_ordinal, host_stage, di.dev_buf_a,
                           cfg.bw_bytes, cl_i2h_b, "hb_i2h_b") &&
            record_copy_cl(api, ctx, dj.info.device, dj.q_ordinal, dj.dev_buf_a, host_stage,
                           cfg.bw_bytes, cl_h2j_b, "hb_h2j_b");

        if (ok) {
          (void)sync_fill_zero(api, dj, dj.dev_buf_a, cfg.bw_bytes, "zero_dst_hb");
          (void)sync_fill_zero(api, di, di.dev_buf_b, cfg.lat_bytes, "zero_rt_hb");
          ok = exec_cl_sync(api, di.queue, di.fence, cl_i2h_b, "hb_verify_i2h") &&
               exec_cl_sync(api, dj.queue, dj.fence, cl_h2j_b, "hb_verify_h2j") &&
               sync_copy(api, dj, host_chk, dj.dev_buf_a, cfg.bw_bytes, "hb_verify_chk");
          size_t bad = 0;
          if (!ok || !verify_pattern(static_cast<uint8_t*>(host_chk), cfg.bw_bytes, seed, bad)) {
            std::printf("  host_bounce: FAILED integrity (ok=%d bad_idx=%zu)\n", ok ? 1 : 0, bad);
            ok = false;
          }
        }
        if (ok) {
          for (int w = 0; w < cfg.warmup; ++w) {
            (void)exec_cl_sync(api, di.queue, di.fence, cl_i2h_l, "hb_w1");
            (void)exec_cl_sync(api, dj.queue, dj.fence, cl_h2j_l, "hb_w2");
            (void)exec_cl_sync(api, dj.queue, dj.fence, cl_j2h_l, "hb_w3");
            (void)exec_cl_sync(api, di.queue, di.fence, cl_h2i_l, "hb_w4");
          }
          std::vector<double> rtt_us;
          rtt_us.reserve(cfg.iters);
          for (int k = 0; k < cfg.iters; ++k) {
            const auto t0 = std::chrono::steady_clock::now();
            if (!exec_cl_sync(api, di.queue, di.fence, cl_i2h_l, "hb_1") ||
                !exec_cl_sync(api, dj.queue, dj.fence, cl_h2j_l, "hb_2") ||
                !exec_cl_sync(api, dj.queue, dj.fence, cl_j2h_l, "hb_3") ||
                !exec_cl_sync(api, di.queue, di.fence, cl_h2i_l, "hb_4")) {
              ok = false;
              break;
            }
            const auto t1 = std::chrono::steady_clock::now();
            rtt_us.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
          }
          const Stats rs = compute_stats(rtt_us);
          std::printf("  host_bounce  lat(%zu B): RTT median=%.1f us (p95=%.1f, min=%.1f)  1-way=%.1f us\n",
                      cfg.lat_bytes, rs.median_us, rs.p95_us, rs.min_us, rs.median_us * 0.5);

          for (int w = 0; w < cfg.bw_warmup; ++w) {
            (void)exec_cl_sync(api, di.queue, di.fence, cl_i2h_b, "hb_bw1");
            (void)exec_cl_sync(api, dj.queue, dj.fence, cl_h2j_b, "hb_bw2");
          }
          std::vector<double> bw_us;
          bw_us.reserve(cfg.bw_iters);
          for (int k = 0; k < cfg.bw_iters; ++k) {
            const auto t0 = std::chrono::steady_clock::now();
            if (!exec_cl_sync(api, di.queue, di.fence, cl_i2h_b, "hb_b1") ||
                !exec_cl_sync(api, dj.queue, dj.fence, cl_h2j_b, "hb_b2")) {
              ok = false;
              break;
            }
            const auto t1 = std::chrono::steady_clock::now();
            bw_us.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
          }
          const Stats bs = compute_stats(bw_us);
          const double gbps = (static_cast<double>(cfg.bw_bytes) / 1e9) / (bs.median_us / 1e6);
          std::printf("  host_bounce   bw(%zu B): median=%.1f us  eff=%.2f GB/s\n",
                      cfg.bw_bytes, bs.median_us, gbps);
        }
        for (auto cl : {cl_i2h_l, cl_h2j_l, cl_j2h_l, cl_h2i_l, cl_i2h_b, cl_h2j_b}) {
          if (cl) api.zeCommandListDestroy(cl);
        }
      }

      // 2. Direct P2P (push on i's queue; pull on j's queue).
      const bool try_p2p = (can_peer[i][j] != 0u && can_peer[j][i] != 0u) || cfg.force_p2p;
      if (!try_p2p) {
        std::printf("  p2p_push/pull: SKIPPED (zeDeviceCanAccessPeer=0; pass --force-p2p to test)\n");
        continue;
      }
      for (int pull = 0; pull < 2; ++pull) {
        const char* label = pull ? "p2p_pull   " : "p2p_push   ";
        const DevCtx& fwd_exec = pull ? dj : di;
        const DevCtx& rev_exec = pull ? di : dj;
        ze_command_list_handle_t cl_fwd_l = nullptr, cl_rev_l = nullptr, cl_fwd_b = nullptr;
        bool ok =
            record_copy_cl(api, ctx, fwd_exec.info.device, fwd_exec.q_ordinal, dj.dev_buf_a,
                           di.dev_buf_a, cfg.lat_bytes, cl_fwd_l, "p2p_fwd_l") &&
            record_copy_cl(api, ctx, rev_exec.info.device, rev_exec.q_ordinal, di.dev_buf_b,
                           dj.dev_buf_a, cfg.lat_bytes, cl_rev_l, "p2p_rev_l") &&
            record_copy_cl(api, ctx, fwd_exec.info.device, fwd_exec.q_ordinal, dj.dev_buf_a,
                           di.dev_buf_a, cfg.bw_bytes, cl_fwd_b, "p2p_fwd_b");
        if (ok) {
          (void)sync_fill_zero(api, dj, dj.dev_buf_a, cfg.bw_bytes, "zero_dst_p2p");
          ok = exec_cl_sync(api, fwd_exec.queue, fwd_exec.fence, cl_fwd_b, "p2p_verify") &&
               sync_copy(api, dj, host_chk, dj.dev_buf_a, cfg.bw_bytes, "p2p_verify_chk");
          size_t bad = 0;
          if (!ok || !verify_pattern(static_cast<uint8_t*>(host_chk), cfg.bw_bytes, seed, bad)) {
            std::printf("  %s: FAILED integrity or runtime error (ok=%d bad_idx=%zu)\n",
                        label, ok ? 1 : 0, bad);
            ok = false;
          }
        }
        if (ok) {
          for (int w = 0; w < cfg.warmup; ++w) {
            (void)exec_cl_sync(api, fwd_exec.queue, fwd_exec.fence, cl_fwd_l, "p2p_w1");
            (void)exec_cl_sync(api, rev_exec.queue, rev_exec.fence, cl_rev_l, "p2p_w2");
          }
          std::vector<double> rtt_us;
          rtt_us.reserve(cfg.iters);
          for (int k = 0; k < cfg.iters; ++k) {
            const auto t0 = std::chrono::steady_clock::now();
            if (!exec_cl_sync(api, fwd_exec.queue, fwd_exec.fence, cl_fwd_l, "p2p_1") ||
                !exec_cl_sync(api, rev_exec.queue, rev_exec.fence, cl_rev_l, "p2p_2")) {
              ok = false;
              break;
            }
            const auto t1 = std::chrono::steady_clock::now();
            rtt_us.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
          }
          const Stats rs = compute_stats(rtt_us);
          std::printf("  %s  lat(%zu B): RTT median=%.1f us (p95=%.1f, min=%.1f)  1-way=%.1f us\n",
                      label, cfg.lat_bytes, rs.median_us, rs.p95_us, rs.min_us, rs.median_us * 0.5);

          for (int w = 0; w < cfg.bw_warmup; ++w) {
            (void)exec_cl_sync(api, fwd_exec.queue, fwd_exec.fence, cl_fwd_b, "p2p_bw");
          }
          std::vector<double> bw_us;
          bw_us.reserve(cfg.bw_iters);
          for (int k = 0; k < cfg.bw_iters; ++k) {
            const auto t0 = std::chrono::steady_clock::now();
            if (!exec_cl_sync(api, fwd_exec.queue, fwd_exec.fence, cl_fwd_b, "p2p_b1")) {
              ok = false;
              break;
            }
            const auto t1 = std::chrono::steady_clock::now();
            bw_us.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
          }
          const Stats bs = compute_stats(bw_us);
          const double gbps = (static_cast<double>(cfg.bw_bytes) / 1e9) / (bs.median_us / 1e6);
          std::printf("  %s   bw(%zu B): median=%.1f us  eff=%.2f GB/s\n",
                      label, cfg.bw_bytes, bs.median_us, gbps);
        }
        for (auto cl : {cl_fwd_l, cl_rev_l, cl_fwd_b}) {
          if (cl) api.zeCommandListDestroy(cl);
        }
      }
    }
  }

  cleanup();
  return 0;
}
