// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// Unit tests for Catalyst-CUDA Windows/WSL2 fixes:
//   1. ELF64 EM_CUDA cubin ABI / .note.nv.cuinfo / .note.nv.tkinfo pre-flight check
//      against cuDriverGetVersion() before cuModuleLoadData.
//   2. Pinned-memory OOM demotion to 4096B-aligned pageable RAM + reusable pinned
//      bounce-buffer async staging pipeline (OffloadBounceStager / OffloadBounceCoordinator).

#include "kps/keel/catalyst_cuda_runtime.hpp"

#include <atomic>
#include <cassert>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace {

using namespace kps::keel::catalyst_cuda;
using namespace kps::keel::catalyst_cuda::detail;

// Helper to append little-endian scalars to a byte buffer.
void push_u16(std::vector<uint8_t>& b, uint16_t v) {
  b.push_back(static_cast<uint8_t>(v & 0xffu));
  b.push_back(static_cast<uint8_t>((v >> 8u) & 0xffu));
}

void push_u32(std::vector<uint8_t>& b, uint32_t v) {
  for (int i = 0; i < 4; ++i) b.push_back(static_cast<uint8_t>((v >> (i * 8)) & 0xffu));
}

void pad4(std::vector<uint8_t>& b) {
  while (b.size() % 4u != 0u) b.push_back(0u);
}

std::vector<uint8_t> make_elf_note(
    const char* owner, uint32_t ntype, const std::vector<uint8_t>& desc) {
  std::vector<uint8_t> out;
  const uint32_t namesz = static_cast<uint32_t>(std::strlen(owner) + 1u);  // includes NUL
  const uint32_t descsz = static_cast<uint32_t>(desc.size());
  push_u32(out, namesz);
  push_u32(out, descsz);
  push_u32(out, ntype);
  out.insert(out.end(), owner, owner + namesz);
  pad4(out);
  out.insert(out.end(), desc.begin(), desc.end());
  pad4(out);
  return out;
}

std::vector<uint8_t> make_cuinfo_note(uint16_t sm_arch, uint16_t toolkit_x10) {
  std::vector<uint8_t> desc;
  push_u16(desc, 0x0002u);
  push_u16(desc, sm_arch);
  push_u16(desc, toolkit_x10);
  push_u16(desc, 0x0000u);
  return make_elf_note("NVIDIA Corp", 0x03e8u, desc);
}

std::vector<uint8_t> make_tkinfo_note(const std::string& banner) {
  // Real NVIDIA .note.nv.tkinfo starts with 24-byte header + NUL-separated strings.
  std::vector<uint8_t> desc(25u, 0u);
  desc[0] = 0x02u;
  const char* tool = "ptxas";
  desc.insert(desc.end(), tool, tool + 6u);
  desc.insert(desc.end(), banner.begin(), banner.end());
  desc.push_back(0u);
  return make_elf_note("NVIDIA Corp", 0x07d0u, desc);
}

// Build a minimal valid ELF64 image with optional SHT_NOTE sections and e_flags.
std::vector<uint8_t> build_synthetic_cubin(
    uint16_t e_machine,
    uint8_t abi_version,
    const std::vector<std::vector<uint8_t>>& note_sections,
    uint32_t e_flags = 0u) {
  std::vector<uint8_t> img(64u, 0u);
  img[0] = 0x7fu;
  img[1] = 'E';
  img[2] = 'L';
  img[3] = 'F';
  img[4] = 2u;     // ELFCLASS64
  img[5] = 1u;     // ELFDATA2LSB
  img[6] = 1u;     // EV_CURRENT
  img[7] = 0x41u;  // NVIDIA CUDA OS/ABI
  img[8] = abi_version;

  auto wr16 = [&](size_t off, uint16_t v) { std::memcpy(img.data() + off, &v, 2u); };
  auto wr32 = [&](size_t off, uint32_t v) { std::memcpy(img.data() + off, &v, 4u); };
  auto wr64 = [&](size_t off, uint64_t v) { std::memcpy(img.data() + off, &v, 8u); };

  wr16(16u, 2u);  // ET_EXEC
  wr16(18u, e_machine);
  wr32(20u, 1u);
  wr32(48u, e_flags);
  wr16(52u, 64u);  // e_ehsize
  wr16(58u, 64u);  // e_shentsize

  std::vector<std::pair<uint64_t, uint64_t>> sec_ranges;
  for (const auto& sec : note_sections) {
    while (img.size() % 8u != 0u) img.push_back(0u);
    const uint64_t off = img.size();
    img.insert(img.end(), sec.begin(), sec.end());
    sec_ranges.emplace_back(off, sec.size());
  }
  while (img.size() % 8u != 0u) img.push_back(0u);
  const uint64_t shoff = img.size();
  const uint16_t shnum = static_cast<uint16_t>(1u + sec_ranges.size());

  // Section 0: SHT_NULL
  img.insert(img.end(), 64u, 0u);
  for (const auto& [off, sz] : sec_ranges) {
    std::vector<uint8_t> sh(64u, 0u);
    const uint32_t sht_note = 7u;
    std::memcpy(sh.data() + 4u, &sht_note, 4u);
    std::memcpy(sh.data() + 24u, &off, 8u);
    std::memcpy(sh.data() + 32u, &sz, 8u);
    img.insert(img.end(), sh.begin(), sh.end());
  }

  wr64(40u, shoff);
  wr16(60u, shnum);
  return img;
}

void test_cubin_abi_preflight() {
  std::string err;

  // 1. CUDA 12.6 cubin (ABI v7, cuinfo=126 -> 12060, sm_86) on CUDA 12.6 driver (12060): MUST PASS!
  {
    const auto cubin126 = build_synthetic_cubin(
        190u, 7u,
        {make_tkinfo_note("Cuda compilation tools, release 12.6, V12.6.85"),
         make_cuinfo_note(86u, 126u)});
    CubinElfInfo info{};
    inspect_cubin_elf(cubin126, info);
    assert(info.is_elf64_cuda);
    assert(info.abi_version == 7u);
    assert(info.sm_arch == 86u);
    assert(info.cuinfo_cuda_version == 12060);
    assert(info.tkinfo_cuda_version == 12060);
    assert(info.tkinfo_version_str == "V12.6.85");

    err.clear();
    assert(validate_cubin_driver_compat(cubin126, 12060, "muse_sm86_cu126.cubin", err));
    assert(err.empty());
    assert(validate_cubin_driver_compat(cubin126, 13000, "muse_sm86_cu126.cubin", err));
    // Same-major newer-minor (12.6 on 12.4) allowed under CUDA minor-version compatibility.
    assert(validate_cubin_driver_compat(cubin126, 12040, "muse_sm86_cu126.cubin", err));
    assert(err.empty());
    // Cross-major (12.6 on 11.8) MUST REJECT cleanly.
    assert(!validate_cubin_driver_compat(cubin126, 11080, "muse_sm86_cu126.cubin", err));
    assert(err.find("12.6") != std::string::npos);
    assert(err.find("11.8") != std::string::npos);
  }

  // 2. CUDA 13.0 cubin (ABI v8, cuinfo=130 -> 13000, sm_86) on Driver 560.94 (12060): MUST REJECT cleanly!
  {
    const auto cubin130 = build_synthetic_cubin(
        190u, 8u,
        {make_tkinfo_note("Cuda compilation tools, release 13.0, V13.0.88"),
         make_cuinfo_note(86u, 130u)});
    CubinElfInfo info{};
    inspect_cubin_elf(cubin130, info);
    assert(info.is_elf64_cuda);
    assert(info.abi_version == 8u);
    assert(info.sm_arch == 86u);
    assert(info.cuinfo_cuda_version == 13000);
    assert(info.tkinfo_cuda_version == 13000);
    assert(info.tkinfo_version_str == "V13.0.88");

    err.clear();
    assert(!validate_cubin_driver_compat(cubin130, 12060, "muse_sm86_cu130.cubin", err));
    assert(err.find("13.0") != std::string::npos);
    assert(err.find("12.6") != std::string::npos);
    assert(err.find("12060") != std::string::npos);
    assert(err.find("ABI v8") != std::string::npos);
    assert(err.find("sm_86") != std::string::npos);
    assert(err.find("V13.0.88") != std::string::npos);
    assert(err.find("Rebuild") != std::string::npos);

    // Same CUDA 13.0 cubin MUST PASS on CUDA 13.0 (13000) and 13.1 (13010) drivers!
    err.clear();
    assert(validate_cubin_driver_compat(cubin130, 13000, "muse_sm86_cu130.cubin", err));
    assert(err.empty());
    assert(validate_cubin_driver_compat(cubin130, 13010, "muse_sm86_cu130.cubin", err));

    // Architecture compatibility preflight: sm_86 cubin passes on sm_86 / sm_89,
    // rejects cleanly on sm_80 (older minor) and sm_120 (different major).
    err.clear();
    assert(validate_cubin_arch_compat(cubin130, 8, 6, "muse_sm86.cubin", err));
    assert(validate_cubin_arch_compat(cubin130, 8, 9, "muse_sm86.cubin", err));
    assert(!validate_cubin_arch_compat(cubin130, 8, 0, "muse_sm86.cubin", err));
    assert(err.find("sm_86") != std::string::npos && err.find("sm_80") != std::string::npos);
    err.clear();
    assert(!validate_cubin_arch_compat(cubin130, 12, 0, "muse_sm86.cubin", err));
    assert(err.find("sm_86") != std::string::npos && err.find("sm_120") != std::string::npos);
  }
  {
    const auto cubin89 = build_synthetic_cubin(
        190u, 7u,
        {make_tkinfo_note("Cuda compilation tools, release 12.8, V12.8.93"),
         make_cuinfo_note(89u, 128u)});
    err.clear();
    assert(!validate_cubin_arch_compat(cubin89, 8, 6, "muse_sm89.cubin", err));
    assert(err.find("sm_89") != std::string::npos && err.find("sm_86") != std::string::npos);
    err.clear();
    assert(validate_cubin_arch_compat(cubin89, 8, 9, "muse_sm89.cubin", err));
  }
  // Note-less nvcc 12.8 ELF64 cubin encoding EF_CUDA_SM=0x59 (sm_89) in e_flags (0x590559).
  {
    const auto cubin89_eflags = build_synthetic_cubin(190u, 7u, {}, 0x00590559u);
    CubinElfInfo info{};
    inspect_cubin_elf(cubin89_eflags, info);
    assert(info.is_elf64_cuda && info.sm_arch == 89u);
    err.clear();
    assert(!validate_cubin_arch_compat(cubin89_eflags, 8, 6, "muse_sm89.cubin", err));
    assert(err.find("sm_89") != std::string::npos && err.find("sm_86") != std::string::npos);
    err.clear();
    assert(validate_cubin_arch_compat(cubin89_eflags, 8, 9, "muse_sm89.cubin", err));
  }

  // 3. Stripped CUDA 13.0 cubin (ABI v8, ZERO note sections) on CUDA 12.6 driver: MUST STILL REJECT!
  {
    const auto stripped130 = build_synthetic_cubin(190u, 8u, {});
    err.clear();
    assert(!validate_cubin_driver_compat(stripped130, 12060, "stripped.cubin", err));
    assert(err.find("ABI v8") != std::string::npos);
    assert(err.find("13.0") != std::string::npos);
    assert(validate_cubin_driver_compat(stripped130, 13000, "stripped.cubin", err));
  }

  // 4. Same-major minor-version compatibility (CUDA 12.8 on 12.6; CUDA 13.2 ABI v8 on 13.0 R580)
  //    MUST PASS, while cross-major CUDA 13.2 on 12.6 MUST REJECT cleanly.
  {
    const auto tk128 = build_synthetic_cubin(
        190u, 7u, {make_tkinfo_note("Cuda compilation tools, release 12.8, V12.8.61")});
    err.clear();
    assert(validate_cubin_driver_compat(tk128, 12060, "tk128.cubin", err));
    assert(err.empty());
    assert(validate_cubin_driver_compat(tk128, 12080, "tk128.cubin", err));

    const auto cubin132 = build_synthetic_cubin(
        190u, 8u,
        {make_tkinfo_note("Cuda compilation tools, release 13.2, V13.2.10"),
         make_cuinfo_note(121u, 132u)});
    err.clear();
    assert(validate_cubin_driver_compat(cubin132, 13000, "muse_sm121_cu132.cubin", err));
    assert(err.empty());
    assert(!validate_cubin_driver_compat(cubin132, 12060, "muse_sm121_cu132.cubin", err));
    assert(err.find("13.2") != std::string::npos);
  }

  // 5. Non-ELF PTX text, non-CUDA ELF, unknown driver (0), and truncated bytes: NEVER crash or falsely reject.
  {
    const std::string ptx_text = ".version 8.5\n.target sm_86\n.address_size 64\n";
    const std::vector<uint8_t> ptx(ptx_text.begin(), ptx_text.end());
    assert(validate_cubin_driver_compat(ptx, 12060, "kernel.ptx", err));

    const auto x86_elf = build_synthetic_cubin(62u /* EM_X86_64 */, 8u, {});
    assert(validate_cubin_driver_compat(x86_elf, 12060, "host.o", err));

    const auto cubin130 = build_synthetic_cubin(190u, 8u, {make_cuinfo_note(86u, 130u)});
    assert(validate_cubin_driver_compat(cubin130, 0, "unknown_drv.cubin", err));

    const std::vector<uint8_t> tiny{0x7fu, 'E', 'L', 'F'};
    assert(validate_cubin_driver_compat(tiny, 12060, "tiny", err));
  }

  std::printf("[PASS] Cubin ELF64 ABI / .note.nv.cuinfo / .note.nv.tkinfo pre-flight tests\n");
}

// Deterministic byte pattern for layer l so any corruption or race is caught instantly.
void fill_layer_pattern(uint8_t* ptr, size_t bytes, int32_t layer) {
  for (size_t i = 0; i < bytes; ++i) {
    ptr[i] = static_cast<uint8_t>((static_cast<uint32_t>(layer) * 131u + static_cast<uint32_t>(i) * 17u + 37u) & 0xffu);
  }
}

void verify_layer_pattern(const uint8_t* ptr, size_t bytes, int32_t layer) {
  for (size_t i = 0; i < bytes; ++i) {
    const uint8_t exp =
        static_cast<uint8_t>((static_cast<uint32_t>(layer) * 131u + static_cast<uint32_t>(i) * 17u + 37u) & 0xffu);
    assert(ptr[i] == exp);
  }
}

// Test 1: Aligned pageable allocator + simulated WSL2 pinned quota cap & full demotion before bounce alloc.
void test_pinned_quota_demotion_and_stepdown() {
  constexpr size_t kLayerBytes = 64u * 1024u;
  constexpr int32_t kNumOffloaded = 40;

  auto run_budget_scenario = [&](size_t pinned_cap_bytes, int32_t want_bounce, int32_t expected_bounce) {
    size_t pinned_used = 0u;
    size_t peak_pinned = 0u;
    auto mock_pin_alloc = [&](size_t sz, CudaHostBuffer& out) -> bool {
      if (pinned_used + sz > pinned_cap_bytes) return false;
      std::string err;
      assert(alloc_aligned_host_pageable(sz, out, err));
      pinned_used += sz;
      peak_pinned = std::max(peak_pinned, pinned_used);
      return true;
    };
    auto mock_pin_free = [&](CudaHostBuffer& buf) {
      if (buf.ptr) {
        assert(pinned_used >= buf.size);
        pinned_used -= buf.size;
        free_aligned_host_pageable(buf);
      }
    };

    std::vector<CudaHostBuffer> slabs(kNumOffloaded);
    std::vector<uint8_t> is_pinned(kNumOffloaded, 0u);
    bool bounce_mode = false;
    std::string err;

    for (int32_t l = 0; l < kNumOffloaded; ++l) {
      if (!bounce_mode) {
        if (mock_pin_alloc(kLayerBytes, slabs[static_cast<size_t>(l)])) {
          is_pinned[static_cast<size_t>(l)] = 1u;
        } else {
          // Demote all already-pinned slabs FIRST so the full pinned quota is reclaimed!
          for (int32_t j = 0; j < l; ++j) {
            if (is_pinned[static_cast<size_t>(j)]) {
              CudaHostBuffer pg{};
              assert(alloc_aligned_host_pageable(slabs[static_cast<size_t>(j)].size, pg, err));
              assert((reinterpret_cast<uintptr_t>(pg.ptr) & 4095u) == 0u);
              std::memcpy(pg.ptr, slabs[static_cast<size_t>(j)].ptr, slabs[static_cast<size_t>(j)].size);
              mock_pin_free(slabs[static_cast<size_t>(j)]);
              slabs[static_cast<size_t>(j)] = pg;
              is_pinned[static_cast<size_t>(j)] = 0u;
            }
          }
          assert(pinned_used == 0u);
          bounce_mode = true;
        }
      }
      if (bounce_mode) {
        assert(alloc_aligned_host_pageable(kLayerBytes, slabs[static_cast<size_t>(l)], err));
        assert((reinterpret_cast<uintptr_t>(slabs[static_cast<size_t>(l)].ptr) & 4095u) == 0u);
        is_pinned[static_cast<size_t>(l)] = 0u;
      }
      fill_layer_pattern(slabs[static_cast<size_t>(l)].bytes(), kLayerBytes, l);
    }

    assert(bounce_mode);
    assert(pinned_used == 0u);

    // Step down bounce slots B = want_bounce -> 1 -> 0 until it fits inside reclaimed pinned cap.
    std::vector<CudaHostBuffer> bounce_bufs(static_cast<size_t>(want_bounce));
    int32_t got_bounce = 0;
    for (int32_t b_try = want_bounce; b_try >= 1; --b_try) {
      bool ok = true;
      for (int32_t b = 0; b < b_try; ++b) {
        if (!mock_pin_alloc(kLayerBytes, bounce_bufs[static_cast<size_t>(b)])) {
          ok = false;
          break;
        }
      }
      if (ok) {
        got_bounce = b_try;
        break;
      }
      for (int32_t b = 0; b < b_try; ++b) mock_pin_free(bounce_bufs[static_cast<size_t>(b)]);
    }
    assert(got_bounce == expected_bounce);
    assert(pinned_used == static_cast<size_t>(expected_bounce) * kLayerBytes);
    assert(peak_pinned <= pinned_cap_bytes);

    // Verify every single demoted + newly allocated layer preserved its exact bytes!
    for (int32_t l = 0; l < kNumOffloaded; ++l) {
      verify_layer_pattern(slabs[static_cast<size_t>(l)].bytes(), kLayerBytes, l);
    }

    for (auto& bb : bounce_bufs) mock_pin_free(bb);
    for (auto& sb : slabs) free_aligned_host_pageable(sb);
    assert(pinned_used == 0u);
  };

  // WSL2-like 6-layer pinned cap -> demotes after layer 6, allocates all 3 bounce slots!
  run_budget_scenario(6u * kLayerBytes, 3, 3);
  // Tighter 2-layer cap -> steps down cleanly to B = 2.
  run_budget_scenario(2u * kLayerBytes, 3, 2);
  // Minimal 1-layer cap -> steps down cleanly to B = 1.
  run_budget_scenario(1u * kLayerBytes, 3, 1);
  // Zero pinned cap -> steps down cleanly to B = 0 (direct pageable fallback, never aborts).
  run_budget_scenario(0u, 3, 0);

  std::printf("[PASS] Pinned quota OOM demotion + bounce step-down (B=3/2/1/0) tests\n");
}

// Test 2: Full OffloadBounceCoordinator async overlap + DMA hazard detection + bit-exactness.
void test_bounce_coordinator_pipeline(
    int32_t K,
    int32_t B,
    const std::vector<int32_t>& visit_layers,
    int32_t resident_prefix,
    int32_t num_passes,
    bool test_fused_lookahead,
    bool test_midpass_abort) {
  constexpr size_t kSlabBytes = 32u * 1024u;
  int32_t max_layer = resident_prefix;
  for (int32_t l : visit_layers) max_layer = std::max(max_layer, l + 1);

  // Allocate pageable host slabs for all offloaded layers and pinned bounce buffers + simulated VRAM ring.
  std::vector<CudaHostBuffer> host_slabs(static_cast<size_t>(max_layer));
  std::string err;
  for (int32_t l = resident_prefix; l < max_layer; ++l) {
    assert(alloc_aligned_host_pageable(kSlabBytes, host_slabs[static_cast<size_t>(l)], err));
    fill_layer_pattern(host_slabs[static_cast<size_t>(l)].bytes(), kSlabBytes, l);
  }
  std::vector<CudaHostBuffer> bounce_bufs(static_cast<size_t>(B));
  for (int32_t b = 0; b < B; ++b) {
    assert(alloc_aligned_host_pageable(kSlabBytes, bounce_bufs[static_cast<size_t>(b)], err));
  }
  std::vector<std::vector<uint8_t>> vram_ring(static_cast<size_t>(K), std::vector<uint8_t>(kSlabBytes, 0u));

  // Simulated async PCIe copy_stream_ thread to exercise real concurrency + hazard detection.
  struct DmaOp {
    int32_t ring_slot;
    int32_t bounce_slot;
    uint64_t ready_seq;
    uint64_t h2d_seq;
  };
  std::mutex dma_mu;
  std::condition_variable dma_cv;
  std::deque<DmaOp> dma_q;
  bool dma_stop = false;
  uint64_t next_seq = 1u;
  std::vector<uint64_t> ring_ready_done(static_cast<size_t>(K), 0u);
  std::vector<uint64_t> ring_ready_target(static_cast<size_t>(K), 0u);
  std::vector<uint64_t> bounce_h2d_done(static_cast<size_t>(B), 0u);
  std::vector<uint64_t> bounce_h2d_target(static_cast<size_t>(B), 0u);
  std::vector<std::atomic<int>> bounce_dma_active(static_cast<size_t>(B));
  for (auto& a : bounce_dma_active) a.store(0);

  std::thread dma_thread([&]() {
    for (;;) {
      DmaOp op{};
      {
        std::unique_lock<std::mutex> lk(dma_mu);
        dma_cv.wait(lk, [&]() { return dma_stop || !dma_q.empty(); });
        if (dma_stop && dma_q.empty()) return;
        op = dma_q.front();
        dma_q.pop_front();
      }
      bounce_dma_active[static_cast<size_t>(op.bounce_slot)].fetch_add(1, std::memory_order_acq_rel);
      std::memcpy(vram_ring[static_cast<size_t>(op.ring_slot)].data(),
                  bounce_bufs[static_cast<size_t>(op.bounce_slot)].ptr,
                  kSlabBytes);
      // Small deterministic jitter to exercise real overlap between stager thread and DMA thread.
      std::this_thread::sleep_for(std::chrono::microseconds(25));
      bounce_dma_active[static_cast<size_t>(op.bounce_slot)].fetch_sub(1, std::memory_order_acq_rel);
      {
        std::lock_guard<std::mutex> lk(dma_mu);
        bounce_h2d_done[static_cast<size_t>(op.bounce_slot)] = op.h2d_seq;
        ring_ready_done[static_cast<size_t>(op.ring_slot)] = op.ready_seq;
      }
      dma_cv.notify_all();
    }
  });

  auto sync_dma_stream = [&]() {
    std::unique_lock<std::mutex> lk(dma_mu);
    dma_cv.wait(lk, [&]() {
      if (!dma_q.empty()) return false;
      for (int32_t s = 0; s < K; ++s) {
        if (ring_ready_done[static_cast<size_t>(s)] < ring_ready_target[static_cast<size_t>(s)]) return false;
      }
      for (int32_t b = 0; b < B; ++b) {
        if (bounce_h2d_done[static_cast<size_t>(b)] < bounce_h2d_target[static_cast<size_t>(b)]) return false;
      }
      return true;
    });
  };

  OffloadBounceCoordinator<3> coord;
  coord.init(B);

  for (int32_t pass = 0; pass < num_passes; ++pass) {
    // Build full visit list (resident prefix + offloaded visits).
    std::vector<int32_t> visits;
    for (int32_t l = 0; l < resident_prefix; ++l) visits.push_back(l);
    for (int32_t l : visit_layers) visits.push_back(l);

    std::vector<int32_t> visit_to_p(visits.size(), -1);
    std::vector<int32_t> ov;
    for (size_t i = 0; i < visits.size(); ++i) {
      if (visits[i] >= resident_prefix) {
        visit_to_p[i] = static_cast<int32_t>(ov.size());
        ov.push_back(visits[i]);
      }
    }
    const int32_t P = static_cast<int32_t>(ov.size());
    std::vector<uint8_t> dma_enqueued(static_cast<size_t>(P), 0u);
    std::vector<uint8_t> acquired(static_cast<size_t>(P), 0u);
    std::vector<uint8_t> released(static_cast<size_t>(P), 0u);

    auto issue_dma = [&](int32_t ring_slot, int32_t /*layer*/, int32_t bounce_slot, std::string&) -> bool {
      // Wait for prior compute on ring_slot (in synchronous CPU verification compute already finished at release).
      std::lock_guard<std::mutex> lk(dma_mu);
      const uint64_t hseq = next_seq++;
      const uint64_t rseq = next_seq++;
      bounce_h2d_target[static_cast<size_t>(bounce_slot)] = hseq;
      ring_ready_target[static_cast<size_t>(ring_slot)] = rseq;
      dma_q.push_back(DmaOp{ring_slot, bounce_slot, rseq, hseq});
      dma_cv.notify_one();
      return true;
    };

    auto wait_h2d = [&](int32_t bounce_slot, std::string&) -> bool {
      std::unique_lock<std::mutex> lk(dma_mu);
      const uint64_t tgt = bounce_h2d_target[static_cast<size_t>(bounce_slot)];
      dma_cv.wait(lk, [&]() { return bounce_h2d_done[static_cast<size_t>(bounce_slot)] >= tgt; });
      // Assert zero concurrent DMA still touching bounce_slot!
      assert(bounce_dma_active[static_cast<size_t>(bounce_slot)].load(std::memory_order_acquire) == 0);
      return true;
    };

    auto wait_ring_ready = [&](int32_t ring_slot) {
      std::unique_lock<std::mutex> lk(dma_mu);
      const uint64_t tgt = ring_ready_target[static_cast<size_t>(ring_slot)];
      dma_cv.wait(lk, [&]() { return ring_ready_done[static_cast<size_t>(ring_slot)] >= tgt; });
    };

    // begin()
    const int32_t init_n = std::min(K, P);
    for (int32_t p = 0; p < init_n; ++p) {
      const int32_t b = p % B;
      assert(coord.schedule_copy(
          p, p % K, ov[static_cast<size_t>(p)],
          bounce_bufs[static_cast<size_t>(b)].ptr,
          host_slabs[static_cast<size_t>(ov[static_cast<size_t>(p)])].ptr,
          kSlabBytes, issue_dma, wait_h2d, dma_enqueued, err));
    }
    if (P > 0) {
      assert(coord.ensure_enqueued(0, issue_dma, dma_enqueued, err));
    }

    auto do_acquire = [&](int32_t li) {
      assert(coord.pump_ready(issue_dma, dma_enqueued, err));
      const int32_t p = visit_to_p[static_cast<size_t>(li)];
      if (p < 0 || acquired[static_cast<size_t>(p)]) return;
      assert(coord.ensure_enqueued(p, issue_dma, dma_enqueued, err));
      wait_ring_ready(p % K);
      verify_layer_pattern(vram_ring[static_cast<size_t>(p % K)].data(), kSlabBytes, ov[static_cast<size_t>(p)]);
      acquired[static_cast<size_t>(p)] = 1u;
    };

    auto do_release = [&](int32_t li) {
      const int32_t p = visit_to_p[static_cast<size_t>(li)];
      if (p < 0 || released[static_cast<size_t>(p)]) return;
      // Re-verify VRAM ring slot was NEVER clobbered while acquired!
      verify_layer_pattern(vram_ring[static_cast<size_t>(p % K)].data(), kSlabBytes, ov[static_cast<size_t>(p)]);
      released[static_cast<size_t>(p)] = 1u;
      const int32_t next_p = p + K;
      if (next_p < P) {
        const int32_t b = next_p % B;
        assert(coord.schedule_copy(
            next_p, p % K, ov[static_cast<size_t>(next_p)],
            bounce_bufs[static_cast<size_t>(b)].ptr,
            host_slabs[static_cast<size_t>(ov[static_cast<size_t>(next_p)])].ptr,
            kSlabBytes, issue_dma, wait_h2d, dma_enqueued, err));
      } else {
        assert(coord.pump_ready(issue_dma, dma_enqueued, err));
      }
    };

    const bool abort_this_pass = (test_midpass_abort && pass == 1);
    const size_t stop_at = abort_this_pass ? (visits.size() / 2u) : visits.size();
    for (size_t li = 0; li < stop_at; ++li) {
      do_acquire(static_cast<int32_t>(li));
      if (test_fused_lookahead && li + 1u < stop_at && K >= 2) {
        // Mimic fused post-FFN + next-layer RMSNorm calling acquire(li + 1) BEFORE release(li).
        do_acquire(static_cast<int32_t>(li + 1u));
      }
      do_release(static_cast<int32_t>(li));
    }

    if (abort_this_pass) {
      sync_dma_stream();
      coord.reset_after_abort();
    } else {
      assert(!coord.has_pending());
    }
  }

  sync_dma_stream();
  coord.shutdown();
  {
    std::lock_guard<std::mutex> lk(dma_mu);
    dma_stop = true;
  }
  dma_cv.notify_all();
  dma_thread.join();

  for (auto& bb : bounce_bufs) free_aligned_host_pageable(bb);
  for (auto& sb : host_slabs) free_aligned_host_pageable(sb);
}

void test_all_bounce_pipelines() {
  // 40 offloaded layers (12..51) behind 12 resident layers — mirrors RTX 3070 8 GB Muse 52-layer split!
  std::vector<int32_t> layers_40;
  for (int32_t l = 12; l < 52; ++l) layers_40.push_back(l);

  test_bounce_coordinator_pipeline(/*K=*/3, /*B=*/3, layers_40, /*resident=*/12, /*passes=*/3, true, false);
  test_bounce_coordinator_pipeline(/*K=*/3, /*B=*/2, layers_40, /*resident=*/12, /*passes=*/3, true, false);
  test_bounce_coordinator_pipeline(/*K=*/3, /*B=*/1, layers_40, /*resident=*/12, /*passes=*/2, true, false);
  test_bounce_coordinator_pipeline(/*K=*/2, /*B=*/2, layers_40, /*resident=*/12, /*passes=*/2, true, false);
  // Single offloaded layer (K=1, B=1)
  test_bounce_coordinator_pipeline(/*K=*/1, /*B=*/1, {7}, /*resident=*/7, /*passes=*/3, false, false);
  // Looping sidecar repeated visits + mid-pass abort & clean recovery!
  test_bounce_coordinator_pipeline(/*K=*/3, /*B=*/3, {2, 3, 4, 2, 3, 4, 5, 6}, /*resident=*/2, /*passes=*/3, true, true);
  test_bounce_coordinator_pipeline(/*K=*/3, /*B=*/2, {2, 3, 4, 2, 3, 4, 5, 6}, /*resident=*/2, /*passes=*/3, true, true);

  std::printf("[PASS] OffloadBounceCoordinator async pipeline tests (K=3/2/1, B=3/2/1, fused lookahead, loops, abort recovery)\n");
}

void test_cuda_device_spec_selection() {
  std::string err;
  ParsedCudaDeviceSpec p{};
  assert(parse_cuda_device_spec("0", p, err) && p.is_ordinal && !p.is_pci_bdf && p.ordinal == 0);
  assert(parse_cuda_device_spec(" 1 ", p, err) && p.is_ordinal && p.ordinal == 1);
  assert(parse_cuda_device_spec("01:00.0", p, err) && p.is_pci_bdf && p.canonical_bdf == "0000:01:00.0");
  assert(parse_cuda_device_spec("0000:02:00.0", p, err) && p.is_pci_bdf && p.canonical_bdf == "0000:02:00.0");
  assert(!parse_cuda_device_spec("", p, err));
  assert(!parse_cuda_device_spec("-1", p, err));
  assert(!parse_cuda_device_spec("gpu0", p, err));
  assert(cuda_pci_bdf_matches("0000:01:00.0", "01:00.0"));
  assert(cuda_pci_bdf_matches("0000:0A:00.0", "0000:0a:00.0"));
  assert(!cuda_pci_bdf_matches("0000:01:00.0", "0000:02:00.0"));

  // Mock 2-GPU dual-RTX-3080 system: dev 10 @ 0000:01:00.0, dev 20 @ 0000:02:00.0.
  const std::vector<std::pair<CUdevice, std::string>> gpus = {
      {10, "0000:01:00.0"},
      {20, "0000:02:00.0"},
  };
  auto get_dev = [&](int ord, CUdevice& d) -> bool {
    if (ord < 0 || ord >= static_cast<int>(gpus.size())) return false;
    d = gpus[static_cast<size_t>(ord)].first;
    return true;
  };
  auto get_bdf = [&](CUdevice d, std::string& b) -> bool {
    for (const auto& g : gpus) {
      if (g.first == d) { b = g.second; return true; }
    }
    return false;
  };
  auto get_by_bdf_ok = [&](const std::string& canon, CUdevice& d) -> bool {
    for (const auto& g : gpus) {
      if (cuda_pci_bdf_matches(g.second, canon)) { d = g.first; return true; }
    }
    return false;
  };
  auto get_by_bdf_unavail = [&](const std::string&, CUdevice&) -> bool { return false; };

  CUdevice dev = 0;
  int ord = -1;
  std::string bdf;

  // 1. Numeric ordinals "0" and "1".
  assert(select_cuda_device_by_spec(2, 0, "0", get_by_bdf_ok, get_dev, get_bdf, dev, ord, bdf, err));
  assert(dev == 10 && ord == 0 && bdf == "0000:01:00.0");
  assert(select_cuda_device_by_spec(2, 0, "1", get_by_bdf_ok, get_dev, get_bdf, dev, ord, bdf, err));
  assert(dev == 20 && ord == 1 && bdf == "0000:02:00.0");
  // Out-of-range ordinal in PP spec MUST fail loudly (never silently clamp to GPU 0!).
  assert(!select_cuda_device_by_spec(2, 0, "2", get_by_bdf_ok, get_dev, get_bdf, dev, ord, bdf, err));
  assert(err.find("out of range") != std::string::npos);

  // 2. PCIe BDF selection via cuDeviceGetByPCIBusId (full + shorthand).
  assert(select_cuda_device_by_spec(2, 0, "02:00.0", get_by_bdf_ok, get_dev, get_bdf, dev, ord, bdf, err));
  assert(dev == 20 && ord == 1 && bdf == "0000:02:00.0");
  assert(select_cuda_device_by_spec(2, 0, "0000:01:00.0", get_by_bdf_ok, get_dev, get_bdf, dev, ord, bdf, err));
  assert(dev == 10 && ord == 0 && bdf == "0000:01:00.0");

  // 3. PCIe BDF fallback scan via cuDeviceGetPCIBusId when cuDeviceGetByPCIBusId is absent/fails.
  assert(select_cuda_device_by_spec(2, 0, "02:00.0", get_by_bdf_unavail, get_dev, get_bdf, dev, ord, bdf, err));
  assert(dev == 20 && ord == 1 && bdf == "0000:02:00.0");

  // 4. Unknown BDF fails loudly.
  assert(!select_cuda_device_by_spec(2, 0, "09:00.0", get_by_bdf_ok, get_dev, get_bdf, dev, ord, bdf, err));
  assert(err.find("not found") != std::string::npos);

  // 5. Empty device_spec preserves legacy single-GPU fallback_ordinal clamping.
  assert(select_cuda_device_by_spec(2, 5, "", get_by_bdf_ok, get_dev, get_bdf, dev, ord, bdf, err));
  assert(dev == 10 && ord == 0 && bdf == "0000:01:00.0");

  std::printf("[PASS] Catalyst-CUDA ordinal & PCIe BDF device selection tests\n");
}

}  // namespace

int main() {
  test_cubin_abi_preflight();
  test_pinned_quota_demotion_and_stepdown();
  test_all_bounce_pipelines();
  test_cuda_device_spec_selection();
  std::printf("[ALL PASS] Catalyst-CUDA WSL2 + PP device selection tests passed!\n");
  return 0;
}
