// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// Pure-POSIX multi-process pipeline-parallel (PP) IPC transport over /dev/shm.
// Isolates each GPU stage in its own OS process (with ZE_AFFINITY_MASK set before
// driver init on Catalyst-ZE, or clean post-exec CUDA context creation on Catalyst-CUDA)
// so the coordinator never loads libze/libcuda and sibling stages cannot trigger
// cross-device driver probing or teardown hangs on a faulted GPU.
// Note: Uses POSIX shm_open/mmap/fork/execv (/proc/self/exe on Linux & WSL2);
// native Win32 IPC is not supported.

#pragma once

#include "kps/keel/muse_pp_plan.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dirent.h>
#include <fcntl.h>
#include <limits>
#include <mutex>
#include <span>
#include <string>
#include <string_view>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <thread>
#include <unistd.h>
#include <vector>

#if defined(__linux__)
#include <linux/futex.h>
#include <sys/prctl.h>
#include <sys/syscall.h>
#endif

namespace kps::keel::muse_pp {

inline constexpr uint32_t kPpIpcMagic = 0x414E5050u;  // "ANPP"
inline constexpr uint32_t kPpIpcVersion = 2u;
inline constexpr int32_t kMaxPpDFlashTaps = 16;
inline constexpr int32_t kMaxPpSparseStride = 2048;
inline constexpr uint32_t kPpDefaultRpcTimeoutMs = 180000u;
inline constexpr uint32_t kPpShutdownGraceMs = 2000u;

enum class PpIpcOpcode : uint32_t {
  Shutdown = 0,
  LoadModel = 1,
  LoadDFlash2 = 2,
  ConfigureTaps = 3,
  RunForward = 4,
  CommitDFlash2Taps = 5,
  DFlash2Draft = 6,
  CommitDFlash2Step = 7,
  ReadEmbed = 8,
  ResetSlot = 9,
  RewindSlot = 10,
  ReserveSlotKv = 11,
  CompactTreeKv = 12,
  CommitLinearVerify = 13,
  DFlash2TreeDraft = 14,
  KvTreeCompact64 = 15,
  CloneSlot = 16,
  SavePrefixSnapshot = 17,
  EvictPrefixSnapshot = 18,
  LoadVision = 19,
  EncodeVision = 20,
  SetVisScatter = 21,
  KernelProfile = 22,  // int_arg0: 0 = forget what was timed, 1 = print it under path_arg
  SaveTurnMark = 23,     // slot_id, int_arg0 words read, int_arg1 / int_arg2 where the short windows' / the drafter's rows begin (-1: none), flags 1: in host memory
  PutBackTurnMark = 24,  // slot_id, int_arg0 words to keep, int_arg1 the words the mark must be of
  DropTurnMark = 25,
  LayPagesBeside = 26,   // slot_id against int_arg0, both of the same words: how far their rows stand apart, in audit_*
  HashPage = 27,         // slot_id: one number over every row its page shows, in audit_hash
  LoadBiweaveVision = 28,
  EncodeBiweaveVision = 29,
};

inline constexpr uint32_t kPpVisionMagic = 0x414E5653u;         // "ANVS"
inline constexpr uint32_t kPpBiweaveVisionMagic = 0x414E4257u;  // "ANBW"

struct PpVisionIpcHeader {
  uint32_t magic = 0;
  uint32_t n_images = 0;
  uint32_t total_merged = 0;
  uint32_t text_dim = 0;
  uint32_t embeds_off = 0;
  uint32_t reserved0 = 0;
  double encode_ms = 0.0;
};

struct PpVisionImageDesc {
  int32_t grid_h = 0;
  int32_t grid_w = 0;
  int32_t num_patches = 0;
  int32_t num_merged_tokens = 0;
  uint64_t content_hash = 0;
  uint64_t pixel_off = 0;
  uint64_t pixel_count = 0;
};

namespace pp_biweave_vis_flag {
inline constexpr uint32_t kSingleImageFastPath = 1u << 0;
inline constexpr uint32_t kOddTailDuplicated = 1u << 1;
}  // namespace pp_biweave_vis_flag

struct PpBiweaveVisionIpcHeader {
  uint32_t magic = 0;
  uint32_t n_clips = 0;
  uint32_t total_merged = 0;
  uint32_t text_dim = 0;
  uint64_t embeds_off = 0;
  double encode_ms = 0.0;
};

struct PpBiweaveVisionClipDesc {
  int32_t grid_t = 0;
  int32_t grid_h = 0;
  int32_t grid_w = 0;
  int32_t merged_h = 0;
  int32_t merged_w = 0;
  int32_t num_patches = 0;
  int32_t num_merged_tokens = 0;
  int32_t source_frames = 0;
  uint32_t flags = 0;
  uint32_t reserved0 = 0;
  uint64_t content_hash = 0;
  uint64_t patch_off = 0;
  uint64_t patch_count = 0;
};

namespace pp_flag {
inline constexpr uint32_t kDiscardTaps = 1u << 0;
inline constexpr uint32_t kCommitDfTaps = 1u << 1;
inline constexpr uint32_t kWantLogits = 1u << 2;
inline constexpr uint32_t kWantSparse = 1u << 3;
inline constexpr uint32_t kResumeSampled = 1u << 4;
inline constexpr uint32_t kExactLmHead = 1u << 5;
inline constexpr uint32_t kHasTreePlan = 1u << 6;
inline constexpr uint32_t kWantTaps = 1u << 7;
inline constexpr uint32_t kPrepopulatedTreeMeta = 1u << 8;
inline constexpr uint32_t kPriorHasTaps = 1u << 9;
inline constexpr uint32_t kHasBatchRowPos = 1u << 10;
inline constexpr uint32_t kSaveCohortMeta = 1u << 11;
inline constexpr uint32_t kPiggybackReadEmbed = 1u << 12;
inline constexpr uint32_t kAsyncPpPrefillIn = 1u << 13;
inline constexpr uint32_t kAsyncPpPrefillOut = 1u << 14;
inline constexpr uint32_t kChainedStep = 1u << 15;  // tree step posted to every stage at once (see PpChain)
}  // namespace pp_flag

// Buffers between two cards: 0 and 1 for whatever goes in one fixed order, 2 and 3 for the read pieces that a ring lets
// its trees overtake. Pages nobody writes to cost no memory.
inline constexpr int32_t kPpEdgeBufs = 4;
inline constexpr int32_t kMaxPpTreeStreams = 32;
inline constexpr const char* kPpOwnCardEnv = "ANNUL_PP_OWN_CARD";  // set by the spawner in a worker that sees one card
inline constexpr int32_t kMaxPpTreeNodes = muse_tree::kMuseMaxTreeNodes;
// kMaxPpTreeCohorts (= 16) is defined canonically in muse_pp_plan.hpp.

struct PpTreeBatchReqWire {
  int32_t slot_id = 0;
  int32_t anchor_tok = 0;
  int32_t max_nodes = 0;
  int32_t max_accept = 0;
  uint64_t gumbel_seed = 0;
  int32_t seed_spine_len = 0;
  int32_t seed_spine_toks[muse_tree::kMuseMaxDFlashDraftSteps]{};
};

struct PpTreeCompactPayload {
  int32_t n_streams = 0;
  int32_t per_stream_rows = 0;
  int32_t slot_ids[kMaxPpTreeStreams]{};
  int32_t base_pos[kMaxPpTreeStreams]{};
  int32_t keeps[kMaxPpTreeStreams]{};
  int32_t paths[kMaxPpTreeStreams][kMaxPpTreeNodes]{};
};

[[nodiscard]] inline constexpr size_t pp_align_up(size_t v, size_t a) noexcept {
  return (v + (a - 1u)) & ~(a - 1u);
}

inline void pp_cpu_relax() noexcept {
#if defined(__x86_64__) || defined(_M_X64)
  __builtin_ia32_pause();
#elif defined(__aarch64__)
  asm volatile("yield" ::: "memory");
#endif
}

inline void pp_futex_wake_one(std::atomic<uint32_t>* addr) noexcept {
#if defined(__linux__)
  ::syscall(SYS_futex, reinterpret_cast<uint32_t*>(addr), FUTEX_WAKE, 1, nullptr, nullptr, 0);
#else
  (void)addr;
#endif
}

inline void pp_futex_wake_all(std::atomic<uint32_t>* addr) noexcept {
#if defined(__linux__)
  ::syscall(SYS_futex, reinterpret_cast<uint32_t*>(addr), FUTEX_WAKE, INT32_MAX, nullptr, nullptr, 0);
#else
  (void)addr;
#endif
}

inline void pp_futex_wait_ne(
    std::atomic<uint32_t>* addr, uint32_t expected, int32_t timeout_ms) noexcept {
#if defined(__linux__)
  struct timespec ts{};
  ts.tv_sec = timeout_ms / 1000;
  ts.tv_nsec = static_cast<long>(timeout_ms % 1000) * 1000000L;
  ::syscall(SYS_futex, reinterpret_cast<uint32_t*>(addr), FUTEX_WAIT, expected, &ts, nullptr, 0);
#else
  (void)addr;
  (void)expected;
  const int32_t us = std::clamp<int32_t>(timeout_ms * 1000, 20, 200);
  struct timespec ts{0, static_cast<long>(us) * 1000L};
  ::nanosleep(&ts, nullptr);
#endif
}

inline void pp_copy_cstr(char* dst, size_t dst_cap, std::string_view src) noexcept {
  if (!dst || dst_cap == 0u) return;
  const size_t n = std::min(src.size(), dst_cap - 1u);
  if (n > 0u) std::memcpy(dst, src.data(), n);
  dst[n] = '\0';
}

enum class PpSpawnBackend : uint8_t {
  CatalystZe = 0,
  CatalystCuda = 1,
};

// Enumerates Intel DRM render nodes in ascending PCI BDF order (matching
// ZE_ENABLE_PCI_ID_DEVICE_ORDER=1) without initializing libze in the coordinator.
inline bool resolve_pci_bdf_to_ze_ordinal(
    std::string_view req_bdf, int32_t& out_ordinal, std::string& err) {
  out_ordinal = -1;
#if defined(__linux__)
  struct Node {
    uint32_t key[4];
    std::string bdf;
  };
  std::vector<Node> nodes;
  DIR* dir = ::opendir("/sys/class/drm");
  if (!dir) {
    err = "PP IPC: failed to open /sys/class/drm";
    return false;
  }
  while (struct dirent* ent = ::readdir(dir)) {
    const std::string_view name(ent->d_name);
    if (!name.starts_with("renderD")) continue;
    const std::string base = "/sys/class/drm/" + std::string(name);
    const std::string vendor_path = base + "/device/vendor";
    FILE* vf = std::fopen(vendor_path.c_str(), "r");
    if (!vf) continue;
    char vbuf[32]{};
    const bool got_v = (std::fgets(vbuf, sizeof(vbuf), vf) != nullptr);
    std::fclose(vf);
    if (!got_v) continue;
    const unsigned long vendor = std::strtoul(vbuf, nullptr, 16);
    if (vendor != 0x8086ul) continue;
    // Skip dropped/wedged PCI functions whose config header reads all-ones (0xFFFF).
    const std::string cfg_path = base + "/device/config";
    if (FILE* cf = std::fopen(cfg_path.c_str(), "rb")) {
      uint8_t id[2]{};
      const size_t nr = std::fread(id, 1, 2, cf);
      std::fclose(cf);
      if (nr == 2u && id[0] == 0xFFu && id[1] == 0xFFu) continue;
    }
    char linkbuf[512]{};
    const std::string dev_link = base + "/device";
    const ssize_t n = ::readlink(dev_link.c_str(), linkbuf, sizeof(linkbuf) - 1u);
    if (n <= 0) continue;
    linkbuf[n] = '\0';
    std::string_view target(linkbuf, static_cast<size_t>(n));
    const size_t slash = target.rfind('/');
    const std::string_view bdf = (slash == std::string_view::npos) ? target : target.substr(slash + 1u);
    Node nd{};
    if (!parse_pci_bdf_tuple(bdf, nd.key)) continue;
    nd.bdf = std::string(bdf);
    bool dup = false;
    for (const auto& ex : nodes) {
      if (std::memcmp(ex.key, nd.key, sizeof(nd.key)) == 0) {
        dup = true;
        break;
      }
    }
    if (!dup) nodes.push_back(std::move(nd));
  }
  ::closedir(dir);
  std::sort(nodes.begin(), nodes.end(), [](const Node& a, const Node& b) {
    return std::lexicographical_compare(a.key, a.key + 4, b.key, b.key + 4);
  });
  for (size_t i = 0u; i < nodes.size(); ++i) {
    if (pp_bdf_equal(nodes[i].bdf, req_bdf)) {
      out_ordinal = static_cast<int32_t>(i);
      return true;
    }
  }
  err = "PP IPC: PCI BDF '" + std::string(req_bdf) + "' not found among " +
        std::to_string(nodes.size()) + " Intel render nodes";
  return false;
#else
  (void)req_bdf;
  err = "PP IPC: PCI BDF ordinal discovery requires Linux sysfs";
  return false;
#endif
}

struct PpWorkerMeta {
  uint64_t weight_bytes = 0;
  uint64_t kv_pool_limit_bytes = 0;
  uint64_t kv_fixed_per_slot_bytes = 0;
  uint64_t full_kv_per_tok_bytes = 0;
  uint64_t kv_reserved_bytes = 0;
  uint64_t kv_full_resident_bytes = 0;
  uint64_t kv_swa_resident_bytes = 0;
  uint64_t kv_dflash_resident_bytes = 0;
  uint64_t kv_pool_used_bytes = 0;
  uint64_t kv_resident_bytes = 0;
  uint64_t sl_bytes = 0;
  int32_t gpu_layers_resident = 0;
  int32_t sl_ready = 0;
  int32_t sl_k2 = 0;
  int32_t logit_cap = 0;
  int32_t sl_max_out_rows = 0;
  int32_t last_lm_head_fell_back = 0;
  int32_t dflash2_loaded = 0;
  int32_t dflash2_gpu_tree_ready = 0;
  int32_t slot_df_synced = 0;
  int32_t slot_df_ctx_pos = 0;
  int32_t slot_df_from = 0;
  int32_t slot_df_pad = 0;
  uint64_t df_synced_mask[2]{};
  int32_t max_batch = 0;
  int32_t df_dim = 0;
  int32_t df_intermediate_size = 0;
  int32_t df_n_layers = 0;
  int32_t df_n_heads = 0;
  int32_t df_n_kv_heads = 0;
  int32_t df_head_dim = 0;
  int32_t df_vocab_size = 0;
  int32_t df_sliding_window = 0;
  int32_t df_block_size = 0;
  int32_t df_mask_token_id = 0;
  int32_t df_swa_ring_cap = 0;
  int32_t df_num_taps = 0;
  int32_t df_need_f32_taps = 0;
  int32_t df_kv_tq4 = 0;
  int32_t df_has_fitq2 = 0;
  int32_t vis_loaded = 0;
  int32_t vis_max_image_tokens = 0;
  int32_t vis_offload_host = 0;
  int32_t biweave_vis_loaded = 0;
  int32_t biweave_vis_gpu_ready = 0;
  int32_t q8_tiled = 0;  // this stage holds its Q8 layer weights in tiles
  int32_t wide_lookback = 0;  // this stage scans the full-attention walk with the wide kernels
  int32_t cuda_fp32_mma_unlocked = 0;
  float cuda_fp32_mma_tflops = 0.0f;
  uint64_t vis_weights_bytes = 0;
  uint64_t vis_host_weights_bytes = 0;
  uint64_t device_vram_bytes = 0;
  int32_t loop_active = 0;
  int32_t loop_start = 0;
  int32_t loop_end = 0;
  int32_t loop_passes = 1;
  int32_t loop_min_passes = 1;
  float loop_exit_eps = 0.0f;
  uint64_t loop_exit_counts[16]{};
  int32_t df_tap_layers[kMaxPpDFlashTaps]{};
  double draft_ms = 0.0;
  double tree_draft_ms = 0.0;
  double tree_verify_ms = 0.0;
  double prof_h2d_ms = 0.0;
  double prof_gpu_ms = 0.0;
  double prof_d2h_ms = 0.0;
  double prof_sub0_ms = 0.0;
  double prof_sub1_ms = 0.0;
  float audit_own = 0.0f, audit_stranger = 9.0f;
  int32_t audit_layer = -1, audit_place = -1;
  int64_t audit_rows = 0;
  float audit_place_own = 0.0f, audit_place_stranger = 9.0f;
  int32_t audit_place_at = -1;
  uint64_t audit_hash = 0;
  char audit_part[16] = {};
  double prof_wait_ms = 0.0;  // chained step: time spent waiting for the previous stage's rows
  double prof_tap_ms = 0.0;   // drafter taps out, after the next stage was released
  double prof_op_ms = 0.0;    // whole command
  int32_t tree_n_streams = 0;
  int32_t tree_per_stream_rows = 0;
  int32_t tree_total_rows = 0;
  int32_t tree_max_seq = 0;
  int32_t tree_n_splits = 1;
  uint32_t n_out_argmax = 0;
  uint32_t n_out_logits = 0;
  uint32_t sparse_n_rows = 0;
  uint32_t sparse_stride = 0;
  uint32_t n_verify_block = 0;
};

struct alignas(64) PpShmHeader {
  uint32_t magic = 0;
  uint32_t version = 0;
  int32_t coord_pid = 0;
  int32_t n_stages = 0;
  int32_t dim = 0;
  int32_t max_batch = 0;
  int32_t max_logit_rows = 0;
  int32_t vocab_size = 0;
  int32_t max_slots = 0;
  int32_t reserved0 = 0;
  size_t h_edge_bytes = 0;
  size_t worker_base_off = 0;
  size_t worker_offs[32]{};
  size_t edge_base_off = 0;
  size_t edge_slot_stride = 0;
  size_t total_bytes = 0;
  char tap_shm_name[128]{};
  uint32_t tap_total_taps = 0;
  uint32_t tap_need_f32 = 0;
  uint32_t tap_max_rows = 0;
  uint32_t tap_reserved = 0;
  size_t tap_f16_bytes = 0;
  size_t tap_f32_bytes = 0;
  size_t tap_edge_slot_stride = 0;
  std::atomic<uint32_t> edge_seq_gen{0};
  std::atomic<uint32_t> edge_cancel_from_seq{UINT32_MAX};
  std::atomic<uint32_t> edge_ready_seq[32][kPpEdgeBufs]{};
  std::atomic<uint32_t> edge_rows_ready[32][kPpEdgeBufs]{};  // rows of the current chained step present on the edge
  std::atomic<uint32_t> tap_ready_seq[32][kPpEdgeBufs]{};    // last chained step whose taps stage s has delivered
};

// A chained tree step is posted to every stage at once. Stage s starts on rows from stage s-1 as they
// land, instead of after a coordinator round trip, and drafter taps go straight to the last edge after
// the next stage has been released. One step is in flight per edge buffer. Any failure cancels the
// chain, so no stage is left waiting for rows that will never come.
struct PpChain {
  static void publish_rows(PpShmHeader& h, int32_t edge, int buf, uint32_t seq, uint32_t rows) noexcept {
    // Rows first: a reader that sees `seq` must never see the previous step's row count.
    h.edge_rows_ready[edge][buf].store(rows, std::memory_order_release);
    if (h.edge_ready_seq[edge][buf].load(std::memory_order_relaxed) != seq) {
      h.edge_ready_seq[edge][buf].store(seq, std::memory_order_release);
      pp_futex_wake_all(&h.edge_ready_seq[edge][buf]);
    } else {
      pp_futex_wake_all(&h.edge_rows_ready[edge][buf]);
    }
  }

  static void publish_taps(PpShmHeader& h, int32_t stage, int buf, uint32_t seq) noexcept {
    h.tap_ready_seq[stage][buf].store(seq, std::memory_order_release);
    pp_futex_wake_all(&h.tap_ready_seq[stage][buf]);
  }

  // Returns true once `need_rows` rows of step `seq` are on the edge, false if canceled or orphaned.
  template <class AliveFn>
  [[nodiscard]] static bool wait_rows(
      PpShmHeader& h, int32_t edge, int buf, uint32_t seq, uint32_t need_rows, AliveFn&& alive) noexcept {
    return wait_until(h, h.edge_ready_seq[edge][buf], seq, alive, [seq](uint32_t v) { return v == seq; }) &&
           wait_until(h, h.edge_rows_ready[edge][buf], seq, alive,
                      [need_rows](uint32_t v) { return v >= need_rows; });
  }

  // Waits for the taps of step `seq` from every stage in `stage_mask`.
  template <class AliveFn>
  [[nodiscard]] static bool wait_taps(
      PpShmHeader& h, uint32_t stage_mask, int buf, uint32_t seq, AliveFn&& alive) noexcept {
    for (int32_t s = 0; s < 32; ++s) {
      if (((stage_mask >> static_cast<uint32_t>(s)) & 1u) != 0u &&
          !wait_until(h, h.tap_ready_seq[s][buf], seq, alive, [seq](uint32_t v) { return v == seq; })) {
        return false;
      }
    }
    return true;
  }

  static void cancel(PpShmHeader& h) noexcept {
    h.edge_cancel_from_seq.store(0u, std::memory_order_release);
    for (int32_t e = 0; e < h.n_stages && e < 32; ++e) {
      for (int b = 0; b < kPpEdgeBufs; ++b) {
        pp_futex_wake_all(&h.edge_ready_seq[e][b]);
        pp_futex_wake_all(&h.edge_rows_ready[e][b]);
        pp_futex_wake_all(&h.tap_ready_seq[e][b]);
      }
    }
  }

  [[nodiscard]] static uint32_t begin(PpShmHeader& h) noexcept {
    h.edge_cancel_from_seq.store(UINT32_MAX, std::memory_order_release);
    return h.edge_seq_gen.fetch_add(1u, std::memory_order_relaxed) + 1u;
  }

 private:
  template <class AliveFn, class DoneFn>
  [[nodiscard]] static bool wait_until(
      PpShmHeader& h, std::atomic<uint32_t>& a, uint32_t seq, AliveFn&& alive, DoneFn&& done) noexcept {
    for (int spin = 0; spin < 512; ++spin) {
      if (done(a.load(std::memory_order_acquire))) return true;
      pp_cpu_relax();
    }
    while (true) {
      const uint32_t cur = a.load(std::memory_order_acquire);
      if (done(cur)) return true;
      if (h.edge_cancel_from_seq.load(std::memory_order_acquire) <= seq || !alive()) return false;
      pp_futex_wait_ne(&a, cur, 20);
    }
  }
};

struct alignas(64) PpWorkerControl {
  std::atomic<uint32_t> cmd_seq{0};
  std::atomic<uint32_t> ack_seq{0};
  std::atomic<uint32_t> ready{0};  // 0=starting, 1=ready, 2=failed
  std::atomic<int32_t> worker_pid{0};
  int32_t layer_start = 0;
  int32_t layer_end = 0;
  int32_t has_embed = 0;
  int32_t has_lm_head = 0;
  char pci_bdf[32]{};
  uint32_t opcode = 0;
  uint32_t flags = 0;
  uint32_t taps_mode = 0;
  uint32_t mode = 0;
  int32_t ok = 0;
  int32_t slot_id = -1;
  int32_t int_arg0 = 0;
  int32_t int_arg1 = 0;
  int32_t int_arg2 = 0;
  uint64_t u64_arg0 = 0u;
  uint32_t n_tokens = 0;
  uint32_t n_batch_slots = 0;
  uint32_t n_accepted = 0;
  uint32_t n_tap_layers = 0;
  int32_t tap_layers[kMaxPpDFlashTaps]{};
  int32_t tap_global_indices[kMaxPpDFlashTaps]{};
  uint32_t total_taps = 0;
  uint32_t need_f32_taps = 0;
  uint32_t n_draft_emb_rows = 0;
  uint32_t n_tree_reqs = 0;
  int32_t tree_cohort_idx = 0;
  int32_t tree_cohort_pad = 0;
  uint32_t in_edge_seq = 0;
  uint32_t out_edge_seq = 0;
  uint32_t prefetch_in_edge_seq = 0;
  uint32_t prefetch_in_rows = 0;
  uint32_t prefetch_in_buf = 0;
  uint32_t hop_rows = 0;         // chained step: rows per hidden-state piece
  uint32_t tap_stage_mask = 0;   // chained step: stages whose taps the last stage must wait for
  char path_arg[512]{};
  char path_arg2[512]{};
  char err_msg[512]{};
  PpWorkerMeta meta{};

  size_t tokens_off = 0;
  size_t batch_slots_off = 0;
  size_t batch_row_pos_off = 0;
  size_t accepted_path_off = 0;
  size_t tree_plan_off = 0;
  size_t argmax_off = 0;
  size_t embed_f32_off = 0;
  size_t embed_f32_cap_bytes = 0;
  size_t logits_off = 0;
  size_t logits_cap_bytes = 0;
  size_t sparse_ids_off = 0;
  size_t sparse_logits_off = 0;
  size_t sparse_counts_off = 0;
  size_t draft_emb_off = 0;
  size_t draft_emb_cap_bytes = 0;
  size_t verify_block_off = 0;
  size_t tree_meta_off = 0;
  size_t tree_meta_bytes = 0;
  size_t tree_reqs_off = 0;
  size_t tree_sampling_off = 0;
  size_t tree_sampling_bytes = 0;
  size_t tree_summaries_off = 0;
  size_t tree_summaries_bytes = 0;
  size_t tree_compact_off = 0;
  size_t slice_bytes = 0;
};

class PpShmRegion {
 public:
  PpShmRegion() = default;
  ~PpShmRegion() { close(); }
  PpShmRegion(const PpShmRegion&) = delete;
  PpShmRegion& operator=(const PpShmRegion&) = delete;

  bool create(const std::string& name, size_t bytes, std::string& err) {
    close();
    if (name.empty() || bytes == 0u) {
      err = "PP IPC: invalid shm create arguments";
      return false;
    }
    ::shm_unlink(name.c_str());
    const int fd = ::shm_open(name.c_str(), O_CREAT | O_EXCL | O_RDWR, 0600);
    if (fd < 0) {
      err = "PP IPC: shm_open(create " + name + ") failed: " + std::strerror(errno);
      return false;
    }
    if (::ftruncate(fd, static_cast<off_t>(bytes)) != 0) {
      err = "PP IPC: ftruncate(" + name + ") failed: " + std::strerror(errno);
      ::close(fd);
      ::shm_unlink(name.c_str());
      return false;
    }
    void* p = ::mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    ::close(fd);
    if (p == MAP_FAILED) {
      err = "PP IPC: mmap(" + name + ") failed: " + std::strerror(errno);
      ::shm_unlink(name.c_str());
      return false;
    }
    name_ = name;
    ptr_ = static_cast<uint8_t*>(p);
    bytes_ = bytes;
    owner_ = true;
    return true;
  }

  bool open_existing(const std::string& name, std::string& err) {
    close();
    const int fd = ::shm_open(name.c_str(), O_RDWR, 0);
    if (fd < 0) {
      err = "PP IPC: shm_open(open " + name + ") failed: " + std::strerror(errno);
      return false;
    }
    struct stat st{};
    if (::fstat(fd, &st) != 0 || st.st_size <= 0) {
      err = "PP IPC: fstat(" + name + ") failed: " + std::strerror(errno);
      ::close(fd);
      return false;
    }
    const size_t bytes = static_cast<size_t>(st.st_size);
    void* p = ::mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    ::close(fd);
    if (p == MAP_FAILED) {
      err = "PP IPC: mmap(" + name + ") failed: " + std::strerror(errno);
      return false;
    }
    name_ = name;
    ptr_ = static_cast<uint8_t*>(p);
    bytes_ = bytes;
    owner_ = false;
    return true;
  }

  // Once everyone has it open the name is not needed: the memory then goes with its last user, however he ends.
  void drop_name() noexcept {
    if (owner_ && !name_.empty()) ::shm_unlink(name_.c_str());
    owner_ = false;
  }

  void close() noexcept {
    if (ptr_ && bytes_ > 0u) ::munmap(ptr_, bytes_);
    if (owner_ && !name_.empty()) ::shm_unlink(name_.c_str());
    ptr_ = nullptr;
    bytes_ = 0u;
    owner_ = false;
    name_.clear();
  }

  [[nodiscard]] bool valid() const noexcept { return ptr_ != nullptr; }
  [[nodiscard]] uint8_t* data() const noexcept { return ptr_; }
  [[nodiscard]] size_t size() const noexcept { return bytes_; }
  [[nodiscard]] const std::string& name() const noexcept { return name_; }

 private:
  std::string name_;
  uint8_t* ptr_ = nullptr;
  size_t bytes_ = 0u;
  bool owner_ = false;
};

[[nodiscard]] inline uint8_t* pp_edge_h_ptr(
    uint8_t* base, const PpShmHeader& hdr, int32_t edge_idx, int32_t buf_idx) noexcept {
  const size_t off = hdr.edge_base_off +
                     static_cast<size_t>(edge_idx * kPpEdgeBufs + buf_idx) * hdr.edge_slot_stride;
  return base + off;
}

[[nodiscard]] inline uint8_t* pp_edge_tap16_ptr(
    uint8_t* tap_base, const PpShmHeader& hdr, int32_t edge_idx, int32_t buf_idx) noexcept {
  if (!tap_base || hdr.tap_f16_bytes == 0u) return nullptr;
  const size_t off = static_cast<size_t>(edge_idx * kPpEdgeBufs + buf_idx) * hdr.tap_edge_slot_stride;
  return tap_base + off;
}

[[nodiscard]] inline uint8_t* pp_edge_tap32_ptr(
    uint8_t* tap_base, const PpShmHeader& hdr, int32_t edge_idx, int32_t buf_idx) noexcept {
  if (!tap_base || hdr.tap_f32_bytes == 0u) return nullptr;
  const size_t off = static_cast<size_t>(edge_idx * kPpEdgeBufs + buf_idx) * hdr.tap_edge_slot_stride +
                     pp_align_up(hdr.tap_f16_bytes, 4096u);
  return tap_base + off;
}

[[nodiscard]] inline PpWorkerControl* pp_worker_ctrl(
    uint8_t* base, const PpShmHeader& hdr, int32_t si) noexcept {
  return reinterpret_cast<PpWorkerControl*>(base + hdr.worker_offs[si]);
}

[[nodiscard]] inline std::string pp_describe_wait_status(int status) {
  if (WIFEXITED(status)) return "exit code " + std::to_string(WEXITSTATUS(status));
  if (WIFSIGNALED(status)) return "signal " + std::to_string(WTERMSIG(status));
  return "status " + std::to_string(status);
}

class PpIpcCoordinator {
 public:
  PpIpcCoordinator() = default;
  ~PpIpcCoordinator() { shutdown(); }
  PpIpcCoordinator(const PpIpcCoordinator&) = delete;
  PpIpcCoordinator& operator=(const PpIpcCoordinator&) = delete;

  // Initializes the shared-memory layout before spawning workers.
  bool init_shm(
      const std::vector<MusePpStageSpec>& specs,
      int32_t dim,
      int32_t max_batch,
      int32_t max_logit_rows,
      int32_t vocab_size,
      int32_t max_slots,
      size_t tree_plan_bytes,
      int32_t max_draft_rows,
      std::string& err,
      size_t tree_meta_bytes = 0u,
      size_t tree_sampling_bytes = 0u,
      size_t tree_summary_bytes = 0u) {
    shutdown();
    const int32_t n_stages = static_cast<int32_t>(specs.size());
    if (n_stages < 2 || n_stages > 32 || dim <= 0 || max_batch <= 0 || vocab_size <= 0) {
      err = "PP IPC: invalid geometry";
      return false;
    }
    static std::atomic<uint32_t> s_nonce{0};
    const uint32_t nonce = s_nonce.fetch_add(1u, std::memory_order_relaxed);
    const std::string shm_name = "/annul_pp_" + std::to_string(static_cast<long>(::getpid())) +
                                 "_" + std::to_string(nonce);

    const int32_t eff_logit_rows = std::max<int32_t>(64, max_logit_rows);
    const int32_t eff_draft_rows = std::max<int32_t>(std::max<int32_t>(64, kMaxPpTreeStreams + 1), max_draft_rows);
    size_t cursor = pp_align_up(sizeof(PpShmHeader), 4096u);
    PpShmHeader hdr{};
    hdr.magic = kPpIpcMagic;
    hdr.version = kPpIpcVersion;
    hdr.coord_pid = static_cast<int32_t>(::getpid());
    hdr.n_stages = n_stages;
    hdr.dim = dim;
    hdr.max_batch = max_batch;
    hdr.max_logit_rows = eff_logit_rows;
    hdr.vocab_size = vocab_size;
    hdr.max_slots = max_slots;
    hdr.h_edge_bytes = static_cast<size_t>(max_batch) * static_cast<size_t>(dim) * sizeof(float);
    hdr.worker_base_off = cursor;

    struct SlicePlan {
      PpWorkerControl proto{};
    };
    std::vector<SlicePlan> plans(static_cast<size_t>(n_stages));
    for (int32_t si = 0; si < n_stages; ++si) {
      auto& c = plans[static_cast<size_t>(si)].proto;
      const auto& sp = specs[static_cast<size_t>(si)];
      c.layer_start = sp.layer_start;
      c.layer_end = sp.layer_end;
      c.has_embed = sp.has_embed ? 1 : 0;
      c.has_lm_head = sp.has_lm_head ? 1 : 0;
      pp_copy_cstr(c.pci_bdf, sizeof(c.pci_bdf), sp.pci_bdf);

      size_t off = pp_align_up(sizeof(PpWorkerControl), 64u);
      auto carve = [&](size_t bytes, size_t& out_off) {
        out_off = off;
        if (bytes > 0u) off = pp_align_up(off + bytes, 64u);
      };
      carve(static_cast<size_t>(max_batch) * sizeof(int32_t), c.tokens_off);
      carve(static_cast<size_t>(std::max(max_batch, max_slots)) * sizeof(int32_t), c.batch_slots_off);
      carve(static_cast<size_t>(max_batch) * sizeof(int32_t), c.batch_row_pos_off);
      carve(static_cast<size_t>(max_batch) * sizeof(int32_t), c.accepted_path_off);
      carve(tree_plan_bytes, c.tree_plan_off);
      c.tree_meta_bytes = tree_meta_bytes;
      carve(tree_meta_bytes, c.tree_meta_off);
      carve(sizeof(PpTreeCompactPayload), c.tree_compact_off);
      if (sp.has_lm_head) {
        carve(static_cast<size_t>(max_batch) * sizeof(int32_t), c.argmax_off);
        c.logits_cap_bytes =
            static_cast<size_t>(eff_logit_rows) * static_cast<size_t>(vocab_size) * sizeof(float);
        carve(c.logits_cap_bytes, c.logits_off);
        const size_t sp_elems =
            static_cast<size_t>(eff_logit_rows) * static_cast<size_t>(kMaxPpSparseStride);
        carve(sp_elems * sizeof(int32_t), c.sparse_ids_off);
        carve(sp_elems * sizeof(float), c.sparse_logits_off);
        carve(static_cast<size_t>(eff_logit_rows) * sizeof(int32_t), c.sparse_counts_off);
        c.draft_emb_cap_bytes =
            static_cast<size_t>(eff_draft_rows) * static_cast<size_t>(dim) * sizeof(float);
        carve(c.draft_emb_cap_bytes, c.draft_emb_off);
        carve(static_cast<size_t>(eff_draft_rows) * sizeof(int32_t), c.verify_block_off);
        carve(static_cast<size_t>(kMaxPpTreeStreams) * sizeof(PpTreeBatchReqWire), c.tree_reqs_off);
        c.tree_sampling_bytes = tree_sampling_bytes;
        carve(tree_sampling_bytes, c.tree_sampling_off);
        c.tree_summaries_bytes = static_cast<size_t>(kMaxPpTreeStreams) * tree_summary_bytes;
        carve(c.tree_summaries_bytes, c.tree_summaries_off);
      }
      if (sp.has_embed) {
        c.embed_f32_cap_bytes =
            static_cast<size_t>(std::max<int32_t>(kMaxPpTreeStreams + 1, eff_draft_rows)) *
            static_cast<size_t>(dim) * sizeof(float);
        carve(c.embed_f32_cap_bytes, c.embed_f32_off);
      }
      c.slice_bytes = pp_align_up(off, 4096u);
      hdr.worker_offs[si] = cursor;
      cursor += c.slice_bytes;
    }

    hdr.edge_base_off = cursor;
    hdr.edge_slot_stride = pp_align_up(hdr.h_edge_bytes, 4096u);
    const size_t edge_total = static_cast<size_t>((n_stages - 1) * kPpEdgeBufs) * hdr.edge_slot_stride;
    hdr.total_bytes = cursor + edge_total;

    if (!shm_.create(shm_name, hdr.total_bytes, err)) return false;
    auto* shm_hdr = new (shm_.data()) PpShmHeader{};
    shm_hdr->magic = hdr.magic;
    shm_hdr->version = hdr.version;
    shm_hdr->coord_pid = hdr.coord_pid;
    shm_hdr->n_stages = hdr.n_stages;
    shm_hdr->dim = hdr.dim;
    shm_hdr->max_batch = hdr.max_batch;
    shm_hdr->max_logit_rows = hdr.max_logit_rows;
    shm_hdr->vocab_size = hdr.vocab_size;
    shm_hdr->max_slots = hdr.max_slots;
    shm_hdr->h_edge_bytes = hdr.h_edge_bytes;
    shm_hdr->worker_base_off = hdr.worker_base_off;
    std::memcpy(shm_hdr->worker_offs, hdr.worker_offs, sizeof(hdr.worker_offs));
    shm_hdr->edge_base_off = hdr.edge_base_off;
    shm_hdr->edge_slot_stride = hdr.edge_slot_stride;
    shm_hdr->total_bytes = hdr.total_bytes;
    for (int32_t si = 0; si < n_stages; ++si) {
      auto* dst = new (shm_.data() + hdr.worker_offs[si]) PpWorkerControl{};
      const auto& src = plans[static_cast<size_t>(si)].proto;
      dst->layer_start = src.layer_start;
      dst->layer_end = src.layer_end;
      dst->has_embed = src.has_embed;
      dst->has_lm_head = src.has_lm_head;
      std::memcpy(dst->pci_bdf, src.pci_bdf, sizeof(dst->pci_bdf));
      dst->tokens_off = src.tokens_off;
      dst->batch_slots_off = src.batch_slots_off;
      dst->batch_row_pos_off = src.batch_row_pos_off;
      dst->accepted_path_off = src.accepted_path_off;
      dst->tree_plan_off = src.tree_plan_off;
      dst->argmax_off = src.argmax_off;
      dst->embed_f32_off = src.embed_f32_off;
      dst->embed_f32_cap_bytes = src.embed_f32_cap_bytes;
      dst->logits_off = src.logits_off;
      dst->logits_cap_bytes = src.logits_cap_bytes;
      dst->sparse_ids_off = src.sparse_ids_off;
      dst->sparse_logits_off = src.sparse_logits_off;
      dst->sparse_counts_off = src.sparse_counts_off;
      dst->draft_emb_off = src.draft_emb_off;
      dst->draft_emb_cap_bytes = src.draft_emb_cap_bytes;
      dst->verify_block_off = src.verify_block_off;
      dst->tree_meta_off = src.tree_meta_off;
      dst->tree_meta_bytes = src.tree_meta_bytes;
      dst->tree_reqs_off = src.tree_reqs_off;
      dst->tree_sampling_off = src.tree_sampling_off;
      dst->tree_sampling_bytes = src.tree_sampling_bytes;
      dst->tree_summaries_off = src.tree_summaries_off;
      dst->tree_summaries_bytes = src.tree_summaries_bytes;
      dst->tree_compact_off = src.tree_compact_off;
      dst->slice_bytes = src.slice_bytes;
    }
    pids_.assign(static_cast<size_t>(n_stages), -1);
    ended_.assign(static_cast<size_t>(n_stages), {});
    last_cmd_seq_.assign(static_cast<size_t>(n_stages), 0u);
    n_stages_ = n_stages;
    return true;
  }

  // Spawns all N workers via fork()+execv() (safe because the coordinator never
  // initializes libze or libcuda). On Catalyst-ZE each worker is isolated via
  // ZE_AFFINITY_MASK; on Catalyst-CUDA each worker selects its ordinal or PCIe BDF
  // via cuDeviceGet / cuDeviceGetByPCIBusId after execv().
  bool spawn_exec_workers(
      const std::vector<MusePpStageSpec>& specs,
      const std::vector<std::string>& base_argv,
      std::string& err,
      PpSpawnBackend backend = PpSpawnBackend::CatalystZe) {
    if (!shm_.valid() || static_cast<int32_t>(specs.size()) != n_stages_) {
      err = "PP IPC: init_shm must be called before spawn_exec_workers";
      return false;
    }
    std::vector<int32_t> ordinals(static_cast<size_t>(n_stages_), -1);
    if (backend == PpSpawnBackend::CatalystZe) {
      for (int32_t si = 0; si < n_stages_; ++si) {
        if (!resolve_pci_bdf_to_ze_ordinal(specs[static_cast<size_t>(si)].pci_bdf, ordinals[si], err)) {
          return false;
        }
      }
    } else {
      for (int32_t si = 0; si < n_stages_; ++si) {
        PpCudaDeviceSpec cspec{};
        if (!parse_pp_cuda_device_spec(specs[static_cast<size_t>(si)].pci_bdf, cspec, err)) {
          return false;
        }
      }
    }
    std::vector<std::string> exec_args = base_argv;
    if (exec_args.empty()) exec_args.emplace_back("annul_muse_serve");
    for (int32_t si = 0; si < n_stages_; ++si) {
      std::vector<std::string> wargs = exec_args;
      wargs.emplace_back("--pp-worker-shm");
      wargs.push_back(shm_.name());
      wargs.emplace_back("--pp-worker-stage");
      wargs.push_back(std::to_string(si));
      std::vector<char*> cargv;
      cargv.reserve(wargs.size() + 1u);
      for (auto& s : wargs) cargv.push_back(s.data());
      cargv.push_back(nullptr);
      const std::string ord_str = std::to_string(ordinals[static_cast<size_t>(si)]);

      const pid_t pid = ::fork();
      if (pid < 0) {
        err = std::string("PP IPC: fork() failed: ") + std::strerror(errno);
        shutdown();
        return false;
      }
      if (pid == 0) {
        if (backend == PpSpawnBackend::CatalystZe) {
          ::setenv("ZE_ENABLE_PCI_ID_DEVICE_ORDER", "1", 1);
          ::setenv("ZE_AFFINITY_MASK", ord_str.c_str(), 1);
        } else {
          ::setenv("CUDA_DEVICE_ORDER", "PCI_BUS_ID", 0);
          // Opening CUDA attaches a process to every card it can see, and each attachment costs host RAM in the
          // driver: eight workers times eight cards. With ANNUL_PP_SEE_OWN_CARD=1 each worker sees one.
          const char* own = std::getenv("ANNUL_PP_SEE_OWN_CARD");
          const std::string& card = specs[static_cast<size_t>(si)].pci_bdf;
          if (own && own[0] == '1' && !std::getenv("CUDA_VISIBLE_DEVICES") && card.find(':') == std::string::npos) {
            ::setenv("CUDA_VISIBLE_DEVICES", card.c_str(), 1);
            ::setenv(kPpOwnCardEnv, "1", 1);
          }
        }
        ::execv("/proc/self/exe", cargv.data());
        ::dprintf(STDERR_FILENO, "PP IPC: execv(/proc/self/exe) failed: %s\n", std::strerror(errno));
        ::_exit(127);
      }
      pids_[static_cast<size_t>(si)] = pid;
      ctrl(si)->worker_pid.store(static_cast<int32_t>(pid), std::memory_order_release);
    }
    if (!wait_all_ready(kPpDefaultRpcTimeoutMs, err)) return false;
    shm_.drop_name();
    return true;
  }

  void drop_tap_name() noexcept { tap_shm_.drop_name(); }

  // Registers an already-forked child PID (used by portable POSIX unit tests).
  void adopt_worker_pid(int32_t si, pid_t pid) noexcept {
    if (si >= 0 && si < n_stages_) {
      pids_[static_cast<size_t>(si)] = pid;
      ctrl(si)->worker_pid.store(static_cast<int32_t>(pid), std::memory_order_release);
    }
  }

  bool wait_all_ready(uint32_t timeout_ms, std::string& err) {
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
    for (int32_t si = 0; si < n_stages_; ++si) {
      PpWorkerControl* c = ctrl(si);
      while (true) {
        const uint32_t st = c->ready.load(std::memory_order_acquire);
        if (st == 1u) break;
        if (st == 2u) {
          err = "PP worker stage " + std::to_string(si) + " (" + c->pci_bdf + ") init failed: " +
                std::string(c->err_msg);
          return false;
        }
        if (check_dead(si, err)) return false;
        if (std::chrono::steady_clock::now() >= deadline) {
          err = "PP worker stage " + std::to_string(si) + " (" + c->pci_bdf + ") init timed out";
          return false;
        }
        pp_futex_wait_ne(&c->ready, 0u, 100);
      }
    }
    return true;
  }

  bool alloc_tap_shm(uint32_t total_taps, bool need_f32, std::string& err, int32_t max_tap_rows = 0) {
    tap_shm_.close();
    PpShmHeader* h = header();
    if (!h || total_taps == 0u) {
      if (h) {
        h->tap_shm_name[0] = '\0';
        h->tap_total_taps = 0u;
        h->tap_need_f32 = 0u;
        h->tap_max_rows = 0u;
        h->tap_f16_bytes = 0u;
        h->tap_f32_bytes = 0u;
        h->tap_edge_slot_stride = 0u;
      }
      return true;
    }
    const int32_t tap_rows =
        (max_tap_rows > 0) ? std::min<int32_t>(h->max_batch, max_tap_rows) : h->max_batch;
    // Always transport 2-byte taps in /dev/shm (FP16 when !need_f32, BF16 when need_f32)
    // so PP8 low-RAM rigs save 3x tap SHM & 3x inter-stage copy bandwidth while preserving full F32 exponent range.
    const size_t f16_b = static_cast<size_t>(tap_rows) * static_cast<size_t>(total_taps) *
                         static_cast<size_t>(h->dim) * sizeof(uint16_t);
    const size_t f32_b = 0u;
    const size_t stride = pp_align_up(f16_b, 4096u);
    const size_t total = static_cast<size_t>((n_stages_ - 1) * kPpEdgeBufs) * stride;
    const std::string tname = shm_.name() + "_taps";
    if (!tap_shm_.create(tname, total, err)) return false;
    pp_copy_cstr(h->tap_shm_name, sizeof(h->tap_shm_name), tname);
    h->tap_total_taps = total_taps;
    h->tap_need_f32 = need_f32 ? 1u : 0u;
    h->tap_max_rows = static_cast<uint32_t>(tap_rows);
    h->tap_f16_bytes = f16_b;
    h->tap_f32_bytes = f32_b;
    h->tap_edge_slot_stride = stride;
    return true;
  }

  bool call(int32_t si, PpIpcOpcode op, uint32_t timeout_ms, std::string& err) {
    if (!shm_.valid() || si < 0 || si >= n_stages_ || si >= 32) {
      err = "PP IPC: invalid worker stage";
      return false;
    }
    std::lock_guard<std::mutex> lk(stage_mu_[static_cast<size_t>(si)]);
    uint32_t seq = 0u;
    if (!submit_stage_cmd_locked(si, op, seq, err)) return false;
    return wait_stage_ack_locked(si, seq, timeout_ms, err);
  }

  // Dispatches `op` to every stage in `stages` before waiting on all of them so
  // workers execute concurrently and no peer is left with an unacked command.
  bool call_parallel(
      std::span<const int32_t> stages,
      PpIpcOpcode op,
      uint32_t timeout_ms,
      std::string& err,
      bool chained = false) {
    if (stages.empty()) return true;
    uint32_t seqs[32]{};
    bool submitted[32]{};
    if (stages.size() > 32u) {
      err = "PP IPC: call_parallel exceeds max stages (32)";
      return false;
    }
    uint32_t seen_mask = 0u;
    int32_t sorted_stages[32]{};
    for (size_t i = 0u; i < stages.size(); ++i) {
      const int32_t si = stages[i];
      if (si < 0 || si >= n_stages_ || si >= 32) {
        err = "PP IPC: call_parallel stage index out of range";
        return false;
      }
      const uint32_t bit = 1u << static_cast<uint32_t>(si);
      if ((seen_mask & bit) != 0u) {
        err = "PP IPC: call_parallel duplicate stage index";
        return false;
      }
      seen_mask |= bit;
      sorted_stages[i] = si;
    }
    // Acquire per-stage mutexes in canonical ascending order to prevent ABBA deadlock.
    std::sort(sorted_stages, sorted_stages + stages.size());
    std::vector<std::unique_lock<std::mutex>> locks;
    locks.reserve(stages.size());
    for (size_t i = 0u; i < stages.size(); ++i) {
      locks.emplace_back(stage_mu_[static_cast<size_t>(sorted_stages[i])]);
    }
    bool all_ok = true;
    std::string first_err;
    for (size_t i = 0u; i < stages.size(); ++i) {
      std::string serr;
      if (submit_stage_cmd_locked(stages[i], op, seqs[i], serr)) {
        submitted[i] = true;
      } else if (all_ok) {
        all_ok = false;
        first_err = std::move(serr);
        if (chained) PpChain::cancel(*header());
      }
    }
    for (size_t i = 0u; i < stages.size(); ++i) {
      if (!submitted[i]) continue;
      std::string werr;
      if (!wait_stage_ack_locked(stages[i], seqs[i], timeout_ms, werr) && all_ok) {
        all_ok = false;
        first_err = std::move(werr);
        if (chained) PpChain::cancel(*header());  // peers downstream are waiting for this stage's rows
      }
    }
    if (!all_ok) err = std::move(first_err);
    return all_ok;
  }

  void shutdown() noexcept {
    if (shm_.valid() && !pids_.empty()) {
      for (int32_t si = 0; si < n_stages_; ++si) {
        const pid_t pid = pids_[static_cast<size_t>(si)];
        if (pid <= 0) continue;
        std::lock_guard<std::mutex> lk(stage_mu_[static_cast<size_t>(si)]);
        PpWorkerControl* c = ctrl(si);
        c->opcode = static_cast<uint32_t>(PpIpcOpcode::Shutdown);
        const uint32_t seq = ++last_cmd_seq_[static_cast<size_t>(si)];
        c->cmd_seq.store(seq, std::memory_order_release);
        pp_futex_wake_one(&c->cmd_seq);
      }
      const auto deadline =
          std::chrono::steady_clock::now() + std::chrono::milliseconds(kPpShutdownGraceMs);
      for (int32_t si = 0; si < n_stages_; ++si) {
        const pid_t pid = pids_[static_cast<size_t>(si)];
        if (pid <= 0) continue;
        int st = 0;
        bool reaped = false;
        while (std::chrono::steady_clock::now() < deadline) {
          const pid_t r = ::waitpid(pid, &st, WNOHANG);
          if (r == pid || (r < 0 && errno == ECHILD)) {
            reaped = true;
            break;
          }
          std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
        if (!reaped) {
          ::kill(pid, SIGKILL);
          ::waitpid(pid, &st, 0);
        }
        pids_[static_cast<size_t>(si)] = -1;
      }
    }
    pids_.clear();
    last_cmd_seq_.clear();
    tap_shm_.close();
    shm_.close();
    n_stages_ = 0;
  }

  [[nodiscard]] bool active() const noexcept { return shm_.valid() && n_stages_ >= 2; }
  [[nodiscard]] int32_t n_stages() const noexcept { return n_stages_; }
  [[nodiscard]] const std::string& shm_name() const noexcept { return shm_.name(); }
  [[nodiscard]] PpShmHeader* header() const noexcept {
    return shm_.valid() ? reinterpret_cast<PpShmHeader*>(shm_.data()) : nullptr;
  }
  [[nodiscard]] PpWorkerControl* ctrl(int32_t si) const noexcept {
    return pp_worker_ctrl(shm_.data(), *header(), si);
  }
  [[nodiscard]] uint8_t* slice_base(int32_t si) const noexcept {
    return shm_.data() + header()->worker_offs[si];
  }
  [[nodiscard]] uint8_t* edge_h(int32_t edge_idx, int32_t buf_idx) const noexcept {
    return pp_edge_h_ptr(shm_.data(), *header(), edge_idx, buf_idx);
  }
  [[nodiscard]] uint8_t* edge_tap16(int32_t edge_idx, int32_t buf_idx) const noexcept {
    return pp_edge_tap16_ptr(tap_shm_.data(), *header(), edge_idx, buf_idx);
  }
  [[nodiscard]] uint8_t* edge_tap32(int32_t edge_idx, int32_t buf_idx) const noexcept {
    return pp_edge_tap32_ptr(tap_shm_.data(), *header(), edge_idx, buf_idx);
  }

 private:
  bool submit_stage_cmd_locked(int32_t si, PpIpcOpcode op, uint32_t& out_seq, std::string& err) {
    out_seq = 0u;
    if (!shm_.valid() || si < 0 || si >= n_stages_) {
      err = "PP IPC: invalid worker stage";
      return false;
    }
    PpWorkerControl* c = ctrl(si);
    c->opcode = static_cast<uint32_t>(op);
    c->ok = 0;
    c->err_msg[0] = '\0';
    out_seq = ++last_cmd_seq_[static_cast<size_t>(si)];
    c->cmd_seq.store(out_seq, std::memory_order_release);
    pp_futex_wake_one(&c->cmd_seq);
    return true;
  }

  bool wait_stage_ack_locked(int32_t si, uint32_t seq, uint32_t timeout_ms, std::string& err) {
    PpWorkerControl* c = ctrl(si);
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
    for (int spin = 0; spin < 512; ++spin) {
      if (c->ack_seq.load(std::memory_order_acquire) == seq) goto done;
      pp_cpu_relax();
    }
    while (c->ack_seq.load(std::memory_order_acquire) != seq) {
      if (check_dead(si, err)) return false;
      if (std::chrono::steady_clock::now() >= deadline) {
        err = "PP worker stage " + std::to_string(si) + " (" + c->pci_bdf + ") RPC timed out";
        return false;
      }
      pp_futex_wait_ne(&c->ack_seq, seq - 1u, 100);
    }
  done:
    if (!c->ok) {
      err = (c->err_msg[0] != '\0') ? std::string(c->err_msg)
                                    : ("PP worker stage " + std::to_string(si) + " command failed");
      return false;
    }
    return true;
  }

  bool check_dead(int32_t si, std::string& err) {
    // Once ended, always ended: whoever asks later must not wait for it.
    if (!ended_[static_cast<size_t>(si)].empty()) return err = ended_[static_cast<size_t>(si)], true;
    const pid_t pid = pids_[static_cast<size_t>(si)];
    if (pid <= 0) return false;
    int st = 0;
    const pid_t r = ::waitpid(pid, &st, WNOHANG);
    if (r == pid) {
      pids_[static_cast<size_t>(si)] = -1;
      PpWorkerControl* c = ctrl(si);
      err = "PP worker stage " + std::to_string(si) + " (" + c->pci_bdf +
            ") exited unexpectedly (" + pp_describe_wait_status(st) + ")";
      if (c->err_msg[0] != '\0') err += ": " + std::string(c->err_msg);
      ended_[static_cast<size_t>(si)] = err;
      return true;
    }
    return false;
  }

  PpShmRegion shm_;
  PpShmRegion tap_shm_;
  std::vector<pid_t> pids_;
  std::vector<std::string> ended_;  // how a stage's process ended, empty while it runs
  std::vector<uint32_t> last_cmd_seq_;
  std::array<std::mutex, 32> stage_mu_;
  int32_t n_stages_ = 0;
};

class PpIpcWorker {
 public:
  bool open(const std::string& shm_name, int32_t stage_idx, std::string& err) {
    if (!shm_.open_existing(shm_name, err)) return false;
    PpShmHeader* h = header();
    if (!h || h->magic != kPpIpcMagic || h->version != kPpIpcVersion ||
        stage_idx < 0 || stage_idx >= h->n_stages) {
      err = "PP worker: invalid shm header or stage index";
      return false;
    }
    stage_idx_ = stage_idx;
    coord_pid_ = static_cast<pid_t>(h->coord_pid);
#if defined(__linux__)
    ::prctl(PR_SET_PDEATHSIG, SIGTERM);
    if (::getppid() != coord_pid_) {
      err = "PP worker: coordinator already exited before worker start";
      return false;
    }
#endif
    return true;
  }

  bool ensure_tap_shm(std::string& err) {
    PpShmHeader* h = header();
    if (!h || h->tap_shm_name[0] == '\0') return true;
    if (tap_shm_.valid() && tap_shm_.name() == h->tap_shm_name) return true;
    return tap_shm_.open_existing(h->tap_shm_name, err);
  }

  void mark_ready(bool ok, std::string_view err_msg = {}) noexcept {
    PpWorkerControl* c = ctrl();
    if (!ok) pp_copy_cstr(c->err_msg, sizeof(c->err_msg), err_msg);
    c->ready.store(ok ? 1u : 2u, std::memory_order_release);
    pp_futex_wake_one(&c->ready);
  }

  // Returns false if coordinator disappeared before the next command.
  bool wait_cmd(uint32_t& out_seq) noexcept {
    PpWorkerControl* c = ctrl();
    const uint32_t expect = last_seen_seq_ + 1u;
    for (int spin = 0; spin < 512; ++spin) {
      if (c->cmd_seq.load(std::memory_order_acquire) >= expect) {
        out_seq = c->cmd_seq.load(std::memory_order_acquire);
        last_seen_seq_ = out_seq;
        return true;
      }
      pp_cpu_relax();
    }
    while (c->cmd_seq.load(std::memory_order_acquire) < expect) {
      if (coord_pid_ > 0 && ::getppid() != coord_pid_) return false;
      pp_futex_wait_ne(&c->cmd_seq, expect - 1u, 100);
    }
    out_seq = c->cmd_seq.load(std::memory_order_acquire);
    last_seen_seq_ = out_seq;
    return true;
  }

  void finish_cmd(uint32_t seq, bool ok, std::string_view err_msg = {}) noexcept {
    PpWorkerControl* c = ctrl();
    c->ok = ok ? 1 : 0;
    if (!ok) pp_copy_cstr(c->err_msg, sizeof(c->err_msg), err_msg);
    c->ack_seq.store(seq, std::memory_order_release);
    pp_futex_wake_one(&c->ack_seq);
  }

  [[nodiscard]] int32_t stage_idx() const noexcept { return stage_idx_; }
  [[nodiscard]] bool coord_alive() const noexcept {
    return coord_pid_ <= 0 || ::getppid() == coord_pid_;
  }
  [[nodiscard]] PpShmHeader* header() const noexcept {
    return reinterpret_cast<PpShmHeader*>(shm_.data());
  }
  [[nodiscard]] PpWorkerControl* ctrl() const noexcept {
    return pp_worker_ctrl(shm_.data(), *header(), stage_idx_);
  }
  [[nodiscard]] uint8_t* slice_base() const noexcept {
    return shm_.data() + header()->worker_offs[stage_idx_];
  }
  [[nodiscard]] uint8_t* edge_h(int32_t edge_idx, int32_t buf_idx) const noexcept {
    return pp_edge_h_ptr(shm_.data(), *header(), edge_idx, buf_idx);
  }
  [[nodiscard]] uint8_t* edge_tap16(int32_t edge_idx, int32_t buf_idx) const noexcept {
    return pp_edge_tap16_ptr(tap_shm_.data(), *header(), edge_idx, buf_idx);
  }
  [[nodiscard]] uint8_t* edge_tap32(int32_t edge_idx, int32_t buf_idx) const noexcept {
    return pp_edge_tap32_ptr(tap_shm_.data(), *header(), edge_idx, buf_idx);
  }

 private:
  PpShmRegion shm_;
  PpShmRegion tap_shm_;
  int32_t stage_idx_ = -1;
  pid_t coord_pid_ = -1;
  uint32_t last_seen_seq_ = 0u;
};

}  // namespace kps::keel::muse_pp
