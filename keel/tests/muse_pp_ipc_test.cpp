// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors

#include "kps/keel/muse_pp_ipc.hpp"

#include <numeric>
#include <algorithm>
#include <atomic>
#include <cassert>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace {

using namespace kps::keel::muse_pp;

void test_bdf_parsing() {
  uint32_t a[4]{}, b[4]{};
  assert(parse_pci_bdf_tuple("05:00.0", a));
  assert(a[0] == 0u && a[1] == 0x05u && a[2] == 0u && a[3] == 0u);
  assert(parse_pci_bdf_tuple("0000:05:00.0", b));
  assert(pp_bdf_equal("05:00.0", "0000:05:00.0"));
  assert(pp_bdf_equal("0000:86:00.0", "86:00.0"));
  assert(!pp_bdf_equal("05:00.0", "09:00.0"));
  assert(!parse_pci_bdf_tuple("not-a-bdf", a));
  std::string canon;
  assert(format_canonical_pci_bdf("01:00.0", canon) && canon == "0000:01:00.0");
  assert(format_canonical_pci_bdf("0000:86:00.0", canon) && canon == "0000:86:00.0");
  PpCudaDeviceSpec cs{};
  std::string cerr;
  assert(parse_pp_cuda_device_spec("0", cs, cerr) && cs.kind == PpCudaDeviceKind::Ordinal && cs.ordinal == 0);
  assert(parse_pp_cuda_device_spec("01:00.0", cs, cerr) && cs.kind == PpCudaDeviceKind::PciBdf &&
         cs.canonical_bdf == "0000:01:00.0");
  assert(!parse_pp_cuda_device_spec("bad-cuda", cs, cerr));
#if defined(__linux__)
  int32_t ord = -1;
  std::string err;
  assert(!resolve_pci_bdf_to_ze_ordinal("00ff:ff:1f.7", ord, err));
  assert(!err.empty());
#endif
}

void test_cuda_spawn_validation() {
  std::vector<MusePpStageSpec> bad_specs;
  std::string err;
  assert(build_pp_stage_specs({"0", "not-a-device"}, {24, 28}, 52, {}, false, bad_specs, err));
  PpIpcCoordinator coord;
  assert(coord.init_shm(bad_specs, 16, 4, 4, 32, 2, 64, 4, err));
  assert(!coord.spawn_exec_workers(bad_specs, {"annul_muse_serve"}, err, PpSpawnBackend::CatalystCuda));
  assert(err.find("PP CUDA: invalid device selector") != std::string::npos);
  coord.shutdown();
}

// One stage of a chained step: adds 1 to every value as the rows pass through, piece by piece, then
// delivers its own tap column. int_arg0 picks what goes wrong: 1 = this stage fails, 2 = it dies.
void run_mock_chain_stage(PpIpcWorker& w, uint32_t seq, int32_t stage_idx) {
  auto* c = w.ctrl();
  auto* h = w.header();
  std::string err;
  const int32_t dim = h->dim, rows = static_cast<int32_t>(c->n_tokens), last = h->n_stages - 1;
  const auto alive = [&]() noexcept { return w.coord_alive(); };
  std::vector<float> x(static_cast<size_t>(rows * dim));
  bool ok = w.ensure_tap_shm(err);
  for (int32_t r0 = 0; r0 < rows && ok; r0 += static_cast<int32_t>(c->hop_rows)) {
    const int32_t r1 = std::min<int32_t>(rows, r0 + static_cast<int32_t>(c->hop_rows));
    if (stage_idx > 0) {
      ok = PpChain::wait_rows(*h, stage_idx - 1, 0, c->in_edge_seq, static_cast<uint32_t>(r1), alive);
      if (!ok) break;
      const auto* src = reinterpret_cast<const float*>(w.edge_h(stage_idx - 1, 0));
      std::copy(src + r0 * dim, src + r1 * dim, x.begin() + r0 * dim);
    } else {
      std::fill(x.begin() + r0 * dim, x.begin() + r1 * dim, static_cast<float>(c->int_arg1));
    }
    if (c->int_arg0 == 2 && r0 > 0) ::_exit(43);
    if (c->int_arg0 == 1 && r0 > 0) { ok = false; err = "mock stage failure"; break; }
    for (int32_t i = r0 * dim; i < r1 * dim; ++i) x[static_cast<size_t>(i)] += 1.0f;
    if (stage_idx < last) {
      std::copy(x.begin() + r0 * dim, x.begin() + r1 * dim,
                reinterpret_cast<float*>(w.edge_h(stage_idx, 0)) + r0 * dim);
      PpChain::publish_rows(*h, stage_idx, 0, c->out_edge_seq, static_cast<uint32_t>(r1));
    }
  }
  auto* taps = reinterpret_cast<uint16_t*>(w.edge_tap16(last - 1, 0));
  if (ok && stage_idx < last) {
    std::this_thread::sleep_for(std::chrono::microseconds(200 * (last - stage_idx)));  // slowest taps come first
    for (int32_t r = 0; r < rows; ++r) {
      for (int32_t d = 0; d < dim; ++d) {
        taps[(r * last + stage_idx) * dim + d] = static_cast<uint16_t>(c->int_arg1 * 8 + stage_idx);
      }
    }
    PpChain::publish_taps(*h, stage_idx, 0, c->out_edge_seq);
  } else if (ok) {
    ok = PpChain::wait_taps(*h, c->tap_stage_mask, 0, c->in_edge_seq, alive);
    for (int32_t i = 0; ok && i < rows * dim; ++i) {
      ok = x[static_cast<size_t>(i)] == static_cast<float>(c->int_arg1 + h->n_stages);
    }
    for (int32_t r = 0; ok && r < rows; ++r) {
      for (int32_t s = 0; ok && s < last; ++s) {
        ok = taps[(r * last + s) * dim] == static_cast<uint16_t>(c->int_arg1 * 8 + s) &&
             taps[(r * last + s) * dim + dim - 1] == static_cast<uint16_t>(c->int_arg1 * 8 + s);
      }
    }
    if (!ok) err = "stale or missing rows/taps";
  }
  if (!ok) PpChain::cancel(*h);
  w.finish_cmd(seq, ok, ok ? "" : (err.empty() ? "canceled" : err));
}

void run_mock_worker(const std::string& shm_name, int32_t stage_idx, bool crash_on_fwd) {
  PpIpcWorker w;
  std::string err;
  if (!w.open(shm_name, stage_idx, err)) {
    std::fprintf(stderr, "worker %d open failed: %s\n", stage_idx, err.c_str());
    ::_exit(2);
  }
  w.mark_ready(true);
  const auto* h = w.header();
  while (true) {
    uint32_t seq = 0;
    if (!w.wait_cmd(seq)) ::_exit(0);
    auto* c = w.ctrl();
    const auto op = static_cast<PpIpcOpcode>(c->opcode);
    if (op == PpIpcOpcode::Shutdown) {
      w.finish_cmd(seq, true);
      ::_exit(0);
    }
    if (op == PpIpcOpcode::RunForward && (c->flags & pp_flag::kChainedStep) != 0u) {
      run_mock_chain_stage(w, seq, stage_idx);
      continue;
    }
    if (op == PpIpcOpcode::ConfigureTaps) {
      const bool ok = w.ensure_tap_shm(err);
      w.finish_cmd(seq, ok, err);
      continue;
    }
    if (op == PpIpcOpcode::DFlash2TreeDraft) {
      if (stage_idx + 1 != h->n_stages || c->n_tree_reqs != 2u) {
        w.finish_cmd(seq, false, "unexpected tree draft request");
        continue;
      }
      auto* meta_out = reinterpret_cast<uint32_t*>(w.slice_base() + c->tree_meta_off);
      meta_out[0] = 0xCAFE1234u;
      auto* toks_out = reinterpret_cast<int32_t*>(w.slice_base() + c->tokens_off);
      toks_out[0] = 101;
      toks_out[1] = 202;
      c->meta.tree_n_streams = 2;
      c->meta.tree_per_stream_rows = 8;
      c->meta.tree_total_rows = 16;
      c->meta.tree_max_seq = 64;
      c->meta.tree_n_splits = 2;
      c->meta.dflash2_gpu_tree_ready = 1;
      w.finish_cmd(seq, true);
      continue;
    }
    if (op == PpIpcOpcode::RewindSlot) {
      // Simulates a PP worker whose s.cached_tokens is empty (only s.pos is tracked).
      static int32_t mock_pos = 12;
      const int32_t n = c->int_arg0;
      const bool ok = (c->slot_id == 95 && n >= 0 && n <= mock_pos);
      if (ok) mock_pos -= n;
      c->meta.slot_df_ctx_pos = mock_pos;
      c->meta.df_synced_mask[1] = ok ? (1ull << (95u - 64u)) : 0ull;
      w.finish_cmd(seq, ok, ok ? "" : "bad rewind");
      continue;
    }
    if (op == PpIpcOpcode::KvTreeCompact64) {
      const auto* cp = reinterpret_cast<const PpTreeCompactPayload*>(
          w.slice_base() + c->tree_compact_off);
      const bool ok = (cp->n_streams == 2 && cp->per_stream_rows == 8 &&
                       cp->keeps[0] == 3 && cp->paths[1][2] == 5);
      // Small delay lets the test prove stages 0 and 1 run concurrently under call_parallel.
      std::this_thread::sleep_for(std::chrono::milliseconds(20));
      c->meta.tree_n_streams = cp->keeps[0] + cp->paths[1][2];
      w.finish_cmd(seq, ok, ok ? "" : "bad compact payload");
      continue;
    }
    if (op == PpIpcOpcode::ReadEmbed) {
      if (stage_idx != 0) {
        w.finish_cmd(seq, false, "ReadEmbed only valid on stage 0");
        continue;
      }
      const uint32_t cnt = (c->n_tokens > 0u) ? c->n_tokens : 1u;
      const size_t need_b = static_cast<size_t>(cnt) * static_cast<size_t>(h->dim) * sizeof(float);
      if (need_b > c->embed_f32_cap_bytes) {
        w.finish_cmd(seq, false, "ReadEmbed overflow");
        continue;
      }
      const auto* tids = reinterpret_cast<const int32_t*>(w.slice_base() + c->tokens_off);
      auto* dst = reinterpret_cast<float*>(w.slice_base() + c->embed_f32_off);
      for (uint32_t i = 0u; i < cnt; ++i) {
        const int32_t tok = (c->n_tokens > 0u) ? tids[i] : c->int_arg0;
        for (int32_t d = 0; d < h->dim; ++d) {
          dst[static_cast<size_t>(i) * h->dim + d] = static_cast<float>(tok * 100 + d);
        }
      }
      w.finish_cmd(seq, true);
      continue;
    }
    if (op == PpIpcOpcode::CloneSlot) {
      const bool from_snap = (c->flags & 1u) != 0u;
      const bool dst_ok = (c->slot_id == 7 || (c->slot_id == 8 && c->int_arg1 == 3021));
      const bool len_ok = (c->int_arg1 == 512 || c->int_arg1 == 3021);
      const bool src_ok = (!from_snap && c->int_arg0 == 3) ||
                          (from_snap && ((c->u64_arg0 == 42u && c->int_arg1 == 512) ||
                                         (c->u64_arg0 == 43u && c->int_arg1 == 3021)));
      const bool ok = dst_ok && len_ok && src_ok;
      c->meta.slot_df_ctx_pos = ok ? c->int_arg1 : 0;
      c->meta.df_synced_mask[0] = (ok && c->int_arg2 != 0) ? (1ull << static_cast<uint32_t>(c->slot_id)) : 0ull;
      w.finish_cmd(seq, ok, ok ? "" : "bad CloneSlot");
      continue;
    }
    if (op == PpIpcOpcode::SavePrefixSnapshot) {
      // Simulate stage 1 failing to test coordinator rollback across all stages.
      const bool ok = (c->u64_arg0 == 42u && c->int_arg0 == 512) ||
                      (c->u64_arg0 == 43u && c->int_arg0 == 3021) ||
                      (c->u64_arg0 == 99u && stage_idx != 1);
      w.finish_cmd(seq, ok, ok ? "" : "snapshot OOM on stage 1");
      continue;
    }
    if (op == PpIpcOpcode::EvictPrefixSnapshot) {
      c->meta.tree_n_streams = static_cast<int32_t>(c->u64_arg0);
      w.finish_cmd(seq, true);
      continue;
    }
    if (op == PpIpcOpcode::RunForward) {
      if (crash_on_fwd) ::_exit(42);
      const int32_t buf_idx = c->int_arg2 & 1;
      const int32_t n_tok = static_cast<int32_t>(c->n_tokens);
      const size_t n_floats = static_cast<size_t>(n_tok) * static_cast<size_t>(h->dim);
      const auto* toks = reinterpret_cast<const int32_t*>(w.slice_base() + c->tokens_off);
      std::vector<float> buf(n_floats, 0.0f);
      if (stage_idx == 0) {
        for (int32_t r = 0; r < n_tok; ++r) {
          for (int32_t d = 0; d < h->dim; ++d) {
            buf[static_cast<size_t>(r) * h->dim + d] = static_cast<float>(toks[r] + d);
          }
        }
      } else {
        const auto* in_h = reinterpret_cast<const float*>(w.edge_h(stage_idx - 1, buf_idx));
        for (size_t i = 0; i < n_floats; ++i) buf[i] = in_h[i] + static_cast<float>(stage_idx * 10);
      }
      if (stage_idx + 1 < h->n_stages) {
        auto* out_h = reinterpret_cast<float*>(w.edge_h(stage_idx, buf_idx));
        std::memcpy(out_h, buf.data(), n_floats * sizeof(float));
        if (c->flags & pp_flag::kWantTaps) {
          if (!w.ensure_tap_shm(err)) {
            w.finish_cmd(seq, false, err);
            continue;
          }
          auto* tap_out = reinterpret_cast<uint16_t*>(w.edge_tap16(stage_idx, buf_idx));
          if (stage_idx == 0) {
            tap_out[0] = 0x1234u;
          } else {
            const auto* tap_in = reinterpret_cast<const uint16_t*>(w.edge_tap16(stage_idx - 1, buf_idx));
            tap_out[0] = tap_in[0];
            tap_out[1] = 0x5678u;
          }
        }
      } else {
        auto* am = reinterpret_cast<int32_t*>(w.slice_base() + c->argmax_off);
        for (int32_t r = 0; r < n_tok; ++r) {
          am[r] = static_cast<int32_t>(buf[static_cast<size_t>(r) * h->dim]);
        }
        c->meta.n_out_argmax = static_cast<uint32_t>(n_tok);
        if (c->flags & pp_flag::kWantTaps) {
          if (!w.ensure_tap_shm(err)) {
            w.finish_cmd(seq, false, err);
            continue;
          }
          const auto* tap_in = reinterpret_cast<const uint16_t*>(w.edge_tap16(stage_idx - 1, buf_idx));
          c->meta.df_num_taps = static_cast<int32_t>(tap_in[0] ^ tap_in[1]);
          c->meta.slot_df_ctx_pos = static_cast<int32_t>(c->taps_mode);
          if (c->flags & pp_flag::kHasBatchRowPos) {
            const auto* rpos = reinterpret_cast<const int32_t*>(w.slice_base() + c->batch_row_pos_off);
            c->meta.tree_n_streams = rpos[0] + rpos[static_cast<size_t>(c->n_batch_slots - 1u)];
          }
        }
      }
      w.finish_cmd(seq, true);
      continue;
    }
    w.finish_cmd(seq, false, "unexpected opcode");
  }
}

void test_three_stage_shm_handoff() {
  std::vector<MusePpStageSpec> specs;
  std::string err;
  assert(build_pp_stage_specs({"05:00.0", "09:00.0", "86:00.0"}, {14, 24, 14}, 52, {}, false, specs, err));

  PpIpcCoordinator coord;
  assert(coord.init_shm(specs, /*dim=*/16, /*max_batch=*/64, /*max_logit_rows=*/64,
                        /*vocab_size=*/64, /*max_slots=*/48, /*tree_plan_bytes=*/64,
                        /*max_draft_rows=*/16, err,
                        /*tree_meta_bytes=*/128, /*tree_sampling_bytes=*/64,
                        /*tree_summary_bytes=*/32));
  const std::string shm_name = coord.shm_name();

  for (int32_t si = 0; si < 3; ++si) {
    const pid_t pid = ::fork();
    assert(pid >= 0);
    if (pid == 0) run_mock_worker(shm_name, si, false);
    coord.adopt_worker_pid(si, pid);
  }
  assert(coord.wait_all_ready(5000u, err));
  assert(coord.alloc_tap_shm(2u, false, err));
  for (int32_t si = 0; si < 3; ++si) {
    assert(coord.call(si, PpIpcOpcode::ConfigureTaps, 5000u, err));
  }

  for (int32_t buf_idx = 0; buf_idx < 2; ++buf_idx) {
    const int32_t tok = 7 + buf_idx * 5;
    for (int32_t si = 0; si < 3; ++si) {
      auto* c = coord.ctrl(si);
      c->n_tokens = 2u;
      c->int_arg2 = buf_idx;
      c->flags = pp_flag::kWantTaps;
      auto* toks = reinterpret_cast<int32_t*>(coord.slice_base(si) + c->tokens_off);
      toks[0] = tok;
      toks[1] = tok + 1;
      assert(coord.call(si, PpIpcOpcode::RunForward, 5000u, err));
    }
    const auto* c2 = coord.ctrl(2);
    const auto* am = reinterpret_cast<const int32_t*>(coord.slice_base(2) + c2->argmax_off);
    assert(am[0] == tok + 10 + 20);
    assert(c2->meta.df_num_taps == (0x1234 ^ 0x5678));
  }
  // Verify DFlash-2 tree draft + compact IPC payloads round-trip cleanly.
  {
    auto* c2 = coord.ctrl(2);
    c2->n_tree_reqs = 2u;
    assert(coord.call(2, PpIpcOpcode::DFlash2TreeDraft, 5000u, err));
    assert(c2->meta.dflash2_gpu_tree_ready == 1);
    assert(c2->meta.tree_total_rows == 16 && c2->meta.tree_n_splits == 2);
    const auto* meta_in = reinterpret_cast<const uint32_t*>(coord.slice_base(2) + c2->tree_meta_off);
    assert(meta_in[0] == 0xCAFE1234u);
    PpTreeCompactPayload cp{};
    cp.n_streams = 2;
    cp.per_stream_rows = 8;
    cp.keeps[0] = 3;
    cp.paths[1][2] = 5;
    const int32_t compact_stages[2] = {0, 1};
    for (int32_t si : compact_stages) {
      auto* ci = coord.ctrl(si);
      std::memcpy(coord.slice_base(si) + ci->tree_compact_off, &cp, sizeof(cp));
    }
    assert(coord.call_parallel(compact_stages, PpIpcOpcode::KvTreeCompact64, 5000u, err));
    for (int32_t si : compact_stages) {
      assert(coord.ctrl(si)->meta.tree_n_streams == 8);
    }
    // Verify batched ReadEmbed returns all C=4 anchor embeddings in a single RPC.
    {
      auto* c0 = coord.ctrl(0);
      const int32_t batch_toks[4] = {11, 22, 33, 44};
      c0->n_tokens = 4u;
      std::memcpy(coord.slice_base(0) + c0->tokens_off, batch_toks, sizeof(batch_toks));
      assert(coord.call(0, PpIpcOpcode::ReadEmbed, 5000u, err));
      const auto* emb = reinterpret_cast<const float*>(coord.slice_base(0) + c0->embed_f32_off);
      for (int32_t b = 0; b < 4; ++b) {
        assert(emb[b * 16 + 3] == static_cast<float>(batch_toks[b] * 100 + 3));
      }
    }
    // Verify parallel SavePrefixSnapshot, CloneSlot (donor + snapshot), and rollback Evict.
    {
      const int32_t all_stages[3] = {0, 1, 2};
      for (int32_t si : all_stages) {
        auto* ci = coord.ctrl(si);
        ci->slot_id = 3;
        ci->int_arg0 = 512;
        ci->u64_arg0 = 42u;
      }
      assert(coord.call_parallel(all_stages, PpIpcOpcode::SavePrefixSnapshot, 5000u, err));

      // Clone from donor slot 3 -> dst slot 7.
      for (int32_t si : all_stages) {
        auto* ci = coord.ctrl(si);
        ci->slot_id = 7;
        ci->int_arg0 = 3;
        ci->int_arg1 = 512;
        ci->int_arg2 = 1;
        ci->u64_arg0 = 0u;
        ci->flags = 0u;
      }
      assert(coord.call_parallel(all_stages, PpIpcOpcode::CloneSlot, 5000u, err));
      assert(coord.ctrl(2)->meta.slot_df_ctx_pos == 512);
      assert((coord.ctrl(2)->meta.df_synced_mask[0] & (1ull << 7)) != 0ull);

      // Clone from snapshot 42 -> dst slot 7.
      for (int32_t si : all_stages) {
        auto* ci = coord.ctrl(si);
        ci->slot_id = 7;
        ci->int_arg0 = -1;
        ci->int_arg1 = 512;
        ci->int_arg2 = 1;
        ci->u64_arg0 = 42u;
        ci->flags = 1u;
      }
      assert(coord.call_parallel(all_stages, PpIpcOpcode::CloneSlot, 5000u, err));

      // Save & clone prefix exceeding a 2560-token sliding-window ring cap (n_tok = 3021)
      // into two slots, then run a B=2 ResumeSampled (taps_mode=2) batch with kWantTaps.
      for (int32_t si : all_stages) {
        auto* ci = coord.ctrl(si);
        ci->slot_id = 3;
        ci->int_arg0 = 3021;
        ci->u64_arg0 = 43u;
      }
      assert(coord.call_parallel(all_stages, PpIpcOpcode::SavePrefixSnapshot, 5000u, err));
      for (int32_t dst_slot : {7, 8}) {
        for (int32_t si : all_stages) {
          auto* ci = coord.ctrl(si);
          ci->slot_id = dst_slot;
          ci->int_arg0 = -1;
          ci->int_arg1 = 3021;
          ci->int_arg2 = 1;
          ci->u64_arg0 = 43u;
          ci->flags = 1u;
        }
        assert(coord.call_parallel(all_stages, PpIpcOpcode::CloneSlot, 5000u, err));
        assert(coord.ctrl(2)->meta.slot_df_ctx_pos == 3021);
        assert((coord.ctrl(2)->meta.df_synced_mask[0] & (1ull << static_cast<uint32_t>(dst_slot))) != 0ull);
      }
      {
        const int32_t batch_toks[2] = {51, 52};
        const int32_t batch_slots[2] = {7, 8};
        for (int32_t si : all_stages) {
          auto* ci = coord.ctrl(si);
          ci->slot_id = -1;
          ci->n_tokens = 2u;
          ci->n_batch_slots = 2u;
          ci->int_arg2 = 0;
          ci->taps_mode = 2u;  // DFlashTaps::ResumeSampled
          ci->flags = pp_flag::kWantTaps;
          std::memcpy(coord.slice_base(si) + ci->tokens_off, batch_toks, sizeof(batch_toks));
          std::memcpy(coord.slice_base(si) + ci->batch_slots_off, batch_slots, sizeof(batch_slots));
          assert(coord.call(si, PpIpcOpcode::RunForward, 5000u, err));
        }
        const auto* c2_rs = coord.ctrl(2);
        const auto* am_rs = reinterpret_cast<const int32_t*>(coord.slice_base(2) + c2_rs->argmax_off);
        assert(am_rs[0] == 51 + 10 + 20 && am_rs[1] == 52 + 10 + 20);
        assert(c2_rs->meta.df_num_taps == (0x1234 ^ 0x5678));
        assert(c2_rs->meta.slot_df_ctx_pos == 2);
      }
      // Verify batched LinearVerify batch_row_pos wire round-trip (kHasBatchRowPos).
      {
        const int32_t lv_toks[4] = {10, 11, 20, 21};
        const int32_t lv_slots[4] = {7, 7, 8, 8};
        const int32_t lv_rpos[4] = {3021, 3022, 3021, 3022};
        for (int32_t si : all_stages) {
          auto* ci = coord.ctrl(si);
          ci->slot_id = -1;
          ci->n_tokens = 4u;
          ci->n_batch_slots = 4u;
          ci->int_arg2 = 0;
          ci->mode = 3u;  // ForwardMode::LinearVerify
          ci->taps_mode = 0u;
          ci->flags = pp_flag::kWantTaps | pp_flag::kHasBatchRowPos;
          std::memcpy(coord.slice_base(si) + ci->tokens_off, lv_toks, sizeof(lv_toks));
          std::memcpy(coord.slice_base(si) + ci->batch_slots_off, lv_slots, sizeof(lv_slots));
          std::memcpy(coord.slice_base(si) + ci->batch_row_pos_off, lv_rpos, sizeof(lv_rpos));
          assert(coord.call(si, PpIpcOpcode::RunForward, 5000u, err));
        }
        const auto* c2_lv = coord.ctrl(2);
        const auto* am_lv = reinterpret_cast<const int32_t*>(coord.slice_base(2) + c2_lv->argmax_off);
        assert(am_lv[0] == 10 + 30 && am_lv[3] == 21 + 30);
        assert(c2_lv->meta.tree_n_streams == 3021 + 3022);
      }

      // Partial snapshot failure (stage 1 OOM on snap_id=99) reports error and waits all peers.
      for (int32_t si : all_stages) {
        auto* ci = coord.ctrl(si);
        ci->slot_id = 3;
        ci->int_arg0 = 512;
        ci->u64_arg0 = 99u;
      }
      assert(!coord.call_parallel(all_stages, PpIpcOpcode::SavePrefixSnapshot, 5000u, err));
      assert(err.find("snapshot OOM on stage 1") != std::string::npos);
      for (int32_t si : all_stages) coord.ctrl(si)->u64_arg0 = 99u;
      assert(coord.call_parallel(all_stages, PpIpcOpcode::EvictPrefixSnapshot, 5000u, err));
      for (int32_t si : all_stages) assert(coord.ctrl(si)->meta.tree_n_streams == 99);
    }
  }
  // Verify continuous 3-cohort zero-bubble ring matches sequential output token-for-token
  // (B=48 -> [16, 16, 16], 8 rounds = 24 ticks over 3 isolated worker processes).
  {
    const int32_t B = 48;
    const int32_t steps = 8;
    const auto mbs = compute_pp_micro_batches(B, 3);
    assert(mbs.size() == 3u && mbs[0].count == 16 && mbs[1].count == 16 && mbs[2].count == 16);
    std::vector<int32_t> init_toks(static_cast<size_t>(B));
    for (int32_t i = 0; i < B; ++i) init_toks[static_cast<size_t>(i)] = i + 1;
    std::vector<int32_t> seq_out = init_toks;
    for (int32_t i = 0; i < B; ++i) seq_out[static_cast<size_t>(i)] += steps * 30;

    struct Ticket { size_t ci; int32_t round; int slot_idx; };
    struct Edge { std::mutex mu; std::condition_variable cv; std::deque<Ticket> q; bool done = false; };
    struct Cohort { std::mutex mu; std::condition_variable cv; int32_t ready = 0; std::vector<int32_t> cur, snap; };
    std::vector<Edge> edges(2);
    std::vector<Cohort> cohorts(3);
    for (size_t c = 0; c < 3; ++c) {
      cohorts[c].cur.assign(init_toks.begin() + mbs[c].offset,
                            init_toks.begin() + mbs[c].offset + mbs[c].count);
    }
    std::atomic<int64_t> emitted{0};
    auto stage_fn = [&](size_t si) {
      if (si == 0u) {
        for (int32_t r = 0; r < steps; ++r) {
          for (size_t c = 0; c < 3u; ++c) {
            const size_t ti = static_cast<size_t>(r) * 3u + c;
            {
              std::unique_lock<std::mutex> lk(cohorts[c].mu);
              cohorts[c].cv.wait(lk, [&]() { return cohorts[c].ready >= r; });
              cohorts[c].snap = cohorts[c].cur;
            }
            {
              std::unique_lock<std::mutex> lk(edges[0].mu);
              edges[0].cv.wait(lk, [&]() { return edges[0].q.size() < 2u; });
            }
            auto* ctrl0 = coord.ctrl(0);
            ctrl0->n_tokens = static_cast<uint32_t>(cohorts[c].snap.size());
            ctrl0->int_arg2 = static_cast<int32_t>(ti & 1u);
            ctrl0->flags = 0u;
            std::memcpy(coord.slice_base(0) + ctrl0->tokens_off, cohorts[c].snap.data(),
                        cohorts[c].snap.size() * sizeof(int32_t));
            std::string lerr;
            assert(coord.call(0, PpIpcOpcode::RunForward, 5000u, lerr));
            std::lock_guard<std::mutex> lk(edges[0].mu);
            edges[0].q.push_back(Ticket{c, r, static_cast<int>(ti & 1u)});
            edges[0].cv.notify_one();
          }
        }
        std::lock_guard<std::mutex> lk(edges[0].mu);
        edges[0].done = true;
        edges[0].cv.notify_all();
        return;
      }
      const bool is_tail = (si == 2u);
      while (true) {
        Ticket tk{};
        {
          std::unique_lock<std::mutex> lk(edges[si - 1u].mu);
          edges[si - 1u].cv.wait(lk, [&]() { return !edges[si - 1u].q.empty() || edges[si - 1u].done; });
          if (edges[si - 1u].q.empty()) break;
          tk = edges[si - 1u].q.front();
        }
        if (!is_tail) {
          std::unique_lock<std::mutex> lk(edges[si].mu);
          edges[si].cv.wait(lk, [&]() { return edges[si].q.size() < 2u; });
        }
        auto* ci = coord.ctrl(static_cast<int32_t>(si));
        ci->n_tokens = static_cast<uint32_t>(mbs[tk.ci].count);
        ci->int_arg2 = tk.slot_idx;
        ci->flags = 0u;
        std::string lerr;
        assert(coord.call(static_cast<int32_t>(si), PpIpcOpcode::RunForward, 5000u, lerr));
        {
          std::lock_guard<std::mutex> lk(edges[si - 1u].mu);
          edges[si - 1u].q.pop_front();
          edges[si - 1u].cv.notify_one();
        }
        if (!is_tail) {
          std::lock_guard<std::mutex> lk(edges[si].mu);
          edges[si].q.push_back(tk);
          edges[si].cv.notify_one();
        } else {
          const auto* am = reinterpret_cast<const int32_t*>(coord.slice_base(2) + ci->argmax_off);
          std::lock_guard<std::mutex> lk(cohorts[tk.ci].mu);
          cohorts[tk.ci].cur.assign(am, am + mbs[tk.ci].count);
          cohorts[tk.ci].ready = tk.round + 1;
          emitted.fetch_add(mbs[tk.ci].count, std::memory_order_relaxed);
          cohorts[tk.ci].cv.notify_one();
        }
      }
      if (!is_tail) {
        std::lock_guard<std::mutex> lk(edges[si].mu);
        edges[si].done = true;
        edges[si].cv.notify_all();
      }
    };
    std::thread t0(stage_fn, 0u);
    std::thread t1(stage_fn, 1u);
    stage_fn(2u);
    t0.join();
    t1.join();
    assert(emitted.load() == static_cast<int64_t>(B) * steps);
    for (size_t c = 0; c < 3u; ++c) {
      for (int32_t i = 0; i < mbs[c].count; ++i) {
        assert(cohorts[c].cur[static_cast<size_t>(i)] == seq_out[static_cast<size_t>(mbs[c].offset + i)]);
      }
    }
  }
  // Verify slot >= 64 df_synced_mask[1] + RewindSlot on empty-cached_tokens worker.
  {
    auto* c2 = coord.ctrl(2);
    c2->slot_id = 95;
    c2->int_arg0 = 5;
    assert(coord.call(2, PpIpcOpcode::RewindSlot, 5000u, err));
    assert(c2->meta.slot_df_ctx_pos == 7);
    assert(((c2->meta.df_synced_mask[1] >> (95u - 64u)) & 1ull) == 1ull);
    c2->int_arg0 = 99;
    assert(!coord.call(2, PpIpcOpcode::RewindSlot, 5000u, err));
  }
  // Verify call_parallel rejects duplicate or out-of-range stage IDs before dispatch.
  {
    const int32_t dup_stages[2] = {0, 0};
    assert(!coord.call_parallel(dup_stages, PpIpcOpcode::CompactTreeKv, 5000u, err));
    assert(err.find("duplicate") != std::string::npos);
    const int32_t neg_stages[2] = {-1, 1};
    assert(!coord.call_parallel(neg_stages, PpIpcOpcode::CompactTreeKv, 5000u, err));
    assert(err.find("out of range") != std::string::npos);
    const int32_t oob_stages[2] = {0, 3};
    assert(!coord.call_parallel(oob_stages, PpIpcOpcode::CompactTreeKv, 5000u, err));
    assert(err.find("out of range") != std::string::npos);
  }
  coord.shutdown();
  assert(!coord.active());
}

void test_worker_crash_detection() {
  std::vector<MusePpStageSpec> specs;
  std::string err;
  assert(build_pp_stage_specs({"05:00.0", "09:00.0"}, {26, 26}, 52, {}, false, specs, err));

  PpIpcCoordinator coord;
  assert(coord.init_shm(specs, 16, 4, 4, 32, 2, 64, 4, err));
  const std::string shm_name = coord.shm_name();
  for (int32_t si = 0; si < 2; ++si) {
    const pid_t pid = ::fork();
    assert(pid >= 0);
    if (pid == 0) run_mock_worker(shm_name, si, si == 1);
    coord.adopt_worker_pid(si, pid);
  }
  assert(coord.wait_all_ready(5000u, err));
  coord.ctrl(1)->n_tokens = 1u;
  const bool ok = coord.call(1, PpIpcOpcode::RunForward, 5000u, err);
  assert(!ok);
  assert(err.find("exit code 42") != std::string::npos);
  coord.shutdown();
}

void test_chained_step() {
  constexpr int32_t kStages = 5, kDim = 16, kRows = 16;
  std::vector<MusePpStageSpec> specs;
  std::string err;
  assert(build_pp_stage_specs({"01:00.0", "02:00.0", "03:00.0", "04:00.0", "05:00.0"},
                              {11, 11, 11, 11, 8}, 52, {}, false, specs, err));
  PpIpcCoordinator coord;
  assert(coord.init_shm(specs, kDim, kRows, 4, 32, 2, 64, 4, err));
  assert(coord.alloc_tap_shm(kStages - 1, /*need_f32=*/true, err, kRows));
  const std::string shm_name = coord.shm_name();
  for (int32_t si = 0; si < kStages; ++si) {
    const pid_t pid = ::fork();
    assert(pid >= 0);
    if (pid == 0) run_mock_worker(shm_name, si, false);
    coord.adopt_worker_pid(si, pid);
  }
  assert(coord.wait_all_ready(5000u, err));
  std::vector<int32_t> all(kStages);
  std::iota(all.begin(), all.end(), 0);
  // `bad_stage` misbehaves as `how` says; -1 runs a clean step.
  const auto step = [&](int32_t value, int32_t rows, int32_t pieces, int32_t bad_stage, int32_t how) {
    const uint32_t seq = PpChain::begin(*coord.header());
    for (int32_t si = 0; si < kStages; ++si) {
      auto* c = coord.ctrl(si);
      c->flags = pp_flag::kChainedStep;
      c->n_tokens = static_cast<uint32_t>(rows);
      c->hop_rows = static_cast<uint32_t>((rows + pieces - 1) / pieces);
      c->tap_stage_mask = (1u << (kStages - 1)) - 1u;
      c->in_edge_seq = si > 0 ? seq : 0u;
      c->out_edge_seq = si + 1 < kStages ? seq : 0u;
      c->int_arg0 = si == bad_stage ? how : 0;
      c->int_arg1 = value;
    }
    err.clear();
    return coord.call_parallel(all, PpIpcOpcode::RunForward, 20000u, err, /*chained=*/true);
  };
  // Back-to-back steps with changing values, row counts and piece counts: nothing stale ever arrives.
  for (int32_t i = 0; i < 300; ++i) {
    if (!step(i, 1 + (i * 7) % kRows, 1 + i % 5, -1, 0)) {
      std::fprintf(stderr, "chained step %d failed: %s\n", i, err.c_str());
      assert(false);
    }
  }
  // A stage that fails partway releases everyone at once, and the next step is clean again.
  const auto t0 = std::chrono::steady_clock::now();
  assert(!step(7, kRows, 4, /*bad_stage=*/2, /*how=*/1));
  assert(err.find("mock stage failure") != std::string::npos || err.find("canceled") != std::string::npos);
  assert(step(8, kRows, 4, -1, 0));
  // A stage that dies partway does the same: no peer waits for the 20 s timeout.
  assert(!step(9, kRows, 4, /*bad_stage=*/2, /*how=*/2));
  assert(err.find("exit code 43") != std::string::npos);
  assert(std::chrono::steady_clock::now() - t0 < std::chrono::seconds(5));
  coord.shutdown();
}

}  // namespace

void test_region_outlives_its_name() {
  const std::string name = "/annul_t_" + std::to_string(static_cast<long>(::getpid()));
  std::string err;
  PpShmRegion mine, theirs, late;
  assert(mine.create(name, 4096u, err) && theirs.open_existing(name, err));
  mine.drop_name();
  mine.data()[7] = 42;
  assert(theirs.data()[7] == 42 && mine.name() == name && !late.open_existing(name, err));
}

int main() {
  test_region_outlives_its_name();
  test_bdf_parsing();
  test_cuda_spawn_validation();
  test_three_stage_shm_handoff();
  test_worker_crash_detection();
  test_chained_step();
  std::puts("[PASS] muse_pp_ipc_test");
  return 0;
}
