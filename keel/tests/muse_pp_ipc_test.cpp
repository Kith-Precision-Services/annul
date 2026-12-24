// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors

#include "kps/keel/muse_pp_ipc.hpp"

#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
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
#if defined(__linux__)
  int32_t ord = -1;
  std::string err;
  assert(!resolve_pci_bdf_to_ze_ordinal("00ff:ff:1f.7", ord, err));
  assert(!err.empty());
#endif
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
    if (op == PpIpcOpcode::ConfigureTaps) {
      const bool ok = w.ensure_tap_shm(err);
      w.finish_cmd(seq, ok, err);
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
        am[0] = static_cast<int32_t>(buf[0]);
        c->meta.n_out_argmax = 1u;
        if (c->flags & pp_flag::kWantTaps) {
          if (!w.ensure_tap_shm(err)) {
            w.finish_cmd(seq, false, err);
            continue;
          }
          const auto* tap_in = reinterpret_cast<const uint16_t*>(w.edge_tap16(stage_idx - 1, buf_idx));
          c->meta.df_num_taps = static_cast<int32_t>(tap_in[0] ^ tap_in[1]);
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
  assert(coord.init_shm(specs, /*dim=*/16, /*max_batch=*/8, /*max_logit_rows=*/16,
                        /*vocab_size=*/64, /*max_slots=*/4, /*tree_plan_bytes=*/64,
                        /*max_draft_rows=*/16, err));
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

}  // namespace

int main() {
  test_bdf_parsing();
  test_three_stage_shm_handoff();
  test_worker_crash_detection();
  std::puts("[PASS] muse_pp_ipc_test");
  return 0;
}
