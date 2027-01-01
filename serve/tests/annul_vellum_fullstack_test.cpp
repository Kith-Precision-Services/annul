// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// Full-stack host ASan+UBSan loopback test wiring clean-room
// `annul_vellum_peer` + clean-room `annul_vellum_executor` + `VellumHipEngine`
// across a real POSIX `socketpair(AF_UNIX, SOCK_STREAM)` and a real private
// `0600` 4-slot `MappedVerifyRows` file (zero donor symbols, zero llama/ggml/Strata).
//
// Verifies:
//   1. Real `VellumHipEngine` (4-visit SWA+Global, ShortConv4, RelPos, Sink, Gate,
//      padded-down MXFP4 MoE + 3-layer DSpark Block-8) inside `VellumExecutorSession`:
//      2-way `Kind::multi_draft` (batched `dspark_draft_many(K=2)`) + `Kind::ready_prefix_pull`
//      in ONE unified `VellumMixedFrame`, 4-slot `0600` `MappedVerifyRows`, `Kind::keep`
//      partial settlement, `Kind::park_request` cache hit, monotonic `scope_id` LRU eviction,
//      and `Kind::done` wipe.
//   2. End-to-end `annul_vellum_peer::generate_turn` (2 concurrent threads joining via
//      `WideMultiDraftCohort`) <-> `VellumExecutorSession` across real `socketpair` +
//      `0600` 4-slot `MappedVerifyRows`, verifying Leviathan speculative acceptance,
//      `NativeInklingConstraintOwner` (including control-token decoy masking inside JSON),
//      `VellumStreamParser` tool-call extraction, `park_request` cache reuse (`cached > 0`),
//      and `done` wipe (`cached == 0`).

#define ANNUL_VELLUM_PEER_NO_MAIN 1
#include "../src/annul_vellum_peer.cpp"

#define ANNUL_VELLUM_EXECUTOR_NO_MAIN 1
#include "../src/annul_vellum_executor.cpp"

#include <fcntl.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <random>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace {

namespace peer = kps::serve::vellum_peer;
namespace exec = kps::serve::vellum_exec;
using kps::keel::VellumArchConfig;
using kps::keel::VellumDSparkBatchRequest;
using kps::keel::VellumDSparkBatchResult;
using kps::keel::VellumDSparkConfig;
using kps::keel::VellumForwardOutput;
using kps::keel::VellumHipBackend;
using kps::keel::VellumHipDeviceInfo;
using kps::keel::VellumHipEngine;
using kps::keel::VellumHipInitOptions;
using kps::keel::tq_kv::VellumKvQuantMode;
using kps::keel::VellumMixedFrame;
using kps::keel::VellumQuantFormat;
using kps::keel::VellumSlotState;
using kps::keel::VellumSyntheticModelSpec;
using kps::keel::quant::f32_to_bf16;
using kps::keel::quant_row_bytes;

// ---------------------------------------------------------------------------
// Real POSIX socketpair + private 0600 4-slot MappedVerifyRows RAII fixtures
// ---------------------------------------------------------------------------

struct SocketTapePair {
  FILE* client_in{nullptr};
  FILE* client_out{nullptr};
  FILE* server_in{nullptr};
  FILE* server_out{nullptr};

  SocketTapePair() {
    int sv[2]{-1, -1};
    assert(::socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0);
    const int c_rd = ::dup(sv[0]);
    const int s_rd = ::dup(sv[1]);
    assert(c_rd >= 0 && s_rd >= 0);
    client_in = ::fdopen(c_rd, "rb");
    client_out = ::fdopen(sv[0], "wb");
    server_in = ::fdopen(s_rd, "rb");
    server_out = ::fdopen(sv[1], "wb");
    assert(client_in && client_out && server_in && server_out);
  }

  ~SocketTapePair() {
    if (client_out) std::fclose(client_out);
    if (client_in) std::fclose(client_in);
    if (server_out) std::fclose(server_out);
    if (server_in) std::fclose(server_in);
  }

  SocketTapePair(const SocketTapePair&) = delete;
  SocketTapePair& operator=(const SocketTapePair&) = delete;
};

struct MappedScratchFile {
  std::string path;

  explicit MappedScratchFile(uint32_t slots, const char* tag) {
    assert(slots >= 1u && slots <= exec::kMaxManagedLanes);
    path = "/tmp/annul_fullstack_mapped_" + std::string(tag) + "_" +
           std::to_string(static_cast<long>(::getpid())) + ".bin";
    ::unlink(path.c_str());
    const int fd = ::open(path.c_str(), O_RDWR | O_CREAT | O_EXCL | O_CLOEXEC, 0600);
    assert(fd >= 0);
    assert(::fchmod(fd, 0600) == 0);
    const off_t total = static_cast<off_t>(static_cast<size_t>(slots) * exec::MappedVerifyRows::bytes);
    assert(::ftruncate(fd, total) == 0);
    ::close(fd);
  }

  ~MappedScratchFile() {
    if (!path.empty()) ::unlink(path.c_str());
  }

  MappedScratchFile(const MappedScratchFile&) = delete;
  MappedScratchFile& operator=(const MappedScratchFile&) = delete;
};

// ---------------------------------------------------------------------------
// Test 1: Real VellumHipEngine + VellumExecutorSession over socketpair +
//         0600 4-slot MappedVerifyRows (2-way multi_draft + ready_prefix_pull
//         + park_request + monotonic scope_id LRU eviction + done wipe)
// ---------------------------------------------------------------------------

struct TinyVellumWorld {
  VellumSyntheticModelSpec model{};
  kps::keel::hip_dspark::DSparkWeightsView dspark{};

  std::vector<uint16_t> token_embd;
  std::vector<float> token_embd_norm;
  std::vector<float> output_norm;
  std::vector<uint16_t> output_weight;
  struct LayerBufs {
    std::vector<float> attn_norm, rel_bias, sink_logits, k_conv, v_conv, post_attn_conv, ffn_norm,
        router_bias, post_ffn_conv;
    std::vector<uint16_t> w_q, w_k, w_v, w_gate, w_o, w_rel, w_router;
    std::vector<uint8_t> gu_exps, dn_exps;
  };
  std::array<LayerBufs, 2> lbufs{};

  std::vector<float> mask_embed, ds_final_norm, ds_ctx_norm, ds_markov_bias;
  std::vector<uint16_t> ds_ctx_fc, ds_markov_in, ds_markov_h, ds_markov_out;
  struct DsLayerBufs {
    std::vector<uint16_t> w_qkv, w_o, w_gate, w_up, w_down;
    std::vector<float> attn_norm, ffn_norm, q_norm, k_norm;
  };
  std::array<DsLayerBufs, 3> ds_layers{};

  void build(uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-0.2f, 0.2f);
    auto fill_bf16 = [&](std::vector<uint16_t>& v, size_t n, float sc = 1.0f) {
      v.resize(n);
      for (uint16_t& x : v) x = f32_to_bf16(dist(rng) * sc);
    };
    auto fill_f32 = [&](std::vector<float>& v, size_t n, float base, float sc) {
      v.resize(n);
      for (float& x : v) x = base + dist(rng) * sc;
    };

    model.arch.n_phys_layers = 2;
    model.arch.n_visits = 4;
    model.arch.hidden = 32;
    model.arch.inter = 24;
    model.arch.stored_down_inter = 32;
    model.arch.n_experts = 8;
    model.arch.top_k = 2;
    model.arch.n_q_heads = 6;
    model.arch.n_kv_heads = 2;
    model.arch.head_dim = 8;
    model.arch.d_rel = 4;
    model.arch.rel_extent = 32;
    model.arch.swa_window = 64;
    model.arch.swa_ring = 128;
    model.arch.vocab_size = 64;
    model.arch.route_scale = 8.0f;
    model.arch.mixa_padded_down = true;
    model.visit_to_phys = {0, 1, 0, 1};

    const int32_t D = model.arch.hidden;
    const int32_t H = model.arch.n_q_heads;
    const int32_t KV = model.arch.n_kv_heads;
    const int32_t hd = model.arch.head_dim;
    const int32_t E = model.arch.n_experts;
    const int32_t inter = model.arch.inter;
    const int32_t stored_dn = model.arch.stored_down_inter;

    fill_bf16(token_embd, static_cast<size_t>(model.arch.vocab_size * D));
    fill_f32(token_embd_norm, static_cast<size_t>(D), 1.0f, 0.1f);
    fill_f32(output_norm, static_cast<size_t>(D), 1.0f, 0.1f);
    fill_bf16(output_weight, static_cast<size_t>(model.arch.vocab_size * D));

    model.token_embd_bf16 = token_embd.data();
    model.token_embd_norm = token_embd_norm.data();
    model.output_norm = output_norm.data();
    model.output_weight = output_weight.data();
    model.output_fmt = VellumQuantFormat::BF16;

    model.layers.resize(2);
    for (size_t l = 0; l < 2; ++l) {
      auto& b = lbufs[l];
      auto& ls = model.layers[l];
      ls.is_swa = (l == 0);
      ls.gu_fmt = VellumQuantFormat::MXFP4;
      ls.dn_fmt = VellumQuantFormat::MXFP4;
      fill_f32(b.attn_norm, static_cast<size_t>(D), 1.0f, 0.1f);
      fill_bf16(b.w_q, static_cast<size_t>(H * hd * D), 0.4f);
      fill_bf16(b.w_k, static_cast<size_t>(KV * hd * D), 0.4f);
      fill_bf16(b.w_v, static_cast<size_t>(KV * hd * D), 0.4f);
      fill_bf16(b.w_gate, static_cast<size_t>(H * hd * D), 0.4f);
      fill_bf16(b.w_o, static_cast<size_t>(D * H * hd), 0.4f);
      fill_bf16(b.w_rel, static_cast<size_t>(H * model.arch.d_rel * D), 0.4f);
      fill_f32(b.rel_bias, static_cast<size_t>(model.arch.rel_extent * model.arch.d_rel), 0.0f, 0.2f);
      fill_f32(b.sink_logits, static_cast<size_t>(H), 0.0f, 0.3f);
      fill_f32(b.k_conv, static_cast<size_t>(KV * hd * 4), 0.25f, 0.1f);
      fill_f32(b.v_conv, static_cast<size_t>(KV * hd * 4), 0.25f, 0.1f);
      fill_f32(b.post_attn_conv, static_cast<size_t>(D * 4), 0.25f, 0.1f);
      fill_f32(b.ffn_norm, static_cast<size_t>(D), 1.0f, 0.1f);
      fill_bf16(b.w_router, static_cast<size_t>(E * D), 0.5f);
      fill_f32(b.router_bias, static_cast<size_t>(E), 0.0f, 0.1f);
      fill_f32(b.post_ffn_conv, static_cast<size_t>(D * 4), 0.25f, 0.1f);

      const size_t gu_row_b = quant_row_bytes(ls.gu_fmt, static_cast<size_t>(D));
      const size_t dn_row_b = quant_row_bytes(ls.dn_fmt, static_cast<size_t>(stored_dn));
      ls.gu_expert_stride = static_cast<size_t>(2 * inter) * gu_row_b;
      ls.dn_expert_stride = static_cast<size_t>(D) * dn_row_b;
      b.gu_exps.resize(static_cast<size_t>(E) * ls.gu_expert_stride);
      b.dn_exps.resize(static_cast<size_t>(E) * ls.dn_expert_stride);
      for (size_t i = 0; i < b.gu_exps.size(); ++i) b.gu_exps[i] = static_cast<uint8_t>(rng() & 0xffu);
      for (size_t i = 0; i < b.dn_exps.size(); ++i) b.dn_exps[i] = static_cast<uint8_t>(rng() & 0xffu);
      for (size_t blk = 0; blk < b.gu_exps.size(); blk += 17u) b.gu_exps[blk] = 122u;
      for (size_t blk = 0; blk < b.dn_exps.size(); blk += 17u) b.dn_exps[blk] = 122u;

      ls.attn_norm = b.attn_norm.data();
      ls.w_q = b.w_q.data();
      ls.w_k = b.w_k.data();
      ls.w_v = b.w_v.data();
      ls.w_gate = b.w_gate.data();
      ls.w_o = b.w_o.data();
      ls.w_rel = b.w_rel.data();
      ls.rel_bias = b.rel_bias.data();
      ls.sink_logits = b.sink_logits.data();
      ls.k_conv = b.k_conv.data();
      ls.v_conv = b.v_conv.data();
      ls.post_attn_conv = b.post_attn_conv.data();
      ls.ffn_norm = b.ffn_norm.data();
      ls.w_router = b.w_router.data();
      ls.router_bias = b.router_bias.data();
      ls.gu_exps = b.gu_exps.data();
      ls.dn_exps = b.dn_exps.data();
      ls.post_ffn_conv = b.post_ffn_conv.data();
    }

    dspark.cfg.n_layers = 3;
    dspark.cfg.hidden = D;
    dspark.cfg.inter = 48;
    dspark.cfg.n_q_heads = H;
    dspark.cfg.n_kv_heads = KV;
    dspark.cfg.head_dim = hd;
    dspark.cfg.block_size = 8;
    dspark.cfg.markov_rank = 16;
    dspark.cfg.swa_window = 32;
    dspark.cfg.tap_visits = {0, 1, 2, 3};
    dspark.cfg.layer_is_swa = {true, false, true};
    dspark.vocab_size = model.arch.vocab_size;
    dspark.rms_eps = 1e-6f;
    dspark.split_kv_threshold = 32;
    dspark.embed_bf16 = token_embd.data();
    dspark.unembed_bf16 = output_weight.data();

    fill_f32(mask_embed, static_cast<size_t>(D), 0.0f, 0.3f);
    fill_f32(ds_final_norm, static_cast<size_t>(D), 1.0f, 0.1f);
    fill_bf16(ds_ctx_fc, static_cast<size_t>(D * 4 * D), 0.4f);
    fill_f32(ds_ctx_norm, static_cast<size_t>(D), 1.0f, 0.1f);
    dspark.mask_embed = mask_embed.data();
    dspark.final_norm = ds_final_norm.data();
    dspark.ctx_fc_bf16 = ds_ctx_fc.data();
    dspark.ctx_norm = ds_ctx_norm.data();

    for (size_t l = 0; l < 3; ++l) {
      auto& dl = ds_layers[l];
      fill_bf16(dl.w_qkv, static_cast<size_t>((H + 2 * KV) * hd * D), 0.4f);
      fill_bf16(dl.w_o, static_cast<size_t>(D * H * hd), 0.4f);
      fill_bf16(dl.w_gate, static_cast<size_t>(dspark.cfg.inter * D), 0.4f);
      fill_bf16(dl.w_up, static_cast<size_t>(dspark.cfg.inter * D), 0.4f);
      fill_bf16(dl.w_down, static_cast<size_t>(D * dspark.cfg.inter), 0.4f);
      fill_f32(dl.attn_norm, static_cast<size_t>(D), 1.0f, 0.1f);
      fill_f32(dl.ffn_norm, static_cast<size_t>(D), 1.0f, 0.1f);
      fill_f32(dl.q_norm, static_cast<size_t>(hd), 1.0f, 0.1f);
      fill_f32(dl.k_norm, static_cast<size_t>(hd), 1.0f, 0.1f);
      auto& lw = dspark.layers[l];
      lw.w_qkv = dl.w_qkv.data();
      lw.w_o = dl.w_o.data();
      lw.w_gate = dl.w_gate.data();
      lw.w_up = dl.w_up.data();
      lw.w_down = dl.w_down.data();
      lw.attn_norm = dl.attn_norm.data();
      lw.ffn_norm = dl.ffn_norm.data();
      lw.q_norm = dl.q_norm.data();
      lw.k_norm = dl.k_norm.data();
    }

    const int32_t R = dspark.cfg.markov_rank;
    fill_bf16(ds_markov_in, static_cast<size_t>(R * D), 0.4f);
    fill_bf16(ds_markov_h, static_cast<size_t>(R * R), 0.4f);
    fill_f32(ds_markov_bias, static_cast<size_t>(R), 0.0f, 0.1f);
    fill_bf16(ds_markov_out, static_cast<size_t>(D * R), 0.4f);
    dspark.markov_in_bf16 = ds_markov_in.data();
    dspark.markov_h_bf16 = ds_markov_h.data();
    dspark.markov_bias = ds_markov_bias.data();
    dspark.markov_out_bf16 = ds_markov_out.data();
  }
};

void test_hip_engine_executor_mixed_multi_draft_lru() {
  TinyVellumWorld world;
  world.build(20261207u);

  VellumHipInitOptions init_opts{};
  init_opts.max_slots = 3;
  init_opts.max_ctx_per_slot = 512;
  init_opts.kv_page_tokens = 64;
  init_opts.swa_ring_tokens = 128;

  VellumHipEngine engine;
  std::string err;
  assert(engine.init(init_opts, err));
  assert(engine.load_synthetic_model(world.model, err));
  assert(engine.load_synthetic_dspark(world.dspark, 512, err));
  assert(engine.dspark_ready());

  MappedScratchFile scratch(4u, "engine");
  SocketTapePair sock;

  exec::ExecutorConfig cfg;
  cfg.lanes = 3u;
  cfg.capacity = 512;
  cfg.prefill_width = 256;
  cfg.draw_limit = 64;
  cfg.proposal_limit = 2;
  cfg.enable_cache = true;
  cfg.allow_cold_in_cache = true;
  cfg.enable_dspark = true;
  cfg.sampled_proposals = true;
  cfg.ready_prefix = false;
  cfg.mixed_gpu_frame = true;
  cfg.join_settle = true;
  cfg.allow_mixed_draft = true;
  cfg.signed_cache = true;
  cfg.managed = true;
  cfg.mixed_slice_rows = 256u;
  cfg.mapped_rows_path = scratch.path;

  exec::VellumExecutorSession session(engine, cfg);
  std::thread exec_thread([&] {
    const int rc = session.run(sock.server_in, sock.server_out);
    assert(rc == 0);
  });

  exec::MappedVerifyRows client_mapped(false, scratch.path.c_str());
  assert(client_mapped && client_mapped.slots() == 4u);

  const size_t V = static_cast<size_t>(engine.arch().vocab_size);
  auto send_cache_prompt = [&](uint64_t req_id, uint32_t lane, uint64_t scope,
                               const std::vector<int32_t>& toks) -> int32_t {
    const auto addr = exec::encode_cache_address({lane, scope});
    std::vector<int32_t> payload(addr.begin(), addr.end());
    payload.insert(payload.end(), toks.begin(), toks.end());
    exec::write_frame(sock.client_out, exec::Kind::cache_prompt, payload.data(), payload.size(),
                      req_id);
    const auto info = exec::read_frame<int32_t>(
        sock.client_in, exec::read_header(sock.client_in, req_id), exec::Kind::cache_info, 1u);
    assert(info.size() == 1u);
    return info[0];
  };

  auto prefill_and_start = [&](uint64_t req_id, const std::vector<int32_t>& toks, size_t reused) {
    if (toks.size() > reused + 1u) {
      exec::write_frame(sock.client_out, exec::Kind::prefill_more, toks.data() + reused,
                        toks.size() - 1u - reused, req_id);
      (void)exec::read_frame<uint8_t>(sock.client_in, exec::read_header(sock.client_in, req_id),
                                      exec::Kind::prefix_ready, 0u);
    }
    exec::write_frame(sock.client_out, exec::Kind::prefill_last, &toks.back(), 1u, req_id);
    const auto logits = exec::read_frame<float>(
        sock.client_in, exec::read_header(sock.client_in, req_id), exec::Kind::logits, V);
    assert(logits.size() == V);
    for (float x : logits) assert(std::isfinite(x));
    return logits;
  };

  // 1. Verify 4-word managed mixed_gpu_frame Kind::ready handshake.
  {
    const auto ready = exec::read_frame<int32_t>(
        sock.client_in, exec::read_header(sock.client_in, exec::kDefaultRequestId),
        exec::Kind::ready, 4u);
    assert(ready.size() == 4u);
    assert(ready[0] == 512 - 64);
    assert(ready[1] == 3);
    assert(ready[2] == 64);
    assert(ready[3] == exec::kMixedGpuFrameVersion);
  }

  // 2. Admit 2 decoders (req 101 on lane 1, req 102 on lane 2) + 1 cold prefiller (req 103 on lane 3).
  std::vector<int32_t> p1(16), p2(20), p3(260);
  for (size_t i = 0; i < p1.size(); ++i) p1[i] = static_cast<int32_t>((i * 5 + 3) % 64);
  for (size_t i = 0; i < p2.size(); ++i) p2[i] = static_cast<int32_t>((i * 7 + 11) % 64);
  for (size_t i = 0; i < p3.size(); ++i) p3[i] = static_cast<int32_t>((i * 11 + 1) % 64);

  assert(send_cache_prompt(101, 1u, 0xAAA1ULL, p1) == 0);
  (void)prefill_and_start(101, p1, 0u);

  assert(send_cache_prompt(102, 2u, 0xBBB2ULL, p2) == 0);
  (void)prefill_and_start(102, p2, 0u);

  assert(send_cache_prompt(103, 3u, 0xCCC3ULL, p3) == 0);
  {
    // Open mixed GPU frame offer [0, 256) on req 103 via Kind::ready_prefix_pull.
    const std::array<uint32_t, 2> offer{0u, 256u};
    exec::write_frame(sock.client_out, exec::Kind::ready_prefix_pull, offer.data(), offer.size(),
                      103);
    const auto cur = exec::read_frame<uint32_t>(
        sock.client_in, exec::read_header(sock.client_in, 103), exec::Kind::ready_prefix_cursor, 1u);
    assert(cur.size() == 1u && cur[0] == 0u);
  }

  // 3. Issue 2-way Kind::multi_draft (req 101 + req 102). Executor batches dspark_draft_many(K=2)
  //    AND piggybacks req 103's 256-row prefill slice in ONE VellumMixedFrame, publishing both
  //    decoders' verify rows into slots 0 & 1 of the 0600 4-slot MappedVerifyRows file!
  {
    const std::array<exec::CohortToken, 2> batch{
        exec::CohortToken{101, 7, 0u},
        exec::CohortToken{102, 13, 0u},
    };
    exec::write_frame(sock.client_out, exec::Kind::multi_draft, batch.data(), batch.size(), 101);

    for (uint32_t idx = 0; idx < 2u; ++idx) {
      const uint64_t rid = batch[idx].request_id;
      const auto props = exec::read_frame<int32_t>(
          sock.client_in, exec::read_header(sock.client_in, rid), exec::Kind::sampled_proposals, 7u);
      assert(props.size() == 2u);
      for (size_t r = 0; r < props.size(); ++r) {
        assert(props[r] >= 0 && props[r] < static_cast<int32_t>(V));
        const auto sup = exec::read_frame<exec::ProposalMass>(
            sock.client_in, exec::read_header(sock.client_in, rid), exec::Kind::proposal_support,
            exec::kMaxProposalSupport);
        double mass_sum = 0.0;
        bool has_prop = false;
        for (const auto& m : sup) {
          mass_sum += static_cast<double>(m.probability);
          if (m.token == props[r]) has_prop = true;
        }
        assert(has_prop && std::abs(mass_sum - 1.0) < 1e-5);
      }
      const auto ref = exec::read_frame<uint64_t>(
          sock.client_in, exec::read_header(sock.client_in, rid), exec::Kind::mapped_verify_rows, 2u);
      assert(ref.size() == 2u && ref[1] == idx);
      const auto view = client_mapped.view_slot(idx, rid, ref[0], (props.size() + 1u) * V);
      assert(view.size() == 3u * V);
      for (float x : view) assert(std::isfinite(x));
    }
  }

  // 4. Poll req 103's Kind::ready_prefix_pull -> must observe cursor advanced to 256 by mixed frame!
  {
    const std::array<uint32_t, 2> poll_req{0u, 256u};
    exec::write_frame(sock.client_out, exec::Kind::ready_prefix_pull, poll_req.data(),
                      poll_req.size(), 103);
    const auto cur = exec::read_frame<uint32_t>(
        sock.client_in, exec::read_header(sock.client_in, 103), exec::Kind::ready_prefix_cursor, 1u);
    assert(cur.size() == 1u && cur[0] == 256u);
  }

  // 5. Settle partial accept on req 101 (keep=1) and req 102 (keep=2) via Kind::keep.
  for (auto [rid, keep] : std::array<std::pair<uint64_t, int32_t>, 2>{{{101, 1}, {102, 2}}}) {
    exec::write_frame(sock.client_out, exec::Kind::keep, &keep, 1u, rid);
    (void)exec::read_frame<uint8_t>(sock.client_in, exec::read_header(sock.client_in, rid),
                                    exec::Kind::settled, 0u);
  }

  // Finish req 103's remaining 4 tokens (3 prefill_more + 1 prefill_last) and park all 3 scopes.
  (void)prefill_and_start(103, p3, 256u);
  for (uint64_t rid : {101ULL, 102ULL, 103ULL}) {
    exec::write_empty(sock.client_out, exec::Kind::park_request, rid);
    (void)exec::read_frame<uint8_t>(sock.client_in, exec::read_header(sock.client_in, rid),
                                    exec::Kind::released, 0u);
  }

  // 6. Auto-LRU cache hit on scope 0xAAA1 (lane=0) -> hits slot 0 with 15 reused tokens and bumps LRU!
  const uint64_t slot0_scope_before_hit = session.slot_scope_id(0u);
  const uint64_t slot1_scope_before_evict = session.slot_scope_id(1u);
  std::vector<int32_t> p1_ret = p1;
  p1_ret.back() = (p1_ret.back() + 1) % 64;
  p1_ret.push_back(42);
  const int32_t reused_hit = send_cache_prompt(104, 0u, 0xAAA1ULL, p1_ret);
  assert(reused_hit == 15);
  assert(session.slot_scope_id(0u) == slot0_scope_before_hit);
  (void)prefill_and_start(104, p1_ret, 15u);
  exec::write_empty(sock.client_out, exec::Kind::park_request, 104);
  (void)exec::read_frame<uint8_t>(sock.client_in, exec::read_header(sock.client_in, 104),
                                  exec::Kind::released, 0u);

  // 7. Brand-new scope 0xDDD4 with lane=0 -> MUST evict LRU slot 1 (scope 0xBBB2) with strictly
  //    monotonic scope_id > slot1_scope_before_evict, then Kind::done MUST wipe slot 1!
  std::vector<int32_t> p4(12, 9);
  const int32_t reused_evict = send_cache_prompt(105, 0u, 0xDDD4ULL, p4);
  assert(reused_evict == 0);
  const uint64_t slot1_scope_after_evict = session.slot_scope_id(1u);
  assert(slot1_scope_after_evict > slot1_scope_before_evict);
  (void)prefill_and_start(105, p4, 0u);
  exec::write_empty(sock.client_out, exec::Kind::done, 105);
  (void)exec::read_frame<uint8_t>(sock.client_in, exec::read_header(sock.client_in, 105),
                                  exec::Kind::released, 0u);

  // Verify slot 1 was wiped with a strictly higher monotonic scope_id, while slots 0 & 2 stay parked.
  assert(!session.slot_parked(1u));
  assert(session.slot_scope_id(1u) > slot1_scope_after_evict);
  assert(engine.slot_state(1).seq_len == 0);
  assert(session.slot_parked(0u) && session.slot_parked_scope(0u) == 0xAAA1ULL);
  assert(session.slot_parked(2u) && session.slot_parked_scope(2u) == 0xCCC3ULL);

  // Clean shutdown.
  exec::write_empty(sock.client_out, exec::Kind::shutdown, exec::kDefaultRequestId);
  (void)exec::read_frame<uint8_t>(
      sock.client_in, exec::read_header(sock.client_in, exec::kDefaultRequestId), exec::Kind::closed,
      0u);
  exec_thread.join();

  const auto& st = session.stats();
  assert(st.batched_dspark_calls >= 1u);
  assert(st.multi_draft_calls >= 1u);
  assert(st.mixed_gpu_frames >= 1u);
  assert(st.mixed_prefill_rows >= 256u);
  assert(st.mapped_verify_publishes >= 2u);
  assert(st.cache_hits >= 1u);
  assert(st.cache_evictions >= 1u);
  assert(st.park_releases >= 4u);
  assert(st.done_wipes >= 1u);

  std::cout << "FULLSTACK_ENGINE_EXECUTOR_PASS multi_draft=" << st.multi_draft_calls
            << " batched_dspark=" << st.batched_dspark_calls
            << " mixed_rows=" << st.mixed_prefill_rows
            << " mapped_pub=" << st.mapped_verify_publishes
            << " cache_hits=" << st.cache_hits
            << " lru_evictions=" << st.cache_evictions
            << " done_wipes=" << st.done_wipes << '\n';
}

// ---------------------------------------------------------------------------
// Test 2: Full-stack annul_vellum_peer::generate_turn (2 concurrent threads)
//         <-> annul_vellum_executor::VellumExecutorSession over real socketpair
//         + real 0600 4-slot MappedVerifyRows
// ---------------------------------------------------------------------------

kps::keel::TokenizerTable make_synthetic_inkling_tokenizer() {
  kps::keel::TokenizerTable t;
  t.loaded = true;
  t.model = "gpt2";
  t.pre = "inkling2";

  std::vector<bool> direct(256, false);
  for (int b = '!'; b <= '~'; ++b) direct[static_cast<size_t>(b)] = true;
  for (int b = 0xA1; b <= 0xAC; ++b) direct[static_cast<size_t>(b)] = true;
  for (int b = 0xAE; b <= 0xFF; ++b) direct[static_cast<size_t>(b)] = true;
  auto utf8_of = [](unsigned int cp) {
    std::string s;
    if (cp < 0x80) {
      s.push_back(static_cast<char>(cp));
    } else if (cp < 0x800) {
      s.push_back(static_cast<char>(0xC0 | (cp >> 6)));
      s.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else {
      s.push_back(static_cast<char>(0xE0 | (cp >> 12)));
      s.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
      s.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    }
    return s;
  };
  unsigned int extra = 0;
  for (int b = 0; b < 256; ++b) {
    const auto ub = static_cast<size_t>(b);
    t.tokens.push_back(direct[ub] ? utf8_of(static_cast<unsigned int>(b))
                                  : utf8_of(0x100 + extra));
    t.token_types.push_back(static_cast<uint8_t>(kps::keel::TokenType::Normal));
    if (!direct[ub]) ++extra;
  }
  t.tokens.push_back("ex");
  t.token_types.push_back(static_cast<uint8_t>(kps::keel::TokenType::Normal));
  t.bpe_ranks["e x"] = 0;
  t.n_merges = 1;

  auto add_control = [&](const char* tok_str) -> uint64_t {
    const auto id = static_cast<uint64_t>(t.tokens.size());
    t.tokens.push_back(tok_str);
    t.token_types.push_back(static_cast<uint8_t>(kps::keel::TokenType::Control));
    return id;
  };
  t.pad_id = add_control("<|endoftext|>");
  t.pad_known = true;
  (void)add_control("<|message_user|>");
  (void)add_control("<|message_model|>");
  (void)add_control("<|message_system|>");
  (void)add_control("<|message_tool|>");
  (void)add_control("<|content_text|>");
  (void)add_control("<|content_image|>");
  t.eos_id = add_control("<|content_model_end_sampling|>");
  t.eos_known = true;
  t.eot_id = t.eos_id;
  t.eot_known = true;
  (void)add_control("<|content_thinking|>");
  (void)add_control("<|end_message|>");
  (void)add_control("<|content_xml|>");
  (void)add_control("<|content_invoke_tool_json|>");
  (void)add_control("<|content_invoke_tool_text|>");
  (void)add_control("<|content_tool_error|>");

  t.vocab = t.tokens.size();
  kps::keel::finalize_tokenizer_table(&t);
  assert(t.loaded && t.encode_ready);
  return t;
}

// Deterministic clean-room VellumHipBackend driving a scripted Inkling tool-call
// sequence while exercising slot snapshots, commits, rollbacks, monotonic scope
// fencing, batched dspark_draft_many(K), and high-logit control-token decoys
// inside JSON payloads (verifying native_inkling_tool.hpp hardening live!).
class ScriptedToolBackend final : public VellumHipBackend {
 public:
  ScriptedToolBackend(int32_t vocab_size, std::vector<int32_t> target_seq, int32_t decoy_ctrl_id,
                      bool is_looped = true, bool inkwell_dspark_v2 = false)
      : target_seq_(std::move(target_seq)), decoy_ctrl_id_(decoy_ctrl_id) {
    arch_.vocab_size = vocab_size;
    arch_.vocab_unpadded = vocab_size;
    arch_.vocab_padded = vocab_size;
    arch_.is_looped = is_looped;
    dspark_arch_.is_inkwell_v2 = inkwell_dspark_v2;
    dspark_arch_.vocab_unpadded = vocab_size;
    dspark_arch_.vocab_padded = vocab_size;
  }

  bool init(const VellumHipInitOptions& options, std::string& /*err*/) override {
    opts_ = options;
    slots_.assign(static_cast<size_t>(options.max_slots), SlotBuf{});
    return true;
  }
  bool load_model(std::string_view, std::string&) override { return true; }
  bool load_dspark(std::string_view, std::string&) override { return true; }
  void shutdown() noexcept override { slots_.clear(); }

  const VellumArchConfig& arch() const noexcept override { return arch_; }
  const VellumDSparkConfig& dspark_arch() const noexcept override { return dspark_arch_; }
  const VellumHipDeviceInfo& device_info() const noexcept override { return dev_info_; }
  bool dspark_ready() const noexcept override { return true; }

  bool alloc_slot(int32_t slot, int32_t max_ctx, uint64_t scope_id, std::string& err) override {
    if (slot < 0 || static_cast<size_t>(slot) >= slots_.size() || scope_id == 0) {
      err = "invalid slot or scope";
      return false;
    }
    auto& s = slots_[static_cast<size_t>(slot)];
    s = SlotBuf{};
    s.state.allocated = true;
    s.state.max_ctx = max_ctx;
    s.state.scope_id = scope_id;
    return true;
  }

  bool reset_slot(int32_t slot, uint64_t new_scope_id, std::string& err) override {
    if (slot < 0 || static_cast<size_t>(slot) >= slots_.size()) {
      err = "slot out of range";
      return false;
    }
    auto& s = slots_[static_cast<size_t>(slot)];
    if (!s.state.allocated || new_scope_id <= s.state.scope_id) {
      err = "non-monotonic scope_id on reset_slot";
      return false;
    }
    s.state.scope_id = new_scope_id;
    s.state.seq_len = 0;
    s.state.has_snapshot = false;
    s.state.snap_seq_len = 0;
    s.history.clear();
    return true;
  }

  void free_slot(int32_t slot) noexcept override {
    if (slot >= 0 && static_cast<size_t>(slot) < slots_.size()) {
      slots_[static_cast<size_t>(slot)] = SlotBuf{};
    }
  }

  VellumSlotState slot_state(int32_t slot) const noexcept override {
    if (slot < 0 || static_cast<size_t>(slot) >= slots_.size()) return {};
    return slots_[static_cast<size_t>(slot)].state;
  }

  bool snapshot_slot(int32_t slot, std::string& err) override {
    auto& s = slots_[static_cast<size_t>(slot)];
    if (!s.state.allocated) {
      err = "snapshot on unallocated slot";
      return false;
    }
    s.state.has_snapshot = true;
    s.state.snap_seq_len = s.state.seq_len;
    return true;
  }

  bool commit_slot(int32_t slot, int32_t accepted_tokens, std::string& err) override {
    auto& s = slots_[static_cast<size_t>(slot)];
    if (!s.state.has_snapshot) {
      err = "commit without snapshot";
      return false;
    }
    const int32_t new_len = s.state.snap_seq_len + accepted_tokens;
    s.state.seq_len = new_len;
    if (static_cast<size_t>(new_len) < s.history.size()) {
      s.history.resize(static_cast<size_t>(new_len));
    }
    s.state.has_snapshot = false;
    return true;
  }

  bool rollback_slot(int32_t slot, int32_t target_seq_len, std::string& err) override {
    if (kfd_fault_on_rollback_.load(std::memory_order_acquire)) {
      err = "VellumHipEngine::rollback_slot: KFD runtime previously faulted";
      return false;
    }
    auto& s = slots_[static_cast<size_t>(slot)];
    if (!s.state.allocated || target_seq_len < 0 || target_seq_len > s.state.seq_len) {
      err = "invalid rollback target";
      return false;
    }
    const int32_t max_delta = max_rollback_delta_.load(std::memory_order_acquire);
    if (max_delta > 0 && (s.state.seq_len - target_seq_len) > max_delta) {
      err = "target_seq_len does not match seal checkpoint or exceeds SWA/ShortConv guard";
      return false;
    }
    s.state.seq_len = target_seq_len;
    s.state.has_snapshot = false;
    if (static_cast<size_t>(target_seq_len) < s.history.size()) {
      s.history.resize(static_cast<size_t>(target_seq_len));
    }
    return true;
  }

  void set_fail_multi_prefill(bool on) noexcept {
    fail_multi_prefill_.store(on, std::memory_order_release);
  }
  void set_fail_kfd_fault(bool on) noexcept {
    fail_kfd_fault_.store(on, std::memory_order_release);
  }
  void set_max_rollback_delta(int32_t delta) noexcept {
    max_rollback_delta_.store(delta, std::memory_order_release);
  }
  void set_kfd_fault_on_rollback(bool on) noexcept {
    kfd_fault_on_rollback_.store(on, std::memory_order_release);
  }
  void set_decode_delay_ms(int32_t ms) noexcept {
    decode_delay_ms_.store(ms, std::memory_order_release);
  }
  [[nodiscard]] size_t multi_prefill_failures() const noexcept {
    return multi_prefill_failures_.load(std::memory_order_relaxed);
  }
  [[nodiscard]] size_t multi_prefill_calls() const noexcept {
    return multi_prefill_calls_.load(std::memory_order_relaxed);
  }
  [[nodiscard]] int32_t max_multi_prefill_rows() const noexcept {
    return max_multi_prefill_rows_.load(std::memory_order_relaxed);
  }
  [[nodiscard]] size_t dl0_no_tap_frames() const noexcept {
    return dl0_no_tap_frames_.load(std::memory_order_relaxed);
  }
  [[nodiscard]] size_t batched_plain_decode_frames() const noexcept {
    return batched_plain_decode_frames_.load(std::memory_order_relaxed);
  }

  bool forward_mixed_frame(const VellumMixedFrame& frame, VellumForwardOutput& out,
                           std::string& err) override {
    if (!frame.validate(opts_.max_slots)) {
      err = "invalid mixed frame";
      return false;
    }
    if (fail_kfd_fault_.load(std::memory_order_acquire)) {
      err = "KFD signal wait timeout after 30000 ms";
      return false;
    }
    if (fail_multi_prefill_.load(std::memory_order_acquire) && frame.prefill_owners >= 2) {
      multi_prefill_failures_.fetch_add(1u, std::memory_order_relaxed);
      err = "multi_prefill kv pool exhausted";
      return false;
    }
    if (frame.decode_owners == 0 && frame.prefill_owners >= 2) {
      multi_prefill_calls_.fetch_add(1u, std::memory_order_relaxed);
      const int32_t rows = frame.total_prefill_rows();
      int32_t prev = max_multi_prefill_rows_.load(std::memory_order_relaxed);
      while (rows > prev && !max_multi_prefill_rows_.compare_exchange_weak(
                               prev, rows, std::memory_order_relaxed)) {}
    }
    if (frame.decode_owners >= 2 && frame.prefill_owners == 0 && frame.decode[0].n_rows == 1) {
      batched_plain_decode_frames_.fetch_add(1u, std::memory_order_relaxed);
      if (!out.capture_dspark_taps) {
        dl0_no_tap_frames_.fetch_add(1u, std::memory_order_relaxed);
      }
    }
    if (fail_multi_prefill_.load(std::memory_order_acquire) && frame.prefill_owners == 1) {
      std::this_thread::sleep_for(std::chrono::milliseconds(3));
    }
    const int32_t dec_ms = decode_delay_ms_.load(std::memory_order_acquire);
    if (dec_ms > 0 && frame.decode_owners > 0) {
      std::this_thread::sleep_for(std::chrono::milliseconds(dec_ms));
    }
    const int32_t V = arch_.vocab_size;
    size_t row_out = 0;

    for (int32_t i = 0; i < frame.decode_owners; ++i) {
      const auto& d = frame.decode[static_cast<size_t>(i)];
      auto& s = slots_[static_cast<size_t>(d.slot)];
      s.history.resize(static_cast<size_t>(d.first_pos));
      for (int32_t r = 0; r < d.n_rows; ++r) {
        s.history.push_back(d.tokens[static_cast<size_t>(r)]);
        const size_t next_idx = matched_prefix_len(s.history);
        float* row = out.logits.data() + row_out * static_cast<size_t>(V);
        std::fill(row, row + V, -10.0f);
        const size_t clamped = std::min(next_idx, target_seq_.size() - 1u);
        row[target_seq_[clamped]] = 18.0f;
        // Inject a high-logit protocol-control decoy (<|content_text|>) at +50.0f inside JSON
        // phases to verify Wave 1B+4B native_inkling_tool.hpp control-token masking live!
        if (clamped >= 1u && clamped + 1u < target_seq_.size()) {
          row[decoy_ctrl_id_] = 50.0f;
        }
        ++row_out;
      }
      s.state.seq_len = d.first_pos + d.n_rows;
    }

    for (int32_t i = 0; i < frame.prefill_owners; ++i) {
      const auto& p = frame.prefill[static_cast<size_t>(i)];
      auto& s = slots_[static_cast<size_t>(p.slot)];
      s.history.resize(static_cast<size_t>(p.first_pos));
      s.history.insert(s.history.end(), p.tokens.begin(), p.tokens.end());
      s.state.seq_len = p.first_pos + p.n_rows;
      if (p.emit_last_logit) {
        const size_t next_idx = matched_prefix_len(s.history);
        float* row = out.logits.data() + row_out * static_cast<size_t>(V);
        std::fill(row, row + V, -10.0f);
        row[target_seq_[std::min(next_idx, target_seq_.size() - 1u)]] = 18.0f;
        ++row_out;
      }
    }
    return true;
  }

  bool dspark_draft_many(const VellumDSparkBatchRequest& req, VellumDSparkBatchResult& out,
                         std::string& err) override {
    if (!req.validate(opts_.max_slots)) {
      err = "invalid dspark batch request";
      return false;
    }
    out.count = req.count;
    for (int32_t i = 0; i < req.count; ++i) {
      const auto& o = req.owners[static_cast<size_t>(i)];
      const auto& s = slots_[static_cast<size_t>(o.slot)];
      std::vector<int32_t> tmp = s.history;
      tmp.resize(static_cast<size_t>(o.anchor_pos));
      tmp.push_back(o.anchor_token);
      const size_t base_idx = matched_prefix_len(tmp);

      auto& res = out.owners[static_cast<size_t>(i)];
      res.slot = o.slot;
      res.n_drafted = o.max_draft;
      res.valid = true;
      for (int32_t r = 0; r < o.max_draft; ++r) {
        const size_t idx = std::min(base_idx + static_cast<size_t>(r), target_seq_.size() - 1u);
        int32_t tok = target_seq_[idx];
        // Intentionally vary r=1 on odd steps so both full-accept & partial-accept paths run!
        if (r == 1 && (base_idx % 2u == 1u)) {
          tok = (tok + 1) % arch_.vocab_size;
        }
        res.tokens[static_cast<size_t>(r)] = tok;
      }
    }
    return true;
  }

  void invalidate_graphs() noexcept override {}
  bool synchronize(std::string&) override { return true; }

 private:
  size_t matched_prefix_len(const std::vector<int32_t>& hist) const noexcept {
    const size_t max_k = std::min(hist.size(), target_seq_.size());
    for (size_t k = max_k; k > 0; --k) {
      if (std::equal(hist.end() - static_cast<std::ptrdiff_t>(k), hist.end(),
                     target_seq_.begin())) {
        return k;
      }
    }
    return 0u;
  }

  struct SlotBuf {
    VellumSlotState state{};
    std::vector<int32_t> history;
  };

  VellumArchConfig arch_{};
  VellumDSparkConfig dspark_arch_{};
  VellumHipDeviceInfo dev_info_{};
  VellumHipInitOptions opts_{};
  std::vector<int32_t> target_seq_;
  int32_t decoy_ctrl_id_{0};
  std::vector<SlotBuf> slots_;
  std::atomic<bool> fail_multi_prefill_{false};
  std::atomic<bool> fail_kfd_fault_{false};
  std::atomic<int32_t> max_rollback_delta_{0};
  std::atomic<bool> kfd_fault_on_rollback_{false};
  std::atomic<int32_t> decode_delay_ms_{0};
  std::atomic<size_t> multi_prefill_failures_{0};
  std::atomic<size_t> multi_prefill_calls_{0};
  std::atomic<int32_t> max_multi_prefill_rows_{0};
  std::atomic<size_t> dl0_no_tap_frames_{0};
  std::atomic<size_t> batched_plain_decode_frames_{0};
};

void run_peer_to_executor_fullstack_loopback_case(bool is_looped, bool inkwell_dspark_v2,
                                                  const char* label) {
  const auto tok = make_synthetic_inkling_tokenizer();
  const auto ink_vocab = std::make_shared<const kps::keel::NativeInklingVocabulary>(
      kps::keel::build_inkling_constraint_vocabulary(tok));

  const std::string target_tool_str =
      "<|message_model|>read_file<|content_invoke_tool_json|>"
      "{\"name\":\"read_file\",\"args\":{\"path\":\"example.txt\"}}<|end_message|>";
  const auto target_u64 = kps::keel::tokenize(tok, target_tool_str, false, true);
  std::vector<int32_t> target_seq;
  target_seq.reserve(target_u64.size());
  for (uint64_t id : target_u64) target_seq.push_back(static_cast<int32_t>(id));
  assert(target_seq.size() > 10u);

  ScriptedToolBackend backend(static_cast<int32_t>(tok.tokens.size()), target_seq,
                              static_cast<int32_t>(ink_vocab->content_text_id),
                              is_looped, inkwell_dspark_v2);
  VellumHipInitOptions init_opts{};
  init_opts.max_slots = 2;
  init_opts.max_ctx_per_slot = 4096;
  std::string err;
  assert(backend.init(init_opts, err));

  MappedScratchFile scratch(4u, "fullstack");
  SocketTapePair sock;

  exec::ExecutorConfig cfg;
  cfg.lanes = 2u;
  cfg.capacity = 4096;
  cfg.prefill_width = 1024;
  cfg.draw_limit = 256;
  cfg.proposal_limit = 2;
  cfg.enable_cache = true;
  cfg.allow_cold_in_cache = true;
  cfg.enable_dspark = true;
  cfg.sampled_proposals = true;
  cfg.ready_prefix = false;
  cfg.mixed_gpu_frame = true;
  cfg.join_settle = true;
  cfg.allow_mixed_draft = true;
  cfg.signed_cache = true;
  cfg.managed = true;
  cfg.mapped_rows_path = scratch.path;

  exec::VellumExecutorSession session(backend, cfg);
  std::thread exec_thread([&] {
    const int rc = session.run(sock.server_in, sock.server_out);
    assert(rc == 0);
  });

  // Consumer side uses annul_vellum_peer's real MappedVerifyRows + TurnContext + WideMultiDraftCohort!
  kps::serve::borrowed::tool_tape::MappedVerifyRows peer_mapped(false, scratch.path.c_str());
  assert(peer_mapped && peer_mapped.slots() == 4u);

  // Read Kind::ready handshake from executor.
  {
    const auto ready = peer::read_frame_from<int32_t>(
        sock.client_in, peer::read_header_from(sock.client_in),
        kps::serve::borrowed::tool_tape::Kind::ready, 4u);
    assert(ready.size() == 4u && ready[1] == 2 && ready[3] == exec::kMixedGpuFrameVersion);
  }

  peer::FairTape tape_mutex;
  peer::MixedTurns turns;
  peer::WideDecodePair cohort;
  peer::WideMultiDraftCohort multi_cohort;

  peer::TurnContext ctx{
      tok,
      ink_vocab,
      sock.client_in,
      sock.client_out,
      tape_mutex,
      peer_mapped,
      turns,
      &cohort,
      nullptr,
      &multi_cohort,
      nullptr,
      static_cast<size_t>(4096 - 256),
      tok.tokens.size(),
      /*ready_prefix=*/false,
      /*mixed_gpu_frame=*/true,
      /*max_lanes=*/2u,
  };

  auto make_tool_input = [](std::string user_msg) {
    peer::MiniWideToolInput in;
    in.messages_json =
        "[{\"role\":\"user\",\"content\":" + kps::serve::detail::json_quote_utf8(user_msg) + "}]";
    in.tools_json =
        "[{\"type\":\"function\",\"function\":{\"name\":\"read_file\","
        "\"description\":\"Read a file\","
        "\"parameters\":{\"type\":\"object\",\"properties\":{\"path\":{\"type\":\"string\"}},"
        "\"required\":[\"path\"],\"additionalProperties\":false}}}]";
    in.tool_choice = peer::MiniWideToolChoice::required;
    in.temperature = 0.0f;
    in.draw_limit = 256;
    in.accepts_arguments = [](const std::string& name, const std::string& args) {
      return name == "read_file" && args == "{\"path\":\"example.txt\"}";
    };
    return in;
  };

  // 1. Run TWO concurrent annul_vellum_peer::generate_turn threads across the real socketpair +
  //    4-slot 0600 MappedVerifyRows file, exercising WideMultiDraftCohort -> Kind::multi_draft!
  //    A tiny 2 ms decode delay prevents t1 from finishing all 61 synthetic tokens before t2 gets
  //    scheduled on contended 2-core CI runners.
  backend.set_decode_delay_ms(2);
  peer::MiniWideToolResult r1{}, r2{};
  std::atomic<int> start_ready{0};
  std::thread t1([&] {
    start_ready.fetch_add(1, std::memory_order_acq_rel);
    while (start_ready.load(std::memory_order_acquire) < 2) std::this_thread::yield();
    r1 = peer::generate_turn(
        ctx, make_tool_input("Turn A: read example.txt"), /*long_case=*/false,
        /*request_id=*/201, /*cancelled=*/{}, /*solo=*/[] { return false; },
        kps::serve::borrowed::tool_tape::CacheAddress{1u, 0x1111ULL}, /*park_cache=*/true);
  });
  std::thread t2([&] {
    start_ready.fetch_add(1, std::memory_order_acq_rel);
    while (start_ready.load(std::memory_order_acquire) < 2) std::this_thread::yield();
    r2 = peer::generate_turn(
        ctx, make_tool_input("Turn B: read example.txt"), /*long_case=*/false,
        /*request_id=*/202, /*cancelled=*/{}, /*solo=*/[] { return false; },
        kps::serve::borrowed::tool_tape::CacheAddress{2u, 0x2222ULL}, /*park_cache=*/true);
  });
  t1.join();
  t2.join();
  backend.set_decode_delay_ms(0);

  assert(r1.tool_name == "read_file" && r1.arguments == "{\"path\":\"example.txt\"}");
  assert(r2.tool_name == "read_file" && r2.arguments == "{\"path\":\"example.txt\"}");
  assert(r1.cached_tokens == 0u && r2.cached_tokens == 0u);
  assert(session.stats().multi_draft_calls >= 1u);
  assert(session.stats().batched_dspark_calls >= 1u);
  assert(session.stats().mapped_verify_publishes >= 2u);

  // 2. Returning turn on lane 1 (scope 0x1111) hits parked prefix cache (cached_tokens > 0), then
  //    releases with park_cache=false (Kind::done wipe!).
  const auto r3 = peer::generate_turn(
      ctx, make_tool_input("Turn A: read example.txt"), /*long_case=*/false,
      /*request_id=*/203, /*cancelled=*/{}, /*solo=*/[] { return true; },
      kps::serve::borrowed::tool_tape::CacheAddress{1u, 0x1111ULL}, /*park_cache=*/false);
  assert(r3.tool_name == "read_file" && r3.arguments == "{\"path\":\"example.txt\"}");
  assert(r3.cached_tokens > 0u);

  // 3. Subsequent turn on lane 1 (scope 0x1111) after Kind::done MUST see cached_tokens == 0 (wiped!).
  const auto r4 = peer::generate_turn(
      ctx, make_tool_input("Turn A: read example.txt"), /*long_case=*/false,
      /*request_id=*/204, /*cancelled=*/{}, /*solo=*/[] { return true; },
      kps::serve::borrowed::tool_tape::CacheAddress{1u, 0x1111ULL}, /*park_cache=*/false);
  assert(r4.tool_name == "read_file" && r4.arguments == "{\"path\":\"example.txt\"}");
  assert(r4.cached_tokens == 0u);

  // Clean shutdown.
  kps::serve::borrowed::tool_tape::empty(sock.client_out,
                                         kps::serve::borrowed::tool_tape::Kind::shutdown);
  (void)peer::read_frame_from<uint8_t>(sock.client_in, peer::read_header_from(sock.client_in),
                                       kps::serve::borrowed::tool_tape::Kind::closed, 0u);
  exec_thread.join();

  std::cout << "FULLSTACK_PEER_EXECUTOR_PASS_" << label
            << " multi_draft=" << session.stats().multi_draft_calls
            << " cache_hit_tokens=" << r3.cached_tokens
            << " post_done_cached=" << r4.cached_tokens
            << " mapped_pub=" << session.stats().mapped_verify_publishes << '\n';
}

void test_peer_to_executor_fullstack_loopback() {
  run_peer_to_executor_fullstack_loopback_case(/*is_looped=*/true,
                                              /*inkwell_dspark_v2=*/false, "vellum");
}

void test_peer_to_executor_inkwell_fullstack_loopback() {
  run_peer_to_executor_fullstack_loopback_case(/*is_looped=*/false,
                                              /*inkwell_dspark_v2=*/true, "inkwell");
}

// ---------------------------------------------------------------------------
// Test 3: Inkwell non-looped LRU eviction on global KV page pressure,
//         graceful 503 on active-pool exhaustion, & padded/unpadded vocab split
// ---------------------------------------------------------------------------

class InkwellPressureBackend final : public kps::keel::VellumHipBackend {
 public:
  explicit InkwellPressureBackend(size_t max_shared_pages, int32_t padded_v, int32_t unpadded_v)
      : max_shared_pages_(max_shared_pages) {
    arch_.is_looped = false;
    arch_.n_phys_layers = 2;
    arch_.n_visits = 2;
    arch_.vocab_size = padded_v;
    arch_.vocab_padded = padded_v;
    arch_.vocab_unpadded = unpadded_v;
    dspark_arch_.is_inkwell_v2 = true;
    dspark_arch_.vocab_padded = padded_v;
    dspark_arch_.vocab_unpadded = unpadded_v;
    info_.gcn_arch_name = "gfx1151";
  }

  bool init(const kps::keel::VellumHipInitOptions&, std::string&) override { return true; }
  bool load_model(std::string_view, std::string&) override { return true; }
  bool load_dspark(std::string_view, std::string&) override { return true; }
  void shutdown() noexcept override {}

  [[nodiscard]] const kps::keel::VellumArchConfig& arch() const noexcept override { return arch_; }
  [[nodiscard]] const kps::keel::VellumDSparkConfig& dspark_arch() const noexcept override {
    return dspark_arch_;
  }
  [[nodiscard]] const kps::keel::VellumHipDeviceInfo& device_info() const noexcept override {
    return info_;
  }
  [[nodiscard]] bool dspark_ready() const noexcept override { return false; }

  bool alloc_slot(int32_t slot, int32_t max_ctx, uint64_t scope_id, std::string& err) override {
    if (slot < 0 || slot >= kps::keel::kVellumMaxSlots) {
      err = "slot out of range";
      return false;
    }
    auto& s = slots_[static_cast<size_t>(slot)];
    s.allocated = true;
    s.max_ctx = max_ctx;
    s.scope_id = scope_id;
    s.seq_len = 0;
    s.kv_pages_resident = 0;
    return true;
  }

  bool reset_slot(int32_t slot, uint64_t new_scope_id, std::string& err) override {
    if (slot < 0 || slot >= kps::keel::kVellumMaxSlots || !slots_[static_cast<size_t>(slot)].allocated) {
      err = "reset invalid slot";
      return false;
    }
    auto& s = slots_[static_cast<size_t>(slot)];
    s.scope_id = new_scope_id;
    s.seq_len = 0;
    s.kv_pages_resident = 0;
    s.has_snapshot = false;
    s.snap_seq_len = 0;
    return true;
  }

  void free_slot(int32_t slot) noexcept override {
    if (slot >= 0 && slot < kps::keel::kVellumMaxSlots) slots_[static_cast<size_t>(slot)] = {};
  }

  [[nodiscard]] kps::keel::VellumSlotState slot_state(int32_t slot) const noexcept override {
    if (slot < 0 || slot >= kps::keel::kVellumMaxSlots) return {};
    return slots_[static_cast<size_t>(slot)];
  }

  bool snapshot_slot(int32_t slot, std::string&) override {
    auto& s = slots_[static_cast<size_t>(slot)];
    s.has_snapshot = true;
    s.snap_seq_len = s.seq_len;
    return true;
  }
  bool commit_slot(int32_t slot, int32_t keep_count, std::string&) override {
    auto& s = slots_[static_cast<size_t>(slot)];
    s.seq_len = s.snap_seq_len + keep_count;
    s.kv_pages_resident = (s.seq_len + 63) / 64;
    s.has_snapshot = false;
    return true;
  }
  bool rollback_slot(int32_t slot, int32_t target_seq_len, std::string&) override {
    auto& s = slots_[static_cast<size_t>(slot)];
    s.seq_len = target_seq_len;
    s.kv_pages_resident = (s.seq_len + 63) / 64;
    s.has_snapshot = false;
    return true;
  }
  bool save_seal_checkpoint(int32_t, int32_t, std::string&) override { return true; }

  bool forward_mixed_frame(const kps::keel::VellumMixedFrame& frame,
                           kps::keel::VellumForwardOutput& out, std::string& err) override {
    size_t used_pages = total_resident_pages();
    size_t new_pages = 0;
    size_t logit_rows = 0;
    auto check_span = [&](int32_t slot, int32_t first_pos, int32_t n_rows) -> bool {
      if (slot < 0 || slot >= kps::keel::kVellumMaxSlots) return false;
      const int32_t cur_p = (first_pos + 63) / 64;
      const int32_t next_p = (first_pos + n_rows + 63) / 64;
      if (next_p > cur_p) new_pages += static_cast<size_t>(next_p - cur_p);
      return true;
    };
    for (int32_t i = 0; i < frame.decode_owners; ++i) {
      const auto& d = frame.decode[static_cast<size_t>(i)];
      if (!check_span(d.slot, d.first_pos, d.n_rows)) {
        err = "invalid decode slot";
        return false;
      }
      logit_rows += static_cast<size_t>(d.n_rows);
    }
    for (int32_t p = 0; p < frame.prefill_owners; ++p) {
      const auto& pr = frame.prefill[static_cast<size_t>(p)];
      if (!check_span(pr.slot, pr.first_pos, pr.n_rows)) {
        err = "invalid prefill slot";
        return false;
      }
      if (pr.emit_last_logit) logit_rows += 1u;
    }
    if (used_pages + new_pages > max_shared_pages_) {
      err = "global kv pool exhausted";
      return false;
    }
    for (int32_t i = 0; i < frame.decode_owners; ++i) {
      const auto& d = frame.decode[static_cast<size_t>(i)];
      auto& s = slots_[static_cast<size_t>(d.slot)];
      s.seq_len = d.first_pos + d.n_rows;
      s.kv_pages_resident = (s.seq_len + 63) / 64;
    }
    for (int32_t p = 0; p < frame.prefill_owners; ++p) {
      const auto& pr = frame.prefill[static_cast<size_t>(p)];
      auto& s = slots_[static_cast<size_t>(pr.slot)];
      s.seq_len = pr.first_pos + pr.n_rows;
      s.kv_pages_resident = (s.seq_len + 63) / 64;
    }
    if (logit_rows > 0u) {
      assert(out.logits.size() == logit_rows * static_cast<size_t>(arch_.vocab_size));
      for (size_t r = 0; r < logit_rows; ++r) {
        for (int32_t v = 0; v < arch_.vocab_size; ++v) {
          out.logits[r * static_cast<size_t>(arch_.vocab_size) + static_cast<size_t>(v)] =
              (v < arch_.vocab_unpadded) ? static_cast<float>(v) * 0.1f : -99.0f;
        }
      }
    }
    return true;
  }

  bool dspark_draft_many(const kps::keel::VellumDSparkBatchRequest&,
                         kps::keel::VellumDSparkBatchResult&, std::string&) override {
    return false;
  }
  void invalidate_graphs() noexcept override {}
  bool synchronize(std::string&) override { return true; }

  [[nodiscard]] size_t total_resident_pages() const noexcept {
    size_t sum = 0;
    for (const auto& s : slots_) sum += static_cast<size_t>(s.kv_pages_resident);
    return sum;
  }

 private:
  size_t max_shared_pages_;
  kps::keel::VellumArchConfig arch_{};
  kps::keel::VellumDSparkConfig dspark_arch_{};
  kps::keel::VellumHipDeviceInfo info_{};
  std::array<kps::keel::VellumSlotState, kps::keel::kVellumMaxSlots> slots_{};
};

void test_inkwell_executor_lru_eviction_503_and_vocab_compaction() {
  // 8 shared global KV pages (512 tokens) shared across C=4 lanes; padded vocab=72 vs unpadded=64.
  InkwellPressureBackend backend(/*max_shared_pages=*/8u, /*padded_v=*/72, /*unpadded_v=*/64);
  SocketTapePair sock;

  exec::ExecutorConfig cfg;
  cfg.lanes = 4u;
  cfg.capacity = 512;
  cfg.prefill_width = 256;
  cfg.draw_limit = 64;
  cfg.proposal_limit = 2;
  cfg.enable_cache = true;
  cfg.allow_cold_in_cache = true;
  cfg.enable_dspark = false;
  cfg.sampled_proposals = false;
  cfg.ready_prefix = false;
  cfg.mixed_gpu_frame = true;
  cfg.join_settle = false;
  cfg.allow_mixed_draft = false;
  cfg.signed_cache = true;
  cfg.managed = true;
  cfg.emit_ready_handshake = true;

  exec::VellumExecutorSession session(backend, cfg);
  assert(session.vocab_unpadded() == 64 && session.vocab_padded() == 72);

  std::thread exec_thread([&] {
    const int rc = session.run(sock.server_in, sock.server_out);
    assert(rc == 0);
  });

  {
    const auto ready = peer::read_frame_from<int32_t>(
        sock.client_in, peer::read_header_from(sock.client_in),
        kps::serve::borrowed::tool_tape::Kind::ready, 4u);
    assert(ready.size() == 4u && ready[1] == 4);
  }

  auto admit_prefill_and_park = [&](uint64_t req_id, uint32_t lane, uint64_t scope,
                                    const std::vector<int32_t>& prompt) {
    const auto addr = exec::encode_cache_address({lane, scope});
    std::vector<int32_t> cp(addr.begin(), addr.end());
    cp.insert(cp.end(), prompt.begin(), prompt.end());
    exec::write_frame(sock.client_out, exec::Kind::cache_prompt, cp.data(), cp.size(), req_id);
    const auto cinfo = peer::read_frame_from<int32_t>(
        sock.client_in, peer::read_header_from(sock.client_in, req_id),
        kps::serve::borrowed::tool_tape::Kind::cache_info, 1u);
    assert(cinfo.size() == 1 && cinfo[0] == 0);
    const size_t body_pre_seal = prompt.size() - 2u;
    exec::write_frame(sock.client_out, exec::Kind::prefill_more, prompt.data(), body_pre_seal,
                      req_id);
    (void)peer::read_frame_from<uint8_t>(sock.client_in, peer::read_header_from(sock.client_in, req_id),
                                        kps::serve::borrowed::tool_tape::Kind::prefix_ready, 0u);
    exec::write_empty(sock.client_out, exec::Kind::prefill_seal, req_id);
    (void)peer::read_frame_from<uint8_t>(sock.client_in, peer::read_header_from(sock.client_in, req_id),
                                        kps::serve::borrowed::tool_tape::Kind::prefix_ready, 0u);
    exec::write_frame(sock.client_out, exec::Kind::prefill_more, &prompt[body_pre_seal], 1u, req_id);
    (void)peer::read_frame_from<uint8_t>(sock.client_in, peer::read_header_from(sock.client_in, req_id),
                                        kps::serve::borrowed::tool_tape::Kind::prefix_ready, 0u);
    exec::write_frame(sock.client_out, exec::Kind::prefill_last, &prompt.back(), 1u, req_id);
    const auto logits = peer::read_frame_from<float>(
        sock.client_in, peer::read_header_from(sock.client_in, req_id),
        kps::serve::borrowed::tool_tape::Kind::logits, 64u);
    assert(logits.size() == 64u);  // compacted from padded=72 down to unpadded=64!
    exec::write_empty(sock.client_out, exec::Kind::park_request, req_id);
    (void)peer::read_frame_from<uint8_t>(sock.client_in, peer::read_header_from(sock.client_in, req_id),
                                        kps::serve::borrowed::tool_tape::Kind::released, 0u);
  };

  // 1. Park 192 tokens (3 pages) on lane 1 (scope 0xA1, older) and lane 2 (scope 0xB2, newer).
  std::vector<int32_t> p192(192, 5);
  admit_prefill_and_park(501, 1u, 0xA1ULL, p192);
  admit_prefill_and_park(502, 2u, 0xB2ULL, p192);
  assert(backend.total_resident_pages() == 6u);
  assert(session.slot_parked(0u) && session.slot_parked(1u));

  // 2. Admit auto-placed request on empty lane 3 with 256 tokens (4 pages):
  //    6 + 4 = 10 > 8 -> MUST evict oldest parked lane (slot 0, scope 0xA1) while keeping slot 1!
  std::vector<int32_t> p256(256, 7);
  {
    const auto addr = exec::encode_cache_address({0u, 0xC3ULL});
    std::vector<int32_t> cp(addr.begin(), addr.end());
    cp.insert(cp.end(), p256.begin(), p256.end());
    exec::write_frame(sock.client_out, exec::Kind::cache_prompt, cp.data(), cp.size(), 503);
    const auto cinfo = peer::read_frame_from<int32_t>(
        sock.client_in, peer::read_header_from(sock.client_in, 503),
        kps::serve::borrowed::tool_tape::Kind::cache_info, 1u);
    assert(cinfo[0] == 0);
    exec::write_frame(sock.client_out, exec::Kind::prefill_more, p256.data(), 255u, 503);
    (void)peer::read_frame_from<uint8_t>(sock.client_in, peer::read_header_from(sock.client_in, 503),
                                        kps::serve::borrowed::tool_tape::Kind::prefix_ready, 0u);
    exec::write_frame(sock.client_out, exec::Kind::prefill_last, &p256.back(), 1u, 503);
    const auto logits = peer::read_frame_from<float>(
        sock.client_in, peer::read_header_from(sock.client_in, 503),
        kps::serve::borrowed::tool_tape::Kind::logits, 64u);
    assert(logits.size() == 64u);
  }
  assert(!session.slot_parked(0u));  // evicted oldest LRU!
  assert(session.slot_parked(1u) && session.slot_parked_scope(1u) == 0xB2ULL);
  assert(session.stats().cache_evictions == 1u);

  // 3. Occupy all 4 active lanes (req 503 on lane 3, plus 504/505/506 on remaining lanes) with small prompts,
  //    then send a 5th request 507: MUST receive kTapeErrorKind(503) WITHOUT crashing session or hurting 503!
  auto admit_active = [&](uint64_t req_id, uint64_t scope, const std::vector<int32_t>& p) {
    const auto addr = exec::encode_cache_address({0u, scope});
    std::vector<int32_t> cp(addr.begin(), addr.end());
    cp.insert(cp.end(), p.begin(), p.end());
    exec::write_frame(sock.client_out, exec::Kind::cache_prompt, cp.data(), cp.size(), req_id);
    const auto cinfo = peer::read_frame_from<int32_t>(
        sock.client_in, peer::read_header_from(sock.client_in, req_id),
        kps::serve::borrowed::tool_tape::Kind::cache_info, 1u);
    assert(cinfo.size() == 1);
  };
  std::vector<int32_t> small_p(16, 3);
  admit_active(504, 0xD4ULL, small_p);
  admit_active(505, 0xE5ULL, small_p);
  admit_active(506, 0xF6ULL, small_p);

  // 5th concurrent request while all 4 lanes active -> 503 error frame.
  {
    const auto addr = exec::encode_cache_address({0u, 0x999ULL});
    std::vector<int32_t> cp(addr.begin(), addr.end());
    cp.insert(cp.end(), small_p.begin(), small_p.end());
    exec::write_frame(sock.client_out, exec::Kind::cache_prompt, cp.data(), cp.size(), 507);
    const auto eh = peer::read_header_from(sock.client_in, 507);
    assert(eh.kind == peer::kTapeErrorKind);
    const auto [st, msg] = peer::read_tape_error_payload(sock.client_in, eh);
    assert(st == 503 && !msg.empty());
  }

  // Healthy slot req 503 still decodes & completes normally!
  {
    const int32_t tok0 = 9;
    exec::write_frame(sock.client_out, exec::Kind::plain_token, &tok0, 1u, 503);
    const auto logits = peer::read_frame_from<float>(
        sock.client_in, peer::read_header_from(sock.client_in, 503),
        kps::serve::borrowed::tool_tape::Kind::logits, 64u);
    assert(logits.size() == 64u);
  }
  for (uint64_t req_id : {503ULL, 504ULL, 505ULL, 506ULL}) {
    exec::write_empty(sock.client_out, exec::Kind::done, req_id);
    (void)peer::read_frame_from<uint8_t>(
        sock.client_in, peer::read_header_from(sock.client_in, req_id),
        kps::serve::borrowed::tool_tape::Kind::released, 0u);
  }

  // 4. Verify Inkwell (!is_looped && managed) admits prompt > capacity - draw_limit
  //    whenever prompt_tokens + actual max_tokens <= capacity (e.g. 460 tokens with capacity=512, draw_limit=64).
  {
    std::vector<int32_t> p460(460, 2);
    const auto addr = exec::encode_cache_address({1u, 0x777ULL});
    std::vector<int32_t> cp(addr.begin(), addr.end());
    cp.insert(cp.end(), p460.begin(), p460.end());
    exec::write_frame(sock.client_out, exec::Kind::cache_prompt, cp.data(), cp.size(), 508);
    const auto cinfo = peer::read_frame_from<int32_t>(
        sock.client_in, peer::read_header_from(sock.client_in, 508),
        kps::serve::borrowed::tool_tape::Kind::cache_info, 1u);
    assert(cinfo.size() == 1 && cinfo[0] == 0);
    exec::write_frame(sock.client_out, exec::Kind::prefill_more, p460.data(), 255u, 508);
    (void)peer::read_frame_from<uint8_t>(sock.client_in, peer::read_header_from(sock.client_in, 508),
                                        kps::serve::borrowed::tool_tape::Kind::prefix_ready, 0u);
    exec::write_frame(sock.client_out, exec::Kind::prefill_more, p460.data() + 255u, 204u, 508);
    (void)peer::read_frame_from<uint8_t>(sock.client_in, peer::read_header_from(sock.client_in, 508),
                                        kps::serve::borrowed::tool_tape::Kind::prefix_ready, 0u);
    exec::write_frame(sock.client_out, exec::Kind::prefill_last, &p460.back(), 1u, 508);
    const auto logits = peer::read_frame_from<float>(
        sock.client_in, peer::read_header_from(sock.client_in, 508),
        kps::serve::borrowed::tool_tape::Kind::logits, 64u);
    assert(logits.size() == 64u);
    exec::write_empty(sock.client_out, exec::Kind::done, 508);
    (void)peer::read_frame_from<uint8_t>(sock.client_in, peer::read_header_from(sock.client_in, 508),
                                        kps::serve::borrowed::tool_tape::Kind::released, 0u);
  }

  exec::write_empty(sock.client_out, exec::Kind::shutdown, exec::kDefaultRequestId);
  (void)peer::read_frame_from<uint8_t>(
      sock.client_in, peer::read_header_from(sock.client_in, exec::kDefaultRequestId),
      kps::serve::borrowed::tool_tape::Kind::closed, 0u);
  exec_thread.join();
  std::cout << "FULLSTACK_INKWELL_LRU_503_PASS evictions=" << session.stats().cache_evictions
            << " vocab_unpadded=" << session.vocab_unpadded()
            << " vocab_padded=" << session.vocab_padded() << '\n';
}

// ---------------------------------------------------------------------------
// Test 4: Synthetic non-looped Inkling2 + DSpark v2 peer <-> executor smoke
//         (exercises non-looped ragged experts + DSpark v2 + Catalyst-AQL if enabled)
// ---------------------------------------------------------------------------

void test_synthetic_inkling2_dspark_v2_fullstack() {
  TinyVellumWorld world;
  world.build(20261209u);
  // Configure non-looped Inkling2 geometry + ragged experts (4 visits == 4 phys layers).
  world.model.arch.is_looped = false;
  world.model.arch.n_phys_layers = 4;
  world.model.arch.n_visits = 4;
  world.model.arch.has_ragged_experts = true;
  world.model.arch.layer_n_experts[0] = 8;
  world.model.arch.layer_n_experts[1] = 6;
  world.model.arch.layer_n_experts[2] = 8;
  world.model.arch.layer_n_experts[3] = 6;
  world.model.visit_to_phys = {0, 1, 2, 3};
  world.model.layers = {
      world.model.layers[0],
      world.model.layers[1],
      world.model.layers[0],
      world.model.layers[1],
  };

  // 1. Real VellumHipEngine configured as non-looped Inkling2 (ragged experts + DSpark v2)
  //    through VellumExecutorSession over real POSIX socketpair.
  {
    VellumHipInitOptions init_opts{};
    init_opts.max_slots = 1;
    init_opts.max_ctx_per_slot = 512;
    init_opts.kv_page_tokens = 64;
    init_opts.swa_ring_tokens = 128;

    VellumHipEngine engine;
    std::string err;
    assert(engine.init(init_opts, err));
    assert(engine.load_synthetic_model(world.model, err));
    assert(engine.load_synthetic_dspark(world.dspark, 512, err));
    assert(engine.dspark_ready());

    MappedScratchFile scratch(2u, "inkwell_v2_eng");
    SocketTapePair sock;

    exec::ExecutorConfig cfg;
    cfg.lanes = 1u;
    cfg.capacity = 512;
    cfg.prefill_width = 256;
    cfg.draw_limit = 64;
    cfg.proposal_limit = 2;
    cfg.enable_cache = true;
    cfg.allow_cold_in_cache = true;
    cfg.enable_dspark = true;
    cfg.sampled_proposals = true;
    cfg.ready_prefix = false;
    cfg.mixed_gpu_frame = true;
    cfg.join_settle = true;
    cfg.allow_mixed_draft = true;
    cfg.signed_cache = true;
    cfg.managed = true;
    cfg.mapped_rows_path = scratch.path;

    exec::VellumExecutorSession session(engine, cfg);
    std::thread exec_thread([&] {
      const int rc = session.run(sock.server_in, sock.server_out);
      assert(rc == 0);
    });

    peer::MappedVerifyRows peer_mapped(false, scratch.path.c_str());
    const auto ready = peer::read_frame_from<int32_t>(
        sock.client_in, peer::read_header_from(sock.client_in),
        kps::serve::borrowed::tool_tape::Kind::ready, 4u);
    assert(ready.size() == 4u && ready[1] == 1);

    std::vector<int32_t> p(32, 3);
    const auto addr = exec::encode_cache_address({1u, 0x701ULL});
    std::vector<int32_t> cp(addr.begin(), addr.end());
    cp.insert(cp.end(), p.begin(), p.end());
    exec::write_frame(sock.client_out, exec::Kind::cache_prompt, cp.data(), cp.size(), 701);
    const auto cinfo = peer::read_frame_from<int32_t>(
        sock.client_in, peer::read_header_from(sock.client_in, 701),
        kps::serve::borrowed::tool_tape::Kind::cache_info, 1u);
    assert(cinfo[0] == 0);
    exec::write_frame(sock.client_out, exec::Kind::prefill_more, p.data(), p.size() - 1u, 701);
    (void)peer::read_frame_from<uint8_t>(sock.client_in, peer::read_header_from(sock.client_in, 701),
                                        kps::serve::borrowed::tool_tape::Kind::prefix_ready, 0u);
    exec::write_frame(sock.client_out, exec::Kind::prefill_last, &p.back(), 1u, 701);
    const auto logits = peer::read_frame_from<float>(
        sock.client_in, peer::read_header_from(sock.client_in, 701),
        kps::serve::borrowed::tool_tape::Kind::logits, 64u);
    assert(logits.size() == 64u);

    const int32_t anchor = 5;
    exec::write_frame(sock.client_out, exec::Kind::token, &anchor, 1u, 701);
    const auto props = peer::read_frame_from<int32_t>(
        sock.client_in, peer::read_header_from(sock.client_in, 701),
        kps::serve::borrowed::tool_tape::Kind::sampled_proposals, 8u);
    assert(!props.empty());
    for (size_t r = 0; r < props.size(); ++r) {
      (void)peer::read_frame_from<exec::ProposalMass>(
          sock.client_in, peer::read_header_from(sock.client_in, 701),
          kps::serve::borrowed::tool_tape::Kind::proposal_support, exec::kMaxProposalSupport);
    }
    const auto ref = peer::read_frame_from<uint64_t>(
        sock.client_in, peer::read_header_from(sock.client_in, 701),
        kps::serve::borrowed::tool_tape::Kind::mapped_verify_rows, 2u);
    (void)peer_mapped.view_slot(0u, 701, ref[0], (props.size() + 1u) * 64u);
    const int32_t keep = 1;
    exec::write_frame(sock.client_out, exec::Kind::keep, &keep, 1u, 701);
    (void)peer::read_frame_from<uint8_t>(sock.client_in, peer::read_header_from(sock.client_in, 701),
                                        kps::serve::borrowed::tool_tape::Kind::settled, 0u);

    exec::write_empty(sock.client_out, exec::Kind::done, 701);
    (void)peer::read_frame_from<uint8_t>(sock.client_in, peer::read_header_from(sock.client_in, 701),
                                        kps::serve::borrowed::tool_tape::Kind::released, 0u);

    exec::write_empty(sock.client_out, exec::Kind::shutdown, exec::kDefaultRequestId);
    (void)peer::read_frame_from<uint8_t>(sock.client_in, peer::read_header_from(sock.client_in),
                                        kps::serve::borrowed::tool_tape::Kind::closed, 0u);
    exec_thread.join();
    assert(session.stats().dspark_proposals_total >= 1u);
  }

  // 2. Peer -> Executor loopback with lanes=1 Inkwell configuration.
  const auto tok = make_synthetic_inkling_tokenizer();
  const auto ink_vocab = std::make_shared<const kps::keel::NativeInklingVocabulary>(
      kps::keel::build_inkling_constraint_vocabulary(tok));
  const std::string target_tool_str =
      "<|message_model|>read_file<|content_invoke_tool_json|>"
      "{\"name\":\"read_file\",\"args\":{\"path\":\"example.txt\"}}<|end_message|>";
  const auto target_u64 = kps::keel::tokenize(tok, target_tool_str, false, true);
  std::vector<int32_t> target_seq;
  target_seq.reserve(target_u64.size());
  for (uint64_t id : target_u64) target_seq.push_back(static_cast<int32_t>(id));

  ScriptedToolBackend backend(static_cast<int32_t>(tok.tokens.size()), target_seq,
                              static_cast<int32_t>(ink_vocab->content_text_id),
                              /*is_looped=*/false, /*inkwell_dspark_v2=*/true);
  VellumHipInitOptions init_opts{};
  init_opts.max_slots = 1;
  init_opts.max_ctx_per_slot = 1024;
  std::string err;
  assert(backend.init(init_opts, err));

  MappedScratchFile scratch(2u, "inkwell_v2_peer");
  SocketTapePair sock;

  exec::ExecutorConfig cfg;
  cfg.lanes = 1u;
  cfg.capacity = 1024;
  cfg.prefill_width = 1024;
  cfg.draw_limit = 256;
  cfg.proposal_limit = 2;
  cfg.enable_cache = true;
  cfg.allow_cold_in_cache = true;
  cfg.enable_dspark = true;
  cfg.sampled_proposals = true;
  cfg.ready_prefix = false;
  cfg.mixed_gpu_frame = true;
  cfg.join_settle = true;
  cfg.allow_mixed_draft = true;
  cfg.signed_cache = true;
  cfg.managed = true;
  cfg.mapped_rows_path = scratch.path;

  exec::VellumExecutorSession session(backend, cfg);
  std::thread exec_thread([&] {
    const int rc = session.run(sock.server_in, sock.server_out);
    assert(rc == 0);
  });

  peer::MappedVerifyRows peer_mapped(false, scratch.path.c_str());
  const auto ready = peer::read_frame_from<int32_t>(
      sock.client_in, peer::read_header_from(sock.client_in),
      kps::serve::borrowed::tool_tape::Kind::ready, 4u);
  assert(ready.size() == 4u && ready[1] == 1);

  peer::FairTape tape_mutex;
  peer::MixedTurns turns;
  peer::TurnContext ctx{
      tok,
      ink_vocab,
      sock.client_in,
      sock.client_out,
      tape_mutex,
      peer_mapped,
      turns,
      nullptr,
      nullptr,
      nullptr,
      nullptr,
      static_cast<size_t>(1024 - 256),
      tok.tokens.size(),
      /*ready_prefix=*/false,
      /*mixed_gpu_frame=*/true,
      /*max_lanes=*/1u,
  };

  peer::MiniWideToolInput in;
  in.messages_json = R"([{"role":"user","content":"Call read_file on example.txt"}])";
  in.tools_json =
      "[{\"type\":\"function\",\"function\":{\"name\":\"read_file\","
      "\"description\":\"Read a file\","
      "\"parameters\":{\"type\":\"object\",\"properties\":{\"path\":{\"type\":\"string\"}},"
      "\"required\":[\"path\"],\"additionalProperties\":false}}}]";
  in.tool_choice = peer::MiniWideToolChoice::required;
  in.temperature = 0.0f;
  in.draw_limit = 256;
  in.accepts_arguments = [](const std::string& name, const std::string& args) {
    return name == "read_file" && args == R"({"path":"example.txt"})";
  };

  const auto res = peer::generate_turn(
      ctx, std::move(in), /*long_case=*/false, /*request_id=*/702, {}, [] { return true; },
      kps::serve::borrowed::tool_tape::CacheAddress{1u, 0x702ULL}, /*park_cache=*/true);
  assert(res.tool_name == "read_file" && res.arguments == R"({"path":"example.txt"})");

  kps::serve::borrowed::tool_tape::empty(sock.client_out,
                                         kps::serve::borrowed::tool_tape::Kind::shutdown);
  (void)peer::read_frame_from<uint8_t>(sock.client_in, peer::read_header_from(sock.client_in),
                                       kps::serve::borrowed::tool_tape::Kind::closed, 0u);
  exec_thread.join();

  std::cout << "FULLSTACK_INKWELL_DSPARK_V2_PASS dspark_proposals="
            << session.stats().dspark_proposals_total << '\n';
}

// ---------------------------------------------------------------------------
// Test 5: Paired multi_prefill 503 failure isolation (no sibling HTTP 400
//         "tape command for unknown request_id", session survives for req 3)
// ---------------------------------------------------------------------------

void test_inkwell_multi_prefill_503_sibling_isolation() {
  const auto tok = make_synthetic_inkling_tokenizer();
  const auto ink_vocab = std::make_shared<const kps::keel::NativeInklingVocabulary>(
      kps::keel::build_inkling_constraint_vocabulary(tok));
  const std::string target_tool_str =
      "<|message_model|>read_file<|content_invoke_tool_json|>"
      "{\"name\":\"read_file\",\"args\":{\"path\":\"example.txt\"}}<|end_message|>";
  const auto target_u64 = kps::keel::tokenize(tok, target_tool_str, false, true);
  std::vector<int32_t> target_seq;
  target_seq.reserve(target_u64.size());
  for (uint64_t id : target_u64) target_seq.push_back(static_cast<int32_t>(id));

  ScriptedToolBackend backend(static_cast<int32_t>(tok.tokens.size()), target_seq,
                              static_cast<int32_t>(ink_vocab->content_text_id),
                              /*is_looped=*/false, /*inkwell_dspark_v2=*/true);
  backend.set_fail_multi_prefill(true);

  VellumHipInitOptions init_opts{};
  init_opts.max_slots = 2;
  init_opts.max_ctx_per_slot = 8192;
  std::string err;
  assert(backend.init(init_opts, err));

  MappedScratchFile scratch(4u, "mp_503");
  SocketTapePair sock;

  exec::ExecutorConfig cfg;
  cfg.lanes = 2u;
  cfg.capacity = 8192;
  cfg.prefill_width = 8192;
  cfg.draw_limit = 256;
  cfg.proposal_limit = 2;
  cfg.enable_cache = true;
  cfg.allow_cold_in_cache = true;
  cfg.enable_dspark = true;
  cfg.sampled_proposals = true;
  cfg.ready_prefix = false;
  cfg.mixed_gpu_frame = true;
  cfg.join_settle = true;
  cfg.allow_mixed_draft = true;
  cfg.signed_cache = true;
  cfg.managed = true;
  cfg.mapped_rows_path = scratch.path;

  exec::VellumExecutorSession session(backend, cfg);
  std::thread exec_thread([&] {
    const int rc = session.run(sock.server_in, sock.server_out);
    assert(rc == 0);
  });

  peer::MappedVerifyRows peer_mapped(false, scratch.path.c_str());
  const auto ready = peer::read_frame_from<int32_t>(
      sock.client_in, peer::read_header_from(sock.client_in),
      kps::serve::borrowed::tool_tape::Kind::ready, 4u);
  assert(ready.size() == 4u && ready[1] == 2);

  peer::FairTape tape_mutex;
  peer::MixedTurns turns;
  peer::WideDecodePair cohort;
  peer::WideMultiDraftCohort multi_cohort;
  peer::WidePrefixCohort multi_prefix_cohort;

  peer::TurnContext ctx{
      tok,
      ink_vocab,
      sock.client_in,
      sock.client_out,
      tape_mutex,
      peer_mapped,
      turns,
      &cohort,
      nullptr,
      &multi_cohort,
      nullptr,
      static_cast<size_t>(8192 - 256),
      tok.tokens.size(),
      /*ready_prefix=*/false,
      /*mixed_gpu_frame=*/true,
      /*max_lanes=*/2u,
      &multi_prefix_cohort,
      256,
      /*dynamic_prompt_budget=*/true,
  };

  std::string long_msg = "Call read_file on example.txt. ";
  for (int i = 0; i < 160; ++i) long_msg += "Padding context segment. ";
  auto make_in = [&] {
    peer::MiniWideToolInput in;
    in.messages_json =
        "[{\"role\":\"user\",\"content\":" + kps::serve::detail::json_quote_utf8(long_msg) + "}]";
    in.tools_json =
        "[{\"type\":\"function\",\"function\":{\"name\":\"read_file\","
        "\"description\":\"Read a file\","
        "\"parameters\":{\"type\":\"object\",\"properties\":{\"path\":{\"type\":\"string\"}},"
        "\"required\":[\"path\"],\"additionalProperties\":false}}}]";
    in.tool_choice = peer::MiniWideToolChoice::required;
    in.temperature = 0.0f;
    in.draw_limit = 64;
    in.accepts_arguments = [](const std::string& name, const std::string& args) {
      return name == "read_file" && args == R"({"path":"example.txt"})";
    };
    return in;
  };

  auto extract_status = [&](std::function<void()> fn) -> int32_t {
    try {
      fn();
      return 200;
    } catch (const kps::serve::borrowed::WideHttpStatusError& e) {
      return e.http_status;
    } catch (...) {
      return -1;
    }
  };

  int32_t st1 = 0, st2 = 0;
  std::atomic<int> ready_barrier{0};
  auto run_sync = [&](uint64_t req_id, uint32_t lane, uint64_t scope) {
    ready_barrier.fetch_add(1, std::memory_order_acq_rel);
    while (ready_barrier.load(std::memory_order_acquire) < 2) std::this_thread::yield();
    (void)peer::generate_turn(
        ctx, make_in(), false, req_id, {}, [] { return false; },
        kps::serve::borrowed::tool_tape::CacheAddress{lane, scope}, true);
  };
  std::thread t1([&] { st1 = extract_status([&] { run_sync(801, 1u, 0x801ULL); }); });
  std::thread t2([&] { st2 = extract_status([&] { run_sync(802, 2u, 0x802ULL); }); });
  t1.join();
  t2.join();

  // BOTH siblings MUST observe 503 cleanly (never 400 unknown request_id), and multi_prefill MUST have fired!
  assert(backend.multi_prefill_failures() >= 1u);
  assert(st1 == 503 && st2 == 503);

  // Subsequent request on the same executor MUST still succeed cleanly!
  backend.set_fail_multi_prefill(false);
  const auto res3 = peer::generate_turn(
      ctx, make_in(), false, /*request_id=*/803, {}, [] { return true; },
      kps::serve::borrowed::tool_tape::CacheAddress{1u, 0x803ULL}, false);
  assert(res3.tool_name == "read_file" && res3.arguments == R"({"path":"example.txt"})");

  kps::serve::borrowed::tool_tape::empty(sock.client_out,
                                         kps::serve::borrowed::tool_tape::Kind::shutdown);
  (void)peer::read_frame_from<uint8_t>(sock.client_in, peer::read_header_from(sock.client_in),
                                       kps::serve::borrowed::tool_tape::Kind::closed, 0u);
  exec_thread.join();
  std::cout << "FULLSTACK_MULTI_PREFILL_503_ISOLATION_PASS st1=" << st1 << " st2=" << st2 << '\n';
}

// ---------------------------------------------------------------------------
// Test 6: --kv-quant/--kv-mode + ANNUL_KV_QUANT/ANNUL_VELLUM_KV_MODE parsing,
//         64-lane elastic & multi_draft_limit parsing, unified Vellum/Inkwell
//         TQ4/TQ8/FP16 support, & C=4 Inkwell packed prefill + inline multi_draft
//         settlement (zero Kind::keep round-trips!)
// ---------------------------------------------------------------------------

void test_kv_mode_cli_and_c4_packed_batching() {
  // 1. CLI & env parsing (preserving 8-arg --tool-managed-cache & 64-lane Vellum contract).
  assert(exec::parse_kv_quant_mode("fp16") == VellumKvQuantMode::FP16);
  assert(exec::parse_kv_quant_mode("tq8") == VellumKvQuantMode::TQ8);
  assert(exec::parse_kv_quant_mode("q8_0") == VellumKvQuantMode::TQ8);
  assert(exec::parse_kv_quant_mode("tq4") == VellumKvQuantMode::TQ4);
  assert(exec::parse_kv_quant_mode("turboquant4") == VellumKvQuantMode::TQ4);
  bool bad_mode_threw = false;
  try {
    (void)exec::parse_kv_quant_mode("fp8_bad");
  } catch (const std::invalid_argument&) {
    bad_mode_threw = true;
  }
  assert(bad_mode_threw);

  auto run_cli = [](std::vector<std::string> args) {
    std::vector<char*> ptrs;
    ptrs.reserve(args.size());
    for (auto& s : args) ptrs.push_back(s.data());
    return exec::parse_executor_cli(static_cast<int>(ptrs.size()), ptrs.data());
  };

  ::unsetenv("ANNUL_KV_QUANT");
  ::unsetenv("ANNUL_VELLUM_KV_MODE");
  ::unsetenv("ANNUL_VELLUM_KV_POOL_TOKENS");
  ::unsetenv("ANNUL_WIDE_MULTI_DRAFT_LIMIT");
  {
    const auto p = run_cli({"annul_vellum_executor", "--tool-managed-cache", "model.gguf",
                            "499968", "8192", "draft.gguf", "4", "32768"});
    assert(p.cfg.managed && p.cfg.lanes == 4u && p.cfg.capacity == 499968);
    assert(p.cfg.global_kv_quant == VellumKvQuantMode::FP16 && p.cfg.kv_pool_tokens == 0u &&
           p.cfg.multi_proposal_schedule.empty());
  }
  {
    // Vellum 64-lane elastic ceiling must remain intact.
    const auto p64 = run_cli({"annul_vellum_executor", "--tool-managed-cache", "model.gguf",
                              "131072", "8192", "draft.gguf", "64", "32768"});
    assert(p64.cfg.managed && p64.cfg.lanes == 64u && p64.cfg.global_kv_quant == VellumKvQuantMode::FP16);
  }
  {
    const auto p = run_cli({"annul_vellum_executor", "--tool-managed-cache", "model.gguf",
                            "499968", "8192", "draft.gguf", "4", "32768", "--kv-quant", "tq8",
                            "--kv-pool-tokens", "1048576"});
    assert(p.cfg.global_kv_quant == VellumKvQuantMode::TQ8 && p.cfg.lanes == 4u &&
           p.cfg.kv_pool_tokens == 1048576u);
  }
  {
    const auto p = run_cli({"annul_vellum_executor", "--tool-managed-cache", "model.gguf",
                            "499968", "8192", "draft.gguf", "4", "32768", "--kv-mode=turboquant4",
                            "--kv-pool-tokens=2097152"});
    assert(p.cfg.global_kv_quant == VellumKvQuantMode::TQ4 && p.cfg.kv_pool_tokens == 2097152u);
  }
  ::setenv("ANNUL_KV_QUANT", "tq4", 1);
  ::setenv("ANNUL_VELLUM_KV_MODE", "q8_0", 1);
  ::setenv("ANNUL_VELLUM_KV_POOL_TOKENS", "786432", 1);
  ::setenv("ANNUL_WIDE_MULTI_DRAFT_LIMIT", "1,0", 1);
  {
    // ANNUL_KV_QUANT takes precedence over legacy ANNUL_VELLUM_KV_MODE; CLI overrides both.
    const auto p = run_cli({"annul_vellum_executor", "--tool-managed-cache", "model.gguf",
                            "499968", "8192", "draft.gguf", "4", "32768"});
    assert(p.cfg.global_kv_quant == VellumKvQuantMode::TQ4 && p.cfg.kv_pool_tokens == 786432u &&
           p.cfg.multi_proposal_schedule == (std::vector<int32_t>{1, 0}));
    const auto p2 = run_cli({"annul_vellum_executor", "--tool-managed-cache", "model.gguf",
                             "499968", "8192", "draft.gguf", "4", "32768", "--kv-quant", "fp16",
                             "--kv-pool-tokens", "524288"});
    assert(p2.cfg.global_kv_quant == VellumKvQuantMode::FP16 && p2.cfg.kv_pool_tokens == 524288u);
  }
  ::unsetenv("ANNUL_KV_QUANT");
  {
    const auto p3 = run_cli({"annul_vellum_executor", "--tool-managed-cache", "model.gguf",
                             "499968", "8192", "draft.gguf", "4", "32768"});
    assert(p3.cfg.global_kv_quant == VellumKvQuantMode::TQ8);
  }
  ::unsetenv("ANNUL_VELLUM_KV_MODE");
  ::unsetenv("ANNUL_VELLUM_KV_POOL_TOKENS");
  ::unsetenv("ANNUL_WIDE_MULTI_DRAFT_LIMIT");

  bool bad_cli_threw = false;
  try {
    (void)run_cli({"annul_vellum_executor", "--tool-managed-cache", "model.gguf",
                   "499968", "8192", "draft.gguf", "4", "32768", "--kv-quant", "bogus"});
  } catch (const std::invalid_argument&) {
    bad_cli_threw = true;
  }
  assert(bad_cli_threw);

  // 2. Unified Wave 10 TQ4/TQ8/FP16: BOTH Vellum (is_looped=true) and Inkwell
  //    (is_looped=false) compose cleanly onto Atlas's turboquant_kv.hpp!
  {
    TinyVellumWorld world;
    world.build(99u);
    for (VellumKvQuantMode mode :
         {VellumKvQuantMode::FP16, VellumKvQuantMode::TQ8, VellumKvQuantMode::TQ4}) {
      VellumHipEngine vellum_eng;
      VellumHipInitOptions v_opts{};
      v_opts.max_slots = 1;
      v_opts.max_ctx_per_slot = 512;
      v_opts.global_kv_quant = mode;
      std::string v_err;
      assert(vellum_eng.init(v_opts, v_err));
      assert(vellum_eng.load_synthetic_model(world.model, v_err));
      vellum_eng.shutdown();
    }

    // Inkwell synthetic model accepts TQ4 + kv_pool_tokens!
    TinyVellumWorld ink_world;
    ink_world.build(101u);
    ink_world.model.arch.is_looped = false;
    ink_world.model.arch.n_visits = 2;
    ink_world.model.arch.head_dim = 128;
    ink_world.model.arch.n_q_heads = 24;
    ink_world.model.arch.n_kv_heads = 4;
    ink_world.model.visit_to_phys = {0, 1};
    const int32_t iD = ink_world.model.arch.hidden;
    const int32_t iH = ink_world.model.arch.n_q_heads;
    const int32_t iKV = ink_world.model.arch.n_kv_heads;
    const int32_t ihd = ink_world.model.arch.head_dim;
    for (size_t l = 0; l < 2; ++l) {
      auto& b = ink_world.lbufs[l];
      auto& ls = ink_world.model.layers[l];
      b.w_q.assign(static_cast<size_t>(iH * ihd * iD), f32_to_bf16(0.02f));
      b.w_k.assign(static_cast<size_t>(iKV * ihd * iD), f32_to_bf16(0.02f));
      b.w_v.assign(static_cast<size_t>(iKV * ihd * iD), f32_to_bf16(0.02f));
      b.w_gate.assign(static_cast<size_t>(iH * ihd * iD), f32_to_bf16(0.02f));
      b.w_o.assign(static_cast<size_t>(iD * iH * ihd), f32_to_bf16(0.02f));
      b.w_rel.assign(static_cast<size_t>(iH * ink_world.model.arch.d_rel * iD), f32_to_bf16(0.02f));
      b.sink_logits.assign(static_cast<size_t>(iH), 0.1f);
      b.k_conv.assign(static_cast<size_t>(iKV * ihd * 4), 0.25f);
      b.v_conv.assign(static_cast<size_t>(iKV * ihd * 4), 0.25f);
      ls.w_q = b.w_q.data();
      ls.w_k = b.w_k.data();
      ls.w_v = b.w_v.data();
      ls.w_gate = b.w_gate.data();
      ls.w_o = b.w_o.data();
      ls.w_rel = b.w_rel.data();
      ls.sink_logits = b.sink_logits.data();
      ls.k_conv = b.k_conv.data();
      ls.v_conv = b.v_conv.data();
    }
    VellumHipEngine ink_eng;
    VellumHipInitOptions ink_opts{};
    ink_opts.max_slots = 2;
    ink_opts.max_ctx_per_slot = 4096;
    ink_opts.kv_pool_tokens = 2048u;
    ink_opts.global_kv_quant = VellumKvQuantMode::TQ4;
    std::string ink_err;
    assert(ink_eng.init(ink_opts, ink_err));
    assert(ink_eng.load_synthetic_model(ink_world.model, ink_err));
    ink_eng.shutdown();
  }

  // 3. C=4 Inkwell fullstack loopback: verify 4x512 packed multi_prefill (<=2048 rows) AND
  //    inline multi_draft settlement (ANNUL_WIDE_SETTLE_AND_NEXT=on -> keep_settlements == 0!).
  ::setenv("ANNUL_WIDE_SETTLE_AND_NEXT", "on", 1);
  ::setenv("ANNUL_WIDE_DSPARK_MIXED", "on", 1);
  ::setenv("ANNUL_WIDE_MIXA_MIXED_GPU_FRAME", "on", 1);
  ::setenv("ANNUL_WIDE_MIXA_PAIRED_GPU_PREFILL", "on", 1);

  const auto tok = make_synthetic_inkling_tokenizer();
  const auto ink_vocab = std::make_shared<const kps::keel::NativeInklingVocabulary>(
      kps::keel::build_inkling_constraint_vocabulary(tok));
  const std::string target_tool_str =
      "<|message_model|>read_file<|content_invoke_tool_json|>"
      "{\"name\":\"read_file\",\"args\":{\"path\":\"example.txt\"}}<|end_message|>";
  const auto target_u64 = kps::keel::tokenize(tok, target_tool_str, false, true);
  std::vector<int32_t> target_seq;
  target_seq.reserve(target_u64.size());
  for (uint64_t id : target_u64) target_seq.push_back(static_cast<int32_t>(id));

  ScriptedToolBackend backend(static_cast<int32_t>(tok.tokens.size()), target_seq,
                              static_cast<int32_t>(ink_vocab->content_text_id),
                              /*is_looped=*/false, /*inkwell_dspark_v2=*/true);
  VellumHipInitOptions init_opts{};
  init_opts.max_slots = 4;
  init_opts.max_ctx_per_slot = 8192;
  init_opts.kv_pool_tokens = 16384u;
  init_opts.global_kv_quant = VellumKvQuantMode::TQ4;
  std::string err;
  assert(backend.init(init_opts, err));

  MappedScratchFile scratch(4u, "c4_packed");
  SocketTapePair sock;

  exec::ExecutorConfig cfg;
  cfg.lanes = 4u;
  cfg.capacity = 8192;
  cfg.prefill_width = 8192;
  cfg.draw_limit = 256;
  cfg.proposal_limit = 2;
  cfg.enable_cache = true;
  cfg.allow_cold_in_cache = true;
  cfg.enable_dspark = true;
  cfg.sampled_proposals = true;
  cfg.ready_prefix = false;
  cfg.mixed_gpu_frame = true;
  cfg.join_settle = true;
  cfg.allow_mixed_draft = true;
  cfg.signed_cache = true;
  cfg.managed = true;
  cfg.global_kv_quant = VellumKvQuantMode::TQ4;
  cfg.kv_pool_tokens = 16384u;
  cfg.mapped_rows_path = scratch.path;

  exec::VellumExecutorSession session(backend, cfg);
  std::thread exec_thread([&] {
    const int rc = session.run(sock.server_in, sock.server_out);
    assert(rc == 0);
  });

  peer::MappedVerifyRows peer_mapped(false, scratch.path.c_str());
  const auto ready = peer::read_frame_from<int32_t>(
      sock.client_in, peer::read_header_from(sock.client_in),
      kps::serve::borrowed::tool_tape::Kind::ready, 4u);
  assert(ready.size() == 4u && ready[1] == 4);

  peer::FairTape tape_mutex;
  peer::MixedTurns turns;
  peer::WideDecodePair cohort;
  peer::WideMultiDraftCohort multi_cohort;
  peer::WidePrefixCohort multi_prefix_cohort;

  peer::TurnContext ctx{
      tok,
      ink_vocab,
      sock.client_in,
      sock.client_out,
      tape_mutex,
      peer_mapped,
      turns,
      &cohort,
      nullptr,
      &multi_cohort,
      nullptr,
      static_cast<size_t>(8192 - 256),
      tok.tokens.size(),
      /*ready_prefix=*/false,
      /*mixed_gpu_frame=*/true,
      /*max_lanes=*/4u,
      &multi_prefix_cohort,
      256,
      /*dynamic_prompt_budget=*/true,
  };

  std::string long_msg = "Call read_file on example.txt. ";
  for (int i = 0; i < 180; ++i) long_msg += "Padding context segment. ";
  auto make_in = [&](int idx) {
    peer::MiniWideToolInput in;
    in.messages_json = "[{\"role\":\"user\",\"content\":" +
                       kps::serve::detail::json_quote_utf8(long_msg + std::to_string(idx)) + "}]";
    in.tools_json =
        "[{\"type\":\"function\",\"function\":{\"name\":\"read_file\","
        "\"description\":\"Read a file\","
        "\"parameters\":{\"type\":\"object\",\"properties\":{\"path\":{\"type\":\"string\"}},"
        "\"required\":[\"path\"],\"additionalProperties\":false}}}]";
    in.tool_choice = peer::MiniWideToolChoice::required;
    in.temperature = 0.0f;
    in.draw_limit = 128;
    in.accepts_arguments = [](const std::string& name, const std::string& args) {
      return name == "read_file" && args == R"({"path":"example.txt"})";
    };
    return in;
  };

  std::array<peer::MiniWideToolResult, 4> res{};
  std::atomic<int> start_barrier{0};
  std::array<std::thread, 4> callers;
  for (int i = 0; i < 4; ++i) {
    callers[static_cast<size_t>(i)] = std::thread([&, i] {
      start_barrier.fetch_add(1, std::memory_order_acq_rel);
      while (start_barrier.load(std::memory_order_acquire) < 4) std::this_thread::yield();
      res[static_cast<size_t>(i)] = peer::generate_turn(
          ctx, make_in(i), false, static_cast<uint64_t>(901 + i), {}, [] { return false; },
          kps::serve::borrowed::tool_tape::CacheAddress{static_cast<uint32_t>(i + 1),
                                                        static_cast<uint64_t>(0x901 + i)},
          /*park_cache=*/true);
    });
  }
  for (auto& t : callers) t.join();
  for (int i = 0; i < 4; ++i) {
    assert(res[static_cast<size_t>(i)].tool_name == "read_file" &&
           res[static_cast<size_t>(i)].arguments == R"({"path":"example.txt"})");
  }

  // Packed multi_prefill MUST stay <= 2048 rows total and multi_draft MUST settle inline
  // without legacy Kind::keep round-trips!
  assert(backend.multi_prefill_calls() >= 1u);
  assert(backend.max_multi_prefill_rows() > 0 && backend.max_multi_prefill_rows() <= 2048);
  assert(session.stats().multi_draft_calls >= 1u);
  assert(session.stats().settle_token_calls >= 1u);
  assert(session.stats().keep_settlements == 0u);

  kps::serve::borrowed::tool_tape::empty(sock.client_out,
                                         kps::serve::borrowed::tool_tape::Kind::shutdown);
  (void)peer::read_frame_from<uint8_t>(sock.client_in, peer::read_header_from(sock.client_in),
                                       kps::serve::borrowed::tool_tape::Kind::closed, 0u);
  exec_thread.join();

  ::unsetenv("ANNUL_WIDE_SETTLE_AND_NEXT");
  ::unsetenv("ANNUL_WIDE_DSPARK_MIXED");
  ::unsetenv("ANNUL_WIDE_MIXA_MIXED_GPU_FRAME");
  ::unsetenv("ANNUL_WIDE_MIXA_PAIRED_GPU_PREFILL");

  std::cout << "FULLSTACK_KV_MODE_AND_C4_PACKED_PASS multi_prefill="
            << backend.multi_prefill_calls()
            << " max_pf_rows=" << backend.max_multi_prefill_rows()
            << " multi_draft=" << session.stats().multi_draft_calls
            << " inline_settle=" << session.stats().settle_token_calls
            << " keep_roundtrips=" << session.stats().keep_settlements << '\n';
}

void test_unrecoverable_kfd_fault_detection_and_exit() {
  // 1. Helper classifies unrecoverable KFD/AQL faults vs recoverable 503s.
  assert(exec::is_unrecoverable_kfd_fault("KFD runtime previously faulted"));
  assert(exec::is_unrecoverable_kfd_fault(
      "VellumHipEngine::commit_slot: KFD runtime previously faulted"));
  assert(exec::is_unrecoverable_kfd_fault("KFD signal wait timeout after 30000 ms"));
  assert(exec::is_unrecoverable_kfd_fault("KFD WAIT_EVENTS timeout after 300000 ms"));
  assert(exec::is_unrecoverable_kfd_fault("AMDKFD_IOC_WAIT_EVENTS failed (errno=11)"));
  assert(exec::is_unrecoverable_kfd_fault("AQL ring backpressure timeout (wptr=1)"));
  assert(exec::is_unrecoverable_kfd_fault("Null AQL completion signal"));
  assert(exec::is_unrecoverable_kfd_fault("KfdRuntime not initialized"));

  assert(!exec::is_unrecoverable_kfd_fault(""));
  assert(!exec::is_unrecoverable_kfd_fault("kv_pool_exhausted"));
  assert(!exec::is_unrecoverable_kfd_fault("multi_prefill kv pool exhausted"));
  assert(!exec::is_unrecoverable_kfd_fault("no free slot available for cache_prompt"));
  assert(!exec::is_unrecoverable_kfd_fault("all executor slots active"));
  assert(!exec::is_unrecoverable_kfd_fault("backend prefill forward failed: slot busy"));

  // 2. End-to-end executor session emits 503 Kind::error and exits non-zero (rc=2) on KFD fault
  //    instead of remaining a permanent 503 /health=listening zombie.
  const auto tok = make_synthetic_inkling_tokenizer();
  const auto ink_vocab = std::make_shared<const kps::keel::NativeInklingVocabulary>(
      kps::keel::build_inkling_constraint_vocabulary(tok));
  const std::vector<int32_t> target_seq{static_cast<int32_t>(ink_vocab->content_text_id), 10, 11};
  ScriptedToolBackend backend(static_cast<int32_t>(tok.tokens.size()), target_seq,
                              static_cast<int32_t>(ink_vocab->content_text_id),
                              /*is_looped=*/false, /*inkwell_dspark_v2=*/true);
  VellumHipInitOptions init_opts{};
  init_opts.max_slots = 2;
  init_opts.max_ctx_per_slot = 512;
  std::string err;
  assert(backend.init(init_opts, err));
  backend.set_fail_kfd_fault(true);

  SocketTapePair sock;
  exec::ExecutorConfig cfg;
  cfg.lanes = 2u;
  cfg.capacity = 512;
  cfg.prefill_width = 128;
  cfg.draw_limit = 64;
  cfg.proposal_limit = 2;
  cfg.enable_cache = true;
  cfg.allow_cold_in_cache = true;
  cfg.signed_cache = true;
  cfg.managed = true;

  exec::VellumExecutorSession session(backend, cfg);
  int exec_rc = -1;
  std::thread exec_thread([&] { exec_rc = session.run(sock.server_in, sock.server_out); });

  const auto ready = peer::read_frame_from<int32_t>(
      sock.client_in, peer::read_header_from(sock.client_in),
      kps::serve::borrowed::tool_tape::Kind::ready, 4u);
  assert(!ready.empty());

  const std::array<int32_t, 3> prompt{1, 2, 3};
  exec::write_frame(sock.client_out, exec::Kind::prompt, prompt.data(), prompt.size(),
                    /*request_id=*/42ULL);

  const auto hdr = exec::read_header(sock.client_in, 42ULL);
  assert(hdr.kind == static_cast<uint32_t>(exec::Kind::error));
  assert(hdr.request_id == 42ULL);
  const auto payload = exec::read_frame<uint8_t>(sock.client_in, hdr, exec::Kind::error, 4100u);
  int32_t http_status = 0;
  std::memcpy(&http_status, payload.data(), sizeof(http_status));
  const std::string err_msg(reinterpret_cast<const char*>(payload.data() + sizeof(http_status)),
                            payload.size() - sizeof(http_status));
  assert(http_status == 503);
  assert(err_msg.find("KFD signal wait timeout") != std::string::npos);

  exec_thread.join();
  assert(exec_rc == 2);
  assert(session.fatal_fault());

  std::cout << "FULLSTACK_KFD_FAULT_EXIT_PASS rc=" << exec_rc << " status=" << http_status << '\n';
}

void test_inkwell_park_rollback_swa_guard_fallback_and_kfd_fault() {
  const auto tok = make_synthetic_inkling_tokenizer();
  const auto ink_vocab = std::make_shared<const kps::keel::NativeInklingVocabulary>(
      kps::keel::build_inkling_constraint_vocabulary(tok));
  const std::vector<int32_t> target_seq{static_cast<int32_t>(ink_vocab->content_text_id), 10, 11};
  const int32_t vocab_n = static_cast<int32_t>(tok.tokens.size());

  // 1. Recoverable rollback_slot failure after generating 1025 tokens (> swa_guard 1024):
  //    handle_release falls back cleanly to wipe (no throw/crash) and subsequent turns succeed.
  {
    ScriptedToolBackend backend(vocab_n, target_seq,
                                static_cast<int32_t>(ink_vocab->content_text_id),
                                /*is_looped=*/false, /*inkwell_dspark_v2=*/true);
    VellumHipInitOptions init_opts{};
    init_opts.max_slots = 2;
    init_opts.max_ctx_per_slot = 4096;
    std::string err;
    assert(backend.init(init_opts, err));
    assert(backend.load_dspark("synthetic", err));
    backend.set_max_rollback_delta(1024);

    SocketTapePair sock;
    exec::ExecutorConfig cfg;
    cfg.lanes = 2u;
    cfg.capacity = 4096;
    cfg.prefill_width = 128;
    cfg.draw_limit = 2048;
    cfg.proposal_limit = 2;
    cfg.enable_cache = true;
    cfg.allow_cold_in_cache = true;
    cfg.enable_dspark = false;
    cfg.signed_cache = true;
    cfg.managed = true;

    exec::VellumExecutorSession session(backend, cfg);
    int exec_rc = -1;
    std::thread exec_thread([&] { exec_rc = session.run(sock.server_in, sock.server_out); });

    const auto ready = peer::read_frame_from<int32_t>(
        sock.client_in, peer::read_header_from(sock.client_in),
        kps::serve::borrowed::tool_tape::Kind::ready, 4u);
    assert(!ready.empty());

    std::vector<int32_t> prompt(16, 10);
    auto run_signed_prefill_and_decode = [&](uint64_t req_id, int decode_tokens,
                                             int32_t expected_cached) {
      const auto addr = exec::encode_cache_address({1u, 0x301ULL});
      std::vector<int32_t> cp(addr.begin(), addr.end());
      cp.insert(cp.end(), prompt.begin(), prompt.end());
      exec::write_frame(sock.client_out, exec::Kind::cache_prompt, cp.data(), cp.size(), req_id);
      const auto cinfo = exec::read_frame<int32_t>(
          sock.client_in, exec::read_header(sock.client_in, req_id), exec::Kind::cache_info, 1u);
      assert(cinfo.size() == 1u && cinfo[0] == expected_cached);

      exec::write_frame(sock.client_out, exec::Kind::prefill_more, prompt.data(), 14u, req_id);
      (void)exec::read_frame<uint8_t>(sock.client_in, exec::read_header(sock.client_in, req_id),
                                      exec::Kind::prefix_ready, 0u);
      exec::write_empty(sock.client_out, exec::Kind::prefill_seal, req_id);
      (void)exec::read_frame<uint8_t>(sock.client_in, exec::read_header(sock.client_in, req_id),
                                      exec::Kind::prefix_ready, 0u);
      exec::write_frame(sock.client_out, exec::Kind::prefill_more, &prompt[14], 1u, req_id);
      (void)exec::read_frame<uint8_t>(sock.client_in, exec::read_header(sock.client_in, req_id),
                                      exec::Kind::prefix_ready, 0u);
      exec::write_frame(sock.client_out, exec::Kind::prefill_last, &prompt[15], 1u, req_id);
      const auto pf_logits = exec::read_frame<float>(
          sock.client_in, exec::read_header(sock.client_in, req_id), exec::Kind::logits,
          static_cast<size_t>(vocab_n));
      assert(pf_logits.size() == static_cast<size_t>(vocab_n));

      const int32_t tok_id = 10;
      for (int i = 0; i < decode_tokens; ++i) {
        exec::write_frame(sock.client_out, exec::Kind::plain_token, &tok_id, 1u, req_id);
        const auto d_logits = exec::read_frame<float>(
            sock.client_in, exec::read_header(sock.client_in, req_id), exec::Kind::logits,
            static_cast<size_t>(vocab_n));
        assert(d_logits.size() == static_cast<size_t>(vocab_n));
      }
    };

    // Request 301 generates 1025 tokens (> 1024 swa_guard) and requests park_request.
    run_signed_prefill_and_decode(301ULL, 1025, 0);
    exec::write_empty(sock.client_out, exec::Kind::park_request, 301ULL);
    (void)exec::read_frame<uint8_t>(sock.client_in, exec::read_header(sock.client_in, 301ULL),
                                    exec::Kind::released, 0u);
    assert(!session.fatal_fault());
    assert(!session.slot_parked(0u));
    assert(session.stats().park_releases == 0u);
    assert(session.stats().done_wipes == 1u);

    // Request 302 reuses slot 0 cleanly (cache was wiped, cached == 0).
    run_signed_prefill_and_decode(302ULL, 2, 0);
    exec::write_empty(sock.client_out, exec::Kind::done, 302ULL);
    (void)exec::read_frame<uint8_t>(sock.client_in, exec::read_header(sock.client_in, 302ULL),
                                    exec::Kind::released, 0u);

    exec::write_empty(sock.client_out, exec::Kind::shutdown);
    (void)exec::read_frame<uint8_t>(sock.client_in, exec::read_header(sock.client_in, 1ULL),
                                    exec::Kind::closed, 0u);
    exec_thread.join();
    assert(exec_rc == 0);
  }

  // 2. Unrecoverable KFD fault during handle_release park rollback emits 503 and exits rc=2.
  {
    ScriptedToolBackend backend(vocab_n, target_seq,
                                static_cast<int32_t>(ink_vocab->content_text_id),
                                /*is_looped=*/false, /*inkwell_dspark_v2=*/true);
    VellumHipInitOptions init_opts{};
    init_opts.max_slots = 2;
    init_opts.max_ctx_per_slot = 512;
    std::string err;
    assert(backend.init(init_opts, err));
    assert(backend.load_dspark("synthetic", err));
    backend.set_kfd_fault_on_rollback(true);

    SocketTapePair sock;
    exec::ExecutorConfig cfg;
    cfg.lanes = 2u;
    cfg.capacity = 512;
    cfg.prefill_width = 128;
    cfg.draw_limit = 64;
    cfg.proposal_limit = 2;
    cfg.enable_cache = true;
    cfg.allow_cold_in_cache = true;
    cfg.enable_dspark = false;
    cfg.signed_cache = true;
    cfg.managed = true;

    exec::VellumExecutorSession session(backend, cfg);
    int exec_rc = -1;
    std::thread exec_thread([&] { exec_rc = session.run(sock.server_in, sock.server_out); });

    const auto ready = peer::read_frame_from<int32_t>(
        sock.client_in, peer::read_header_from(sock.client_in),
        kps::serve::borrowed::tool_tape::Kind::ready, 4u);
    assert(!ready.empty());

    const uint64_t req_id = 401ULL;
    const std::vector<int32_t> prompt(8, 10);
    const auto addr = exec::encode_cache_address({1u, 0x401ULL});
    std::vector<int32_t> cp(addr.begin(), addr.end());
    cp.insert(cp.end(), prompt.begin(), prompt.end());
    exec::write_frame(sock.client_out, exec::Kind::cache_prompt, cp.data(), cp.size(), req_id);
    (void)exec::read_frame<int32_t>(sock.client_in, exec::read_header(sock.client_in, req_id),
                                    exec::Kind::cache_info, 1u);
    exec::write_frame(sock.client_out, exec::Kind::prefill_more, prompt.data(), 6u, req_id);
    (void)exec::read_frame<uint8_t>(sock.client_in, exec::read_header(sock.client_in, req_id),
                                    exec::Kind::prefix_ready, 0u);
    exec::write_empty(sock.client_out, exec::Kind::prefill_seal, req_id);
    (void)exec::read_frame<uint8_t>(sock.client_in, exec::read_header(sock.client_in, req_id),
                                    exec::Kind::prefix_ready, 0u);
    exec::write_frame(sock.client_out, exec::Kind::prefill_more, &prompt[6], 1u, req_id);
    (void)exec::read_frame<uint8_t>(sock.client_in, exec::read_header(sock.client_in, req_id),
                                    exec::Kind::prefix_ready, 0u);
    exec::write_frame(sock.client_out, exec::Kind::prefill_last, &prompt[7], 1u, req_id);
    (void)exec::read_frame<float>(sock.client_in, exec::read_header(sock.client_in, req_id),
                                  exec::Kind::logits, static_cast<size_t>(vocab_n));
    const int32_t tok_id = 10;
    exec::write_frame(sock.client_out, exec::Kind::plain_token, &tok_id, 1u, req_id);
    (void)exec::read_frame<float>(sock.client_in, exec::read_header(sock.client_in, req_id),
                                  exec::Kind::logits, static_cast<size_t>(vocab_n));

    exec::write_empty(sock.client_out, exec::Kind::park_request, req_id);
    const auto hdr = exec::read_header(sock.client_in, req_id);
    assert(hdr.kind == static_cast<uint32_t>(exec::Kind::error));
    const auto payload = exec::read_frame<uint8_t>(sock.client_in, hdr, exec::Kind::error, 4100u);
    int32_t http_status = 0;
    std::memcpy(&http_status, payload.data(), sizeof(http_status));
    assert(http_status == 503);

    exec_thread.join();
    assert(exec_rc == 2);
    assert(session.fatal_fault());
  }

  std::cout << "FULLSTACK_PARK_ROLLBACK_FALLBACK_AND_KFD_PASS\n";
}

// ---------------------------------------------------------------------------
// Test 10: C>=2 multi_proposal_limit gating (1 and 0) + non-uniform draft min()
// ---------------------------------------------------------------------------
void test_c2_multi_draft_limit_and_nonuniform_draft_min() {
  struct NonUniformDraftBackend final : kps::keel::VellumHipBackend {
    VellumArchConfig arch_{};
    VellumDSparkConfig dspark_{};
    bool dspark_on{true};
    bool return_nonuniform{false};
    int32_t last_multi_max_draft{0};
    int32_t last_frame_decode_rows{0};
    int32_t last_frame_decode_owners{0};
    std::array<int32_t, 8> slot_pos{};

    NonUniformDraftBackend() {
      arch_.is_looped = false;
      arch_.n_phys_layers = 2;
      arch_.n_visits = 2;
      arch_.hidden = 64;
      arch_.inter = 64;
      arch_.stored_down_inter = 64;
      arch_.n_experts = 8;
      arch_.top_k = 2;
      arch_.n_q_heads = 4;
      arch_.n_kv_heads = 2;
      arch_.head_dim = 64;
      arch_.vocab_size = 64;
      arch_.vocab_padded = 64;
      arch_.vocab_unpadded = 64;
      arch_.swa_window = 64;
      arch_.swa_ring = 128;
      dspark_.is_inkwell_v2 = true;
    }

    bool init(const VellumHipInitOptions&, std::string&) override { return true; }
    bool load_model(std::string_view, std::string&) override { return true; }
    bool load_dspark(std::string_view, std::string&) override { return true; }
    void shutdown() noexcept override {}
    const VellumArchConfig& arch() const noexcept override { return arch_; }
    const VellumDSparkConfig& dspark_arch() const noexcept override { return dspark_; }
    const kps::keel::VellumHipDeviceInfo& device_info() const noexcept override {
      static const kps::keel::VellumHipDeviceInfo di{};
      return di;
    }
    bool dspark_ready() const noexcept override { return dspark_on; }
    kps::keel::VellumSlotState slot_state(int32_t s) const noexcept override {
      kps::keel::VellumSlotState st{};
      st.allocated = true;
      st.seq_len = slot_pos[static_cast<size_t>(s)];
      return st;
    }
    void invalidate_graphs() noexcept override {}
    bool alloc_slot(int32_t s, int32_t, uint64_t, std::string&) override {
      slot_pos[static_cast<size_t>(s)] = 0;
      return true;
    }
    void free_slot(int32_t) noexcept override {}
    bool reset_slot(int32_t s, uint64_t, std::string&) override {
      slot_pos[static_cast<size_t>(s)] = 0;
      return true;
    }
    bool save_seal_checkpoint(int32_t, int32_t, std::string&) override { return true; }
    bool snapshot_slot(int32_t, std::string&) override { return true; }
    bool rollback_slot(int32_t s, int32_t pos, std::string&) override {
      slot_pos[static_cast<size_t>(s)] = pos;
      return true;
    }
    bool commit_slot(int32_t s, int32_t keep, std::string&) override {
      slot_pos[static_cast<size_t>(s)] += keep;
      return true;
    }
    bool forward_mixed_frame(const VellumMixedFrame& f, kps::keel::VellumForwardOutput& out,
                             std::string&) override {
      last_frame_decode_owners = f.decode_owners;
      last_frame_decode_rows = (f.decode_owners > 0) ? f.decode[0].n_rows : 0;
      if (!out.logits.empty()) {
        std::fill(out.logits.begin(), out.logits.end(), 0.0f);
        const size_t rows = out.logits.size() / static_cast<size_t>(arch_.vocab_size);
        for (size_t r = 0; r < rows; ++r) {
          out.logits[r * static_cast<size_t>(arch_.vocab_size) + 7u] = 10.0f;
        }
      }
      return true;
    }
    bool dspark_draft_many(const kps::keel::VellumDSparkBatchRequest& req,
                           kps::keel::VellumDSparkBatchResult& res, std::string&) override {
      res.count = req.count;
      if (req.count >= 2) last_multi_max_draft = req.owners[0].max_draft;
      for (int32_t i = 0; i < req.count; ++i) {
        res.owners[static_cast<size_t>(i)].valid = true;
        int32_t nd = req.owners[static_cast<size_t>(i)].max_draft;
        if (return_nonuniform && req.count >= 2 && i == 1 && nd > 1) nd = 1;
        res.owners[static_cast<size_t>(i)].n_drafted = nd;
        for (int32_t r = 0; r < nd; ++r) {
          res.owners[static_cast<size_t>(i)].tokens[static_cast<size_t>(r)] = 7;
        }
      }
      return true;
    }
    bool synchronize(std::string&) override { return true; }
  };

  auto run_case = [](bool is_looped, std::vector<int32_t> sched, size_t k_owners, bool nonuniform,
                     int32_t expect_rows, int32_t expect_multi_draft_calls) {
    NonUniformDraftBackend backend;
    backend.arch_.is_looped = is_looped;
    backend.return_nonuniform = nonuniform;
    SocketTapePair sock;
    exec::ExecutorConfig cfg{};
    cfg.lanes = static_cast<uint32_t>(k_owners);
    cfg.capacity = 512;
    cfg.prefill_width = 512;
    cfg.draw_limit = 32;
    cfg.proposal_limit = 2;
    cfg.multi_proposal_schedule = std::move(sched);
    cfg.enable_cache = true;
    cfg.allow_cold_in_cache = true;
    cfg.enable_dspark = true;
    cfg.sampled_proposals = false;
    cfg.mixed_gpu_frame = true;
    cfg.join_settle = true;
    cfg.signed_cache = true;
    cfg.managed = true;

    exec::VellumExecutorSession session(backend, cfg);
    std::thread exec_thread([&] { assert(session.run(sock.server_in, sock.server_out) == 0); });
    (void)exec::read_frame<int32_t>(sock.client_in, exec::read_header(sock.client_in, 1),
                                    exec::Kind::ready, 4u);

    const std::vector<int32_t> prompt{5, 6};
    std::vector<exec::CohortToken> ct;
    for (size_t i = 0; i < k_owners; ++i) {
      const uint64_t rid = 11ULL + i;
      exec::write_frame(sock.client_out, exec::Kind::prompt, prompt.data(), prompt.size(), rid);
      (void)exec::read_frame<float>(sock.client_in, exec::read_header(sock.client_in, rid),
                                    exec::Kind::logits, 64u);
      ct.push_back(exec::CohortToken{rid, 7, 0});
    }

    exec::write_frame(sock.client_out, exec::Kind::multi_draft, ct.data(), ct.size(), 11ULL);
    for (size_t i = 0; i < k_owners; ++i) {
      const uint64_t rid = 11ULL + i;
      const auto h = exec::read_header(sock.client_in, rid);
      if (expect_rows > 1) {
        const auto props = exec::read_frame<int32_t>(sock.client_in, h, exec::Kind::proposals, 7u);
        assert(static_cast<int32_t>(props.size()) == expect_rows - 1);
        const auto vh = exec::read_header(sock.client_in, rid);
        (void)exec::read_frame<float>(sock.client_in, vh, exec::Kind::verify_rows,
                                      static_cast<size_t>(expect_rows) * 64u);
      } else {
        (void)exec::read_frame<float>(sock.client_in, h, exec::Kind::logits, 64u);
      }
    }

    exec::write_empty(sock.client_out, exec::Kind::shutdown, 1ULL);
    (void)exec::read_frame<uint8_t>(sock.client_in, exec::read_header(sock.client_in, 1ULL),
                                    exec::Kind::closed, 0u);
    exec_thread.join();
    assert(backend.last_frame_decode_owners == static_cast<int32_t>(k_owners));
    assert(backend.last_frame_decode_rows == expect_rows);
    assert(static_cast<int32_t>(session.stats().multi_draft_calls) == expect_multi_draft_calls);
  };

  // Case 1: non-uniform drafts (2 vs 1) clamp cleanly to min=1 (2 verify rows, not fallback to 1!)
  run_case(false, {}, 2u, true, 2, 1);
  // Case 2: Inkwell schedule {1, 0} -> K=2 gets dl=1 (2 verify rows), K=3 gets dl=0 (1 row!)
  run_case(false, {1, 0}, 2u, false, 2, 1);
  run_case(false, {1, 0}, 3u, false, 1, 0);
  // Case 3: Vellum (is_looped=true) MUST ignore Inkwell multi_proposal_schedule (keeps dl=2 -> 3 rows!)
  run_case(true, {0, 0}, 2u, false, 3, 1);
  // Case 4: Fullstack asymmetric C=2 loopback (short vs ~400-tok prompt, 20ms simulated GPU step).
  // Before the WideDecodeCohort post-tape coalesce fix, asymmetric C=2 locked into permanent 1-by-1
  // ping-pong (multi_draft_calls == 0). Prove it snaps into full K=2 multi_draft batching!
  {
    ::setenv("ANNUL_WIDE_SETTLE_AND_NEXT", "on", 1);
    ::setenv("ANNUL_WIDE_DSPARK_MIXED", "on", 1);
    ::setenv("ANNUL_WIDE_MIXA_MIXED_GPU_FRAME", "on", 1);
    const auto tok = make_synthetic_inkling_tokenizer();
    const auto ink_vocab = std::make_shared<const kps::keel::NativeInklingVocabulary>(
        kps::keel::build_inkling_constraint_vocabulary(tok));
    const std::string target_tool_str =
        "<|message_model|>read_file<|content_invoke_tool_json|>"
        "{\"name\":\"read_file\",\"args\":{\"path\":\"example.txt\"}}<|end_message|>";
    const auto target_u64 = kps::keel::tokenize(tok, target_tool_str, false, true);
    std::vector<int32_t> target_seq;
    for (uint64_t id : target_u64) target_seq.push_back(static_cast<int32_t>(id));

    ScriptedToolBackend backend(static_cast<int32_t>(tok.tokens.size()), target_seq,
                                static_cast<int32_t>(ink_vocab->content_text_id),
                                /*is_looped=*/false, /*inkwell_dspark_v2=*/true);
    backend.set_decode_delay_ms(20);
    VellumHipInitOptions init_opts{};
    init_opts.max_slots = 2;
    init_opts.max_ctx_per_slot = 4096;
    init_opts.global_kv_quant = VellumKvQuantMode::TQ4;
    std::string err;
    assert(backend.init(init_opts, err));
    assert(backend.load_dspark("synthetic", err));

    MappedScratchFile scratch(2u, "c2_asym");
    SocketTapePair sock;
    exec::ExecutorConfig cfg{};
    cfg.lanes = 2u;
    cfg.capacity = 4096;
    cfg.prefill_width = 4096;
    cfg.draw_limit = 256;
    cfg.proposal_limit = 2;
    cfg.enable_cache = true;
    cfg.allow_cold_in_cache = true;
    cfg.enable_dspark = true;
    cfg.sampled_proposals = true;
    cfg.mixed_gpu_frame = true;
    cfg.join_settle = true;
    cfg.allow_mixed_draft = true;
    cfg.signed_cache = true;
    cfg.managed = true;
    cfg.global_kv_quant = VellumKvQuantMode::TQ4;
    cfg.mapped_rows_path = scratch.path;

    exec::VellumExecutorSession session(backend, cfg);
    std::thread exec_thread([&] { assert(session.run(sock.server_in, sock.server_out) == 0); });

    peer::MappedVerifyRows peer_mapped(false, scratch.path.c_str());
    const auto ready = peer::read_frame_from<int32_t>(
        sock.client_in, peer::read_header_from(sock.client_in),
        kps::serve::borrowed::tool_tape::Kind::ready, 4u);
    assert(ready.size() == 4u && ready[1] == 2);

    peer::FairTape tape_mutex;
    peer::MixedTurns turns;
    peer::WideDecodePair cohort;
    peer::WideMultiDraftCohort multi_cohort;
    peer::TurnContext ctx{
        tok, ink_vocab, sock.client_in, sock.client_out, tape_mutex, peer_mapped, turns,
        &cohort, nullptr, &multi_cohort, nullptr, static_cast<std::size_t>(ready[0]),
        tok.tokens.size(), false, true, 2u, nullptr, 256, true};

    auto make_req = [](const std::string& extra) {
      kps::serve::borrowed::MiniWideToolInput in;
      in.messages_json =
          "[{\"role\":\"user\",\"content\":\"Use read_file on example.txt. " + extra + "\"}]";
      in.tools_json =
          "[{\"type\":\"function\",\"function\":{\"name\":\"read_file\",\"description\":"
          "\"Read a file\",\"parameters\":{\"type\":\"object\",\"properties\":{\"path\":"
          "{\"type\":\"string\"}},\"required\":[\"path\"],\"additionalProperties\":false}}}]";
      in.tool_choice = kps::serve::borrowed::MiniWideToolChoice::required;
      in.temperature = 0.0f;
      in.draw_limit = 128;
      in.accepts_arguments = [](const std::string& n, const std::string&) {
        return n == "read_file";
      };
      return in;
    };

    std::string long_pad;
    for (int i = 0; i < 120; ++i) long_pad += "alpha beta gamma ";

    kps::serve::borrowed::MiniWideToolResult r_short{}, r_long{};
    std::thread t_short([&] {
      r_short = peer::generate_turn(ctx, make_req("short"), false, 501ULL, {},
                                    [] { return false; }, {1u, 0x501ULL}, /*park_cache=*/false);
    });
    std::thread t_long([&] {
      std::this_thread::sleep_for(std::chrono::milliseconds(5));
      r_long = peer::generate_turn(ctx, make_req(long_pad), false, 502ULL, {},
                                   [] { return false; }, {2u, 0x502ULL}, /*park_cache=*/false);
    });
    t_short.join();
    t_long.join();

    exec::write_empty(sock.client_out, exec::Kind::shutdown, 1ULL);
    (void)exec::read_frame<uint8_t>(sock.client_in, exec::read_header(sock.client_in, 1ULL),
                                    exec::Kind::closed, 0u);
    exec_thread.join();

    assert(r_short.tool_name == "read_file" && r_long.tool_name == "read_file");
    // 501 runs ~8 solo steps while 502's 2304-tok prompt piggybacks via mixed_gpu_frame, then
    // ALL ~22 overlapping decode steps MUST lock into K=2 multi_draft (before fix: 0 multi_draft!).
    assert(session.stats().multi_draft_calls >= 20u);
    assert(session.stats().mixed_gpu_frames >= 1u);
    assert(session.stats().single_draft_calls <= 20u);
    std::cout << "FULLSTACK_C2_ASYMMETRIC_COALESCED_PASS multi_draft="
              << session.stats().multi_draft_calls
              << " single_draft=" << session.stats().single_draft_calls
              << " mixed_frames=" << session.stats().mixed_gpu_frames << '\n';
  }
  std::cout << "FULLSTACK_C2_MULTI_DRAFT_LIMIT_AND_NONUNIFORM_MIN_PASS\n";
}

void test_c4_dl0_mapped_mprt_mprl_and_warm_return() {
  ::setenv("ANNUL_WIDE_SETTLE_AND_NEXT", "on", 1);
  ::setenv("ANNUL_WIDE_DSPARK_MIXED", "on", 1);
  ::setenv("ANNUL_WIDE_MIXA_MIXED_GPU_FRAME", "on", 1);
  ::setenv("ANNUL_WIDE_MIXA_PAIRED_GPU_PREFILL", "on", 1);

  const auto tok = make_synthetic_inkling_tokenizer();
  const auto ink_vocab = std::make_shared<const kps::keel::NativeInklingVocabulary>(
      kps::keel::build_inkling_constraint_vocabulary(tok));
  const std::string target_text =
      "<|message_model|>read_file<|content_invoke_tool_json|>"
      "{\"name\":\"read_file\",\"args\":{\"path\":\"example.txt\"}}<|end_message|>";
  const auto target_u64 = kps::keel::tokenize(tok, target_text, false, true);
  std::vector<int32_t> target_seq;
  target_seq.reserve(target_u64.size());
  for (uint64_t id : target_u64) target_seq.push_back(static_cast<int32_t>(id));

  ScriptedToolBackend backend(static_cast<int32_t>(tok.tokens.size()), target_seq,
                              static_cast<int32_t>(ink_vocab->content_text_id),
                              /*is_looped=*/false, /*inkwell_dspark_v2=*/true);
  VellumHipInitOptions init_opts{};
  init_opts.max_slots = 4;
  init_opts.max_ctx_per_slot = 8192;
  init_opts.kv_pool_tokens = 16384u;
  init_opts.global_kv_quant = VellumKvQuantMode::TQ4;
  std::string err;
  assert(backend.init(init_opts, err));

  MappedScratchFile scratch(4u, "c4_dl0_mprt");
  SocketTapePair sock;

  exec::ExecutorConfig cfg;
  cfg.lanes = 4u;
  cfg.capacity = 8192;
  cfg.prefill_width = 8192;
  cfg.draw_limit = 256;
  cfg.proposal_limit = 2;
  cfg.multi_proposal_schedule = {0};  // dl=0 for K>=2 on Inkwell
  cfg.enable_cache = true;
  cfg.allow_cold_in_cache = true;
  cfg.enable_dspark = true;
  cfg.sampled_proposals = true;
  cfg.ready_prefix = false;
  cfg.mixed_gpu_frame = true;
  cfg.join_settle = true;
  cfg.allow_mixed_draft = true;
  cfg.signed_cache = true;
  cfg.managed = true;
  cfg.global_kv_quant = VellumKvQuantMode::TQ4;
  cfg.kv_pool_tokens = 16384u;
  cfg.mapped_rows_path = scratch.path;

  exec::VellumExecutorSession session(backend, cfg);
  std::thread exec_thread([&] { assert(session.run(sock.server_in, sock.server_out) == 0); });

  peer::MappedVerifyRows peer_mapped(false, scratch.path.c_str());
  const auto ready = peer::read_frame_from<int32_t>(
      sock.client_in, peer::read_header_from(sock.client_in),
      kps::serve::borrowed::tool_tape::Kind::ready, 4u);
  assert(ready.size() == 4u && ready[1] == 4);

  peer::FairTape tape_mutex;
  peer::MixedTurns turns;
  peer::WideDecodePair cohort;
  peer::WideMultiDraftCohort multi_cohort;
  peer::WideMultiDraftCohort prefill_last_cohort;
  peer::WidePrefixCohort multi_prefix_cohort;

  peer::TurnContext ctx{
      tok,
      ink_vocab,
      sock.client_in,
      sock.client_out,
      tape_mutex,
      peer_mapped,
      turns,
      &cohort,
      nullptr,
      &multi_cohort,
      nullptr,
      static_cast<size_t>(8192 - 256),
      tok.tokens.size(),
      /*ready_prefix=*/false,
      /*mixed_gpu_frame=*/true,
      /*max_lanes=*/4u,
      &multi_prefix_cohort,
      256,
      /*dynamic_prompt_budget=*/true,
      &prefill_last_cohort,
  };

  auto make_short_in = [&](int idx) {
    peer::MiniWideToolInput in;
    in.messages_json =
        "[{\"role\":\"user\",\"content\":\"Call read_file on example.txt. Lane " +
        std::to_string(idx) + "\"}]";
    in.tools_json =
        "[{\"type\":\"function\",\"function\":{\"name\":\"read_file\","
        "\"description\":\"Read a file\","
        "\"parameters\":{\"type\":\"object\",\"properties\":{\"path\":{\"type\":\"string\"}},"
        "\"required\":[\"path\"],\"additionalProperties\":false}}}]";
    in.tool_choice = peer::MiniWideToolChoice::required;
    in.temperature = 0.7f;  // also exercises fast min_p=0 top_p cutoff path
    in.top_p = 0.95f;
    in.seed = 42u + static_cast<uint64_t>(idx);
    in.draw_limit = 128;
    in.accepts_arguments = [](const std::string& name, const std::string& args) {
      return name == "read_file" && args == R"({"path":"example.txt"})";
    };
    return in;
  };

  std::array<peer::MiniWideToolResult, 4> res{};
  std::atomic<int> start_barrier{0};
  std::array<std::thread, 4> callers;
  for (int i = 0; i < 4; ++i) {
    callers[static_cast<size_t>(i)] = std::thread([&, i] {
      start_barrier.fetch_add(1, std::memory_order_acq_rel);
      while (start_barrier.load(std::memory_order_acquire) < 4) std::this_thread::yield();
      res[static_cast<size_t>(i)] = peer::generate_turn(
          ctx, make_short_in(i), false, static_cast<uint64_t>(1101 + i), {}, [] { return false; },
          kps::serve::borrowed::tool_tape::CacheAddress{static_cast<uint32_t>(i + 1),
                                                        static_cast<uint64_t>(0x1101 + i)},
          /*park_cache=*/true);
    });
  }
  for (auto& t : callers) t.join();
  for (int i = 0; i < 4; ++i) {
    assert(res[static_cast<size_t>(i)].tool_name == "read_file" &&
           res[static_cast<size_t>(i)].arguments == R"({"path":"example.txt"})");
  }

  // Short (<128) prompts MUST coalesce via MPRT + MPRL, publish via /dev/shm MappedVerifyRows,
  // and skip DSpark v2 tap capture on dl=0 decode frames!
  assert(backend.multi_prefill_calls() >= 1u);
  assert(backend.batched_plain_decode_frames() >= 2u);
  assert(backend.dl0_no_tap_frames() >= 1u);
  assert(session.stats().mapped_verify_publishes >= 8u);
  assert(session.stats().multi_draft_calls == 0u);
  assert(session.stats().park_releases == 4u);

  // Follow-up C=1 warm returning turn on parked lane 1 MUST restore clean DSpark taps & draft!
  const auto warm = peer::generate_turn(
      ctx, make_short_in(0), false, 1201ULL, {}, [] { return true; },
      kps::serve::borrowed::tool_tape::CacheAddress{1u, 0x1101ULL}, /*park_cache=*/true);
  assert(warm.tool_name == "read_file" && warm.cached_tokens > 0u);
  assert(session.stats().single_draft_calls >= 1u);

  kps::serve::borrowed::tool_tape::empty(sock.client_out,
                                         kps::serve::borrowed::tool_tape::Kind::shutdown);
  (void)peer::read_frame_from<uint8_t>(sock.client_in, peer::read_header_from(sock.client_in),
                                       kps::serve::borrowed::tool_tape::Kind::closed, 0u);
  exec_thread.join();

  ::unsetenv("ANNUL_WIDE_SETTLE_AND_NEXT");
  ::unsetenv("ANNUL_WIDE_DSPARK_MIXED");
  ::unsetenv("ANNUL_WIDE_MIXA_MIXED_GPU_FRAME");
  ::unsetenv("ANNUL_WIDE_MIXA_PAIRED_GPU_PREFILL");

  std::cout << "FULLSTACK_C4_DL0_MAPPED_MPRT_MPRL_PASS multi_pf=" << backend.multi_prefill_calls()
            << " dl0_notap=" << backend.dl0_no_tap_frames()
            << " mapped_pub=" << session.stats().mapped_verify_publishes
            << " warm_single_draft=" << session.stats().single_draft_calls << '\n';
}

}  // namespace

int main() {
  test_hip_engine_executor_mixed_multi_draft_lru();
  test_peer_to_executor_fullstack_loopback();
  test_peer_to_executor_inkwell_fullstack_loopback();
  test_inkwell_executor_lru_eviction_503_and_vocab_compaction();
  test_synthetic_inkling2_dspark_v2_fullstack();
  test_inkwell_multi_prefill_503_sibling_isolation();
  test_kv_mode_cli_and_c4_packed_batching();
  test_unrecoverable_kfd_fault_detection_and_exit();
  test_inkwell_park_rollback_swa_guard_fallback_and_kfd_fault();
  test_c2_multi_draft_limit_and_nonuniform_draft_min();
  test_c4_dl0_mapped_mprt_mprl_and_warm_return();
  std::cout << "ANNUL_VELLUM_FULLSTACK_PASS all=11\n";
  return 0;
}
