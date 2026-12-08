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
      dspark.layers[l] = {
          dl.w_qkv.data(), dl.w_o.data(), dl.w_gate.data(), dl.w_up.data(), dl.w_down.data(),
          dl.attn_norm.data(), dl.ffn_norm.data(), dl.q_norm.data(), dl.k_norm.data(),
      };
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
  ScriptedToolBackend(int32_t vocab_size, std::vector<int32_t> target_seq, int32_t decoy_ctrl_id)
      : target_seq_(std::move(target_seq)), decoy_ctrl_id_(decoy_ctrl_id) {
    arch_.vocab_size = vocab_size;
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
    auto& s = slots_[static_cast<size_t>(slot)];
    if (!s.state.allocated || target_seq_len < 0 || target_seq_len > s.state.seq_len) {
      err = "invalid rollback target";
      return false;
    }
    s.state.seq_len = target_seq_len;
    s.state.has_snapshot = false;
    if (static_cast<size_t>(target_seq_len) < s.history.size()) {
      s.history.resize(static_cast<size_t>(target_seq_len));
    }
    return true;
  }

  bool forward_mixed_frame(const VellumMixedFrame& frame, VellumForwardOutput& out,
                           std::string& err) override {
    if (!frame.validate(opts_.max_slots)) {
      err = "invalid mixed frame";
      return false;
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
};

void test_peer_to_executor_fullstack_loopback() {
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
                              static_cast<int32_t>(ink_vocab->content_text_id));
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
  peer::MiniWideToolResult r1{}, r2{};
  std::thread t1([&] {
    r1 = peer::generate_turn(
        ctx, make_tool_input("Turn A: read example.txt"), /*long_case=*/false,
        /*request_id=*/201, /*cancelled=*/{}, /*solo=*/[] { return false; },
        kps::serve::borrowed::tool_tape::CacheAddress{1u, 0x1111ULL}, /*park_cache=*/true);
  });
  std::thread t2([&] {
    r2 = peer::generate_turn(
        ctx, make_tool_input("Turn B: read example.txt"), /*long_case=*/false,
        /*request_id=*/202, /*cancelled=*/{}, /*solo=*/[] { return false; },
        kps::serve::borrowed::tool_tape::CacheAddress{2u, 0x2222ULL}, /*park_cache=*/true);
  });
  t1.join();
  t2.join();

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

  std::cout << "FULLSTACK_PEER_EXECUTOR_PASS multi_draft=" << session.stats().multi_draft_calls
            << " cache_hit_tokens=" << r3.cached_tokens
            << " post_done_cached=" << r4.cached_tokens
            << " mapped_pub=" << session.stats().mapped_verify_publishes << '\n';
}

}  // namespace

int main() {
  test_hip_engine_executor_mixed_multi_draft_lru();
  test_peer_to_executor_fullstack_loopback();
  std::cout << "ANNUL_VELLUM_FULLSTACK_PASS all=2\n";
  return 0;
}
