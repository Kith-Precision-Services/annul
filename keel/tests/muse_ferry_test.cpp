// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 KPS Authors
//
// Unit and loopback integration tests for kps::keel::muse_ferry (Annul Ferry).

#include "kps/keel/muse_ferry.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace {

#define FERRY_ASSERT(cond, msg)                                                      \
  do {                                                                               \
    if (!(cond)) {                                                                   \
      std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg));         \
      return 1;                                                                      \
    }                                                                                \
  } while (0)

uint64_t simple_prefix_head_hash(std::span<const int32_t> toks) {
  uint64_t h = 14695981039346656037ull;
  const size_t n = std::min<size_t>(toks.size(), 64u);
  for (size_t i = 0; i < n; ++i) {
    h ^= static_cast<uint64_t>(static_cast<uint32_t>(toks[i]));
    h *= 1099511628211ull;
  }
  return h;
}

int test_crypto_and_fp16() {
  using namespace kps::keel::muse_ferry;

  // FIPS 180-4 SHA-256 test vector ("abc")
  FerrySha256 sha;
  sha.update("abc", 3);
  const auto d = sha.finalize();
  const uint8_t expect_abc[32] = {
      0xba, 0x78, 0x16, 0xbf, 0x8f, 0x01, 0xcf, 0xea, 0x41, 0x41, 0x40, 0xde, 0x5d, 0xae, 0x22, 0x23,
      0xb0, 0x03, 0x61, 0xa3, 0x96, 0x17, 0x7a, 0x9c, 0xb4, 0x10, 0xff, 0x61, 0xf2, 0x00, 0x15, 0xad};
  FERRY_ASSERT(std::memcmp(d.data(), expect_abc, 32) == 0, "SHA-256('abc') test vector mismatch");

  // Salted tenant namespace isolation
  const auto ns_a = make_namespace_tag("salt-alpha", 0x123456789ABCDEF0ull, 101);
  const auto ns_b = make_namespace_tag("salt-alpha", 0x123456789ABCDEF0ull, 102);
  const auto ns_c = make_namespace_tag("salt-beta",  0x123456789ABCDEF0ull, 101);
  FERRY_ASSERT(ns_a != ns_b, "distinct page_marks must yield distinct namespace tags");
  FERRY_ASSERT(ns_a != ns_c, "distinct tenant salts must yield distinct namespace tags");

  // FP16 round-trip
  for (float v : {0.0f, -0.0f, 1.0f, -1.0f, 0.125f, -2.732421875f, 64.5f}) {
    const uint16_t h = ferry_f32_to_f16(v);
    const float back = ferry_f16_to_f32(h);
    FERRY_ASSERT(std::fabs(back - v) <= 1e-3f, "FP16 round-trip error");
  }
  return 0;
}

#if ANNUL_FERRY_HAS_POSIX_SOCKETS
bool connect_test_client(kps::keel::muse_ferry::MuseFerryHubServer& hub, bool tcp_ok,
                         kps::keel::muse_ferry::MuseFerryClient& cli) {
  if (tcp_ok) return true;
  int sv0[2]{-1, -1}, sv1[2]{-1, -1};
  if (::socketpair(AF_UNIX, SOCK_STREAM, 0, sv0) != 0 || ::socketpair(AF_UNIX, SOCK_STREAM, 0, sv1) != 0) return false;
  hub.attach_client_fd(sv0[0]);
  hub.attach_client_fd(sv1[0]);
  cli.attach_connected_fds(sv0[1], sv1[1]);
  return true;
}
#endif

int test_vault_streaming_and_tenant_isolation() {
#if !ANNUL_FERRY_HAS_POSIX_SOCKETS
  return 0;
#else
  using namespace kps::keel::muse_ferry;

  MuseFerryVaultEngine vault(64ull << 20, 4);
  MuseFerryHubServer hub(vault);
  std::string err;
  const bool tcp_ok = hub.start("127.0.0.1", 0, err);
  const std::string ep = tcp_ok ? ("127.0.0.1:" + std::to_string(hub.bound_port())) : "socketpair://spoke";
  MuseFerryClient spoke_a(ep, "cluster-secret");
  MuseFerryClient spoke_b(ep, "cluster-secret");
  FERRY_ASSERT(connect_test_client(hub, tcp_ok, spoke_a), "socketpair spoke_a failed");
  FERRY_ASSERT(connect_test_client(hub, tcp_ok, spoke_b), "socketpair spoke_b failed");

  double rtt_us = 0.0;
  FERRY_ASSERT(spoke_a.ping(rtt_us, err), err.c_str());

  // Construct a synthetic multi-chunk (> 256 KiB across 64 KiB frames!) BlendQ snapshot
  constexpr int32_t kFullLayers = 13;
  constexpr int32_t kFullToks = 384;
  constexpr uint32_t kKRb = 272;  // TQ8 (2 * 130 aligned 16)
  constexpr uint32_t kVRb = 144;  // TQ4 (2 * 66 aligned 16)
  constexpr int32_t kSwaLayers = 4;
  constexpr int32_t kSwaCount = 128;
  constexpr uint32_t kSwaRb = 512;

  std::vector<int32_t> toks(kFullToks);
  for (int32_t i = 0; i < kFullToks; ++i) toks[static_cast<size_t>(i)] = 1000 + i;

  std::vector<uint8_t> fk(static_cast<size_t>(kFullLayers) * kFullToks * kKRb);
  std::vector<uint8_t> fv(static_cast<size_t>(kFullLayers) * kFullToks * kVRb);
  std::vector<uint8_t> sk(static_cast<size_t>(kSwaLayers) * kSwaCount * kSwaRb);
  std::vector<uint8_t> sv(static_cast<size_t>(kSwaLayers) * kSwaCount * kSwaRb);
  for (size_t i = 0; i < fk.size(); ++i) fk[i] = static_cast<uint8_t>((i * 37u + 11u) & 0xFFu);
  for (size_t i = 0; i < fv.size(); ++i) fv[i] = static_cast<uint8_t>((i * 53u + 7u) & 0xFFu);
  for (size_t i = 0; i < sk.size(); ++i) sk[i] = static_cast<uint8_t>((i * 19u + 3u) & 0xFFu);
  for (size_t i = 0; i < sv.size(); ++i) sv[i] = static_cast<uint8_t>((i * 29u + 5u) & 0xFFu);

  const uint64_t arch_sig = 0xCAFEBABE13520128ull;
  const auto ns_tenant1 = make_namespace_tag(spoke_a.tenant_salt(), arch_sig, /*page_mark=*/77);
  const auto ns_tenant2 = make_namespace_tag(spoke_b.tenant_salt(), arch_sig, /*page_mark=*/88);

  FerrySnapshotWireMeta meta{};
  meta.ns_tag = ns_tenant1;
  meta.head_hash = simple_prefix_head_hash(toks);
  meta.arch_geom_sig = arch_sig;
  meta.n_tokens = kFullToks;
  meta.full_tokens = kFullToks;
  meta.swa_start = kFullToks - kSwaCount;
  meta.swa_count = kSwaCount;
  meta.max_written_pos = kFullToks;
  meta.swa_from = meta.swa_start;
  meta.page_mark = 77;
  meta.asked_rows = kFullToks;
  meta.is_standby = 1u;
  meta.full_lo_k_mode = static_cast<uint8_t>(FerryKvMode::Tq8);
  meta.full_lo_v_mode = static_cast<uint8_t>(FerryKvMode::Tq4);
  meta.n_heads = 32;
  meta.n_kv_heads = 2;
  meta.head_dim = 128;
  meta.swa_window = 128;
  meta.full_lo_layers = kFullLayers;
  meta.swa_layers = kSwaLayers;
  meta.full_lo_k_rb = kKRb;
  meta.full_lo_v_rb = kVRb;
  meta.swa_rb = kSwaRb;
  meta.full_k_bytes = fk.size();
  meta.full_v_bytes = fv.size();
  meta.swa_k_bytes = sk.size();
  meta.swa_v_bytes = sv.size();

  std::array<FerryConstSpan, 12> put_slabs{{
      {fk.data(), fk.size()}, {fv.data(), fv.size()},
      {nullptr, 0}, {nullptr, 0},
      {sk.data(), sk.size()}, {sv.data(), sv.size()},
      {nullptr, 0}, {nullptr, 0},
      {nullptr, 0}, {nullptr, 0}, {nullptr, 0}, {nullptr, 0},
  }};
  uint64_t snap_uid = 0;
  FERRY_ASSERT(spoke_a.put_snapshot(meta, toks, put_slabs, snap_uid, err), err.c_str());
  FERRY_ASSERT(snap_uid > 0u, "expected positive snap_uid");

  // Extend prompt by 16 tokens on Spoke B
  std::vector<int32_t> prompt2 = toks;
  for (int i = 0; i < 16; ++i) prompt2.push_back(9000 + i);

  // 1) Tenant 2 (different page_mark) MUST NOT match Tenant 1's snapshot!
  FerryMatchRespHdr miss_match{};
  FERRY_ASSERT(spoke_b.match_prefix(ns_tenant2, simple_prefix_head_hash(prompt2), arch_sig, prompt2, true, miss_match, err),
               err.c_str());
  FERRY_ASSERT(miss_match.snap_uid == 0u, "cross-tenant isolation violated: tenant 2 matched tenant 1 snapshot!");

  // 2) Tenant 1 on Spoke B MUST match all 384 prefix tokens!
  FerryMatchRespHdr hit_match{};
  FERRY_ASSERT(spoke_b.match_prefix(ns_tenant1, simple_prefix_head_hash(prompt2), arch_sig, prompt2, true, hit_match, err),
               err.c_str());
  FERRY_ASSERT(hit_match.snap_uid == snap_uid && hit_match.matched_tokens == kFullToks, "expected exact 384-token cross-spoke hit");

  // 3) Fetch full snapshot back on Spoke B and verify bit-exact byte equality
  FerryGetReqHdr greq{};
  greq.ns_tag = ns_tenant1;
  greq.snap_uid = snap_uid;
  greq.want_full_tokens = kFullToks;
  greq.want_rings = 1u;
  greq.want_df = 1u;
  greq.want_turn_mark = 1u;

  FerrySnapshotWireMeta got_meta{};
  std::vector<int32_t> got_toks;
  std::vector<uint8_t> got_fk, got_fv, got_sk, got_sv;
  const bool got_ok = spoke_b.get_snapshot_into(
      greq, got_meta, got_toks,
      [&](const FerrySnapshotWireMeta& m, std::vector<FerryMutSpan>& spans, std::string&) -> bool {
        got_fk.resize(static_cast<size_t>(m.full_k_bytes));
        got_fv.resize(static_cast<size_t>(m.full_v_bytes));
        got_sk.resize(static_cast<size_t>(m.swa_k_bytes));
        got_sv.resize(static_cast<size_t>(m.swa_v_bytes));
        spans.push_back({got_fk.data(), got_fk.size()});
        spans.push_back({got_fv.data(), got_fv.size()});
        spans.push_back({got_sk.data(), got_sk.size()});
        spans.push_back({got_sv.data(), got_sv.size()});
        return true;
      },
      err);
  FERRY_ASSERT(got_ok, err.c_str());
  FERRY_ASSERT(got_toks == toks, "restored tokens mismatch");
  FERRY_ASSERT(got_fk == fk && got_fv == fv && got_sk == sk && got_sv == sv,
               "restored BlendQ slabs are not bit-exact!");

  // 4) Also test partial prefix slice fetch (want_full_tokens = 200 < 384)
  greq.want_full_tokens = 200;
  greq.want_rings = 0u;
  std::vector<uint8_t> slice_fk, slice_fv;
  const bool slice_ok = spoke_b.get_snapshot_into(
      greq, got_meta, got_toks,
      [&](const FerrySnapshotWireMeta& m, std::vector<FerryMutSpan>& spans, std::string&) -> bool {
        slice_fk.resize(static_cast<size_t>(m.full_k_bytes));
        slice_fv.resize(static_cast<size_t>(m.full_v_bytes));
        spans.push_back({slice_fk.data(), slice_fk.size()});
        spans.push_back({slice_fv.data(), slice_fv.size()});
        return true;
      },
      err);
  FERRY_ASSERT(slice_ok, err.c_str());
  FERRY_ASSERT(got_meta.full_tokens == 200, "expected 200 sliced full_tokens");
  for (int32_t l = 0; l < kFullLayers; ++l) {
    const size_t row_span = 200u * kKRb;
    FERRY_ASSERT(std::memcmp(slice_fk.data() + static_cast<size_t>(l) * row_span,
                             fk.data() + static_cast<size_t>(l) * kFullToks * kKRb,
                             row_span) == 0,
                 "2D layer slice full_k mismatch");
  }

  hub.stop();
  return 0;
#endif
}

int test_nope_split_kv_exactness_and_fallback() {
#if !ANNUL_FERRY_HAS_POSIX_SOCKETS
  return 0;
#else
  using namespace kps::keel::muse_ferry;

  MuseFerryVaultEngine vault(128ull << 20, 4);
  MuseFerryHubServer hub(vault);
  std::string err;
  const bool tcp_ok = hub.start("127.0.0.1", 0, err);
  const std::string ep = tcp_ok ? ("127.0.0.1:" + std::to_string(hub.bound_port())) : "socketpair://split";
  MuseFerryClient client(ep, "split-kv-salt");
  FERRY_ASSERT(connect_test_client(hub, tcp_ok, client), "socketpair client failed");

  // Build synthetic BlendQ (K = TQ8, V = TQ4) 2-layer NoPE KV cache of T_total = 1536 tokens,
  // split at T_cut = 1200 on Remote Hub + T_loc = 336 on Local Spoke, tested at M = 8 (tree verify).
  constexpr int32_t n_layers = 2;
  constexpr int32_t n_heads = 32;
  constexpr int32_t n_kv = 2;
  constexpr int32_t T_total = 1536;
  constexpr int32_t T_cut = 1200;
  constexpr int32_t T_loc = T_total - T_cut;
  constexpr int32_t M = 8;
  constexpr uint32_t k_rb = 272;
  constexpr uint32_t v_rb = 144;

  std::mt19937 rng(42);
  std::uniform_int_distribution<int> q8_dist(-127, 127);
  std::uniform_int_distribution<int> q4_dist(0, 15);
  std::uniform_real_distribution<float> sc_dist(0.02f, 0.25f);
  std::uniform_real_distribution<float> q_dist(-1.0f, 1.0f);

  std::vector<uint8_t> full_k(static_cast<size_t>(n_layers) * T_total * k_rb, 0u);
  std::vector<uint8_t> full_v(static_cast<size_t>(n_layers) * T_total * v_rb, 0u);

  for (int32_t l = 0; l < n_layers; ++l) {
    for (int32_t t = 0; t < T_total; ++t) {
      uint8_t* kr = full_k.data() + (static_cast<size_t>(l) * T_total + static_cast<size_t>(t)) * k_rb;
      uint8_t* vr = full_v.data() + (static_cast<size_t>(l) * T_total + static_cast<size_t>(t)) * v_rb;
      for (int32_t h = 0; h < n_kv; ++h) {
        for (int d = 0; d < 128; ++d) {
          reinterpret_cast<int8_t*>(kr + static_cast<size_t>(h) * 128u)[d] = static_cast<int8_t>(q8_dist(rng));
        }
        const uint16_t ksc = ferry_f32_to_f16(sc_dist(rng));
        std::memcpy(kr + static_cast<size_t>(n_kv) * 128u + static_cast<size_t>(h) * 2u, &ksc, 2);

        for (int b = 0; b < 64; ++b) {
          const uint8_t lo = static_cast<uint8_t>(q4_dist(rng));
          const uint8_t hi = static_cast<uint8_t>(q4_dist(rng));
          (vr + static_cast<size_t>(h) * 64u)[b] = static_cast<uint8_t>(lo | (hi << 4));
        }
        const uint16_t vsc = ferry_f32_to_f16(sc_dist(rng));
        std::memcpy(vr + static_cast<size_t>(n_kv) * 64u + static_cast<size_t>(h) * 2u, &vsc, 2);
      }
    }
  }

  // Extract [0, T_cut) for Remote Hub and [T_cut, T_total) for Local Spoke
  std::vector<uint8_t> rem_k(static_cast<size_t>(n_layers) * T_cut * k_rb);
  std::vector<uint8_t> rem_v(static_cast<size_t>(n_layers) * T_cut * v_rb);
  std::vector<uint8_t> loc_k(static_cast<size_t>(n_layers) * T_loc * k_rb);
  std::vector<uint8_t> loc_v(static_cast<size_t>(n_layers) * T_loc * v_rb);
  for (int32_t l = 0; l < n_layers; ++l) {
    std::memcpy(rem_k.data() + static_cast<size_t>(l) * T_cut * k_rb,
                full_k.data() + static_cast<size_t>(l) * T_total * k_rb,
                static_cast<size_t>(T_cut) * k_rb);
    std::memcpy(rem_v.data() + static_cast<size_t>(l) * T_cut * v_rb,
                full_v.data() + static_cast<size_t>(l) * T_total * v_rb,
                static_cast<size_t>(T_cut) * v_rb);
    std::memcpy(loc_k.data() + static_cast<size_t>(l) * T_loc * k_rb,
                full_k.data() + (static_cast<size_t>(l) * T_total + T_cut) * k_rb,
                static_cast<size_t>(T_loc) * k_rb);
    std::memcpy(loc_v.data() + static_cast<size_t>(l) * T_loc * v_rb,
                full_v.data() + (static_cast<size_t>(l) * T_total + T_cut) * v_rb,
                static_cast<size_t>(T_loc) * v_rb);
  }

  const auto ns = make_namespace_tag(client.tenant_salt(), 0x55AA55AAull, 1);
  FerryMountSplitKvHdr mhdr{};
  mhdr.ns_tag = ns;
  mhdr.n_layers = n_layers;
  mhdr.n_tokens = T_cut;
  mhdr.n_heads = n_heads;
  mhdr.n_kv_heads = n_kv;
  mhdr.head_dim = 128;
  mhdr.k_mode = static_cast<uint8_t>(FerryKvMode::Tq8);
  mhdr.v_mode = static_cast<uint8_t>(FerryKvMode::Tq4);
  mhdr.k_row_bytes = k_rb;
  mhdr.v_row_bytes = v_rb;
  mhdr.k_slab_bytes = rem_k.size();
  mhdr.v_slab_bytes = rem_v.size();

  uint64_t sess_uid = 0;
  FERRY_ASSERT(client.mount_split_kv(mhdr, rem_k.data(), rem_v.data(), sess_uid, err), err.c_str());

  // Generate FP16-quantized Q_rot [M, n_heads, 128]
  std::vector<uint16_t> q_h(static_cast<size_t>(M) * n_heads * 128u);
  std::vector<float> q_f(q_h.size());
  for (size_t i = 0; i < q_h.size(); ++i) {
    q_h[i] = ferry_f32_to_f16(q_dist(rng));
    q_f[i] = ferry_f16_to_f32(q_h[i]);
  }

  for (int32_t l = 0; l < n_layers; ++l) {
    FERRY_ASSERT(client.begin_eval_split_kv_nope(ns, sess_uid, l, T_cut, M, n_heads, q_h, err), err.c_str());

    // Local spoke evaluates [T_cut, T_total) concurrently!
    const size_t qh = static_cast<size_t>(M) * n_heads;
    std::vector<float> o_loc(qh * 128u), m_loc(qh), l_loc(qh);
    compute_nope_split_kv_layer(
        nullptr, q_f.data(),
        loc_k.data() + static_cast<size_t>(l) * T_loc * k_rb,
        loc_v.data() + static_cast<size_t>(l) * T_loc * v_rb,
        T_loc, M, n_heads, n_kv, k_rb, v_rb, FerryKvMode::Tq8, FerryKvMode::Tq4,
        o_loc.data(), m_loc.data(), l_loc.data());

    std::vector<float> o_rem(qh * 128u), m_rem(qh), l_rem(qh);
    FERRY_ASSERT(client.finish_eval_split_kv_nope(M, n_heads, o_rem.data(), m_rem.data(), l_rem.data(), err), err.c_str());

    // Reference monolithic [0, T_total)
    std::vector<float> o_ref(qh * 128u), m_ref(qh), l_ref(qh);
    compute_nope_split_kv_layer(
        nullptr, q_f.data(),
        full_k.data() + static_cast<size_t>(l) * T_total * k_rb,
        full_v.data() + static_cast<size_t>(l) * T_total * v_rb,
        T_total, M, n_heads, n_kv, k_rb, v_rb, FerryKvMode::Tq8, FerryKvMode::Tq4,
        o_ref.data(), m_ref.data(), l_ref.data());

    // Merge remote + local exactly as k_muse_gqa16_flash_reduce_gate_meta does
    float max_diff = 0.0f;
    for (size_t i = 0; i < qh; ++i) {
      const float m_tot = std::max(m_rem[i], m_loc[i]);
      const float w_r = std::exp(m_rem[i] - m_tot);
      const float w_l = std::exp(m_loc[i] - m_tot);
      const float l_tot = w_r * l_rem[i] + w_l * l_loc[i];
      for (size_t d = 0; d < 128u; ++d) {
        const float merged = (w_r * o_rem[i * 128u + d] + w_l * o_loc[i * 128u + d]) / l_tot;
        const float gold = o_ref[i * 128u + d] / l_ref[i];
        max_diff = std::max(max_diff, std::fabs(merged - gold));
      }
    }
    FERRY_ASSERT(max_diff < 1e-5f, "Split-KV online softmax merge exceeded 1e-5f tolerance vs monolithic!");
  }

  // Hot-unplug fallback check: stop hub abruptly, verify client fails cleanly without crash/hang
  hub.stop();
  const bool after_stop = client.begin_eval_split_kv_nope(ns, sess_uid, 0, T_cut, M, n_heads, q_h, err);
  if (after_stop) {
    std::vector<float> dummy_o(static_cast<size_t>(M) * n_heads * 128u), dummy_m(M * n_heads), dummy_l(M * n_heads);
    FERRY_ASSERT(!client.finish_eval_split_kv_nope(M, n_heads, dummy_o.data(), dummy_m.data(), dummy_l.data(), err),
                 "expected clean disconnect error after hub stop");
  }
  FERRY_ASSERT(client.telemetry().fallbacks >= 1u, "expected fallback telemetry counter increment");
  return 0;
#endif
}

int test_named_owner_and_ttl_expiry() {
#if !ANNUL_FERRY_HAS_POSIX_SOCKETS
  return 0;
#else
  using namespace kps::keel::muse_ferry;

  MuseFerryVaultEngine vault(64ull << 20, 4);
  MuseFerryHubServer hub(vault);
  std::string err;
  const bool tcp_ok = hub.start("127.0.0.1", 0, err);
  const std::string ep = tcp_ok ? ("127.0.0.1:" + std::to_string(hub.bound_port())) : "socketpair://ttl";
  MuseFerryClient spoke_a(ep, "cluster-secret");
  MuseFerryClient spoke_b(ep, "cluster-secret");
  FERRY_ASSERT(connect_test_client(hub, tcp_ok, spoke_a), "socketpair spoke_a failed");
  FERRY_ASSERT(connect_test_client(hub, tcp_ok, spoke_b), "socketpair spoke_b failed");

  constexpr int32_t kFullLayers = 2;
  constexpr int32_t kFullToks = 64;
  constexpr uint32_t kKRb = 272;
  constexpr uint32_t kVRb = 144;
  std::vector<int32_t> toks(kFullToks);
  for (int32_t i = 0; i < kFullToks; ++i) toks[static_cast<size_t>(i)] = 500 + i;
  std::vector<uint8_t> fk(static_cast<size_t>(kFullLayers) * kFullToks * kKRb, 0x5Au);
  std::vector<uint8_t> fv(static_cast<size_t>(kFullLayers) * kFullToks * kVRb, 0xA5u);

  const uint64_t arch_sig = 0x1122334455667788ull;
  const auto ns_alice = make_namespace_tag("cluster-secret:alice", arch_sig, 0);
  const auto ns_bob = make_namespace_tag("cluster-secret:bob", arch_sig, 0);
  const auto ns_unsalted = make_namespace_tag("cluster-secret", arch_sig, 0);

  FerrySnapshotWireMeta meta{};
  meta.ns_tag = ns_alice;
  meta.ttl_s = 1u;
  meta.head_hash = simple_prefix_head_hash(toks);
  meta.arch_geom_sig = arch_sig;
  meta.n_tokens = kFullToks;
  meta.full_tokens = kFullToks;
  meta.max_written_pos = kFullToks;
  meta.asked_rows = kFullToks;
  meta.is_standby = 1u;
  meta.full_lo_layers = kFullLayers;
  meta.full_lo_k_rb = kKRb;
  meta.full_lo_v_rb = kVRb;
  meta.full_k_bytes = fk.size();
  meta.full_v_bytes = fv.size();

  std::array<FerryConstSpan, 12> slabs{};
  slabs[0] = {fk.data(), fk.size()};
  slabs[1] = {fv.data(), fv.size()};

  uint64_t uid = 0;
  FERRY_ASSERT(spoke_a.put_snapshot(meta, toks, slabs, uid, err), err.c_str());

  // Cross-spoke restore for same named owner ("alice") succeeds
  std::vector<int32_t> qtoks = toks;
  qtoks.push_back(9999);
  FerryMatchRespHdr m_alice{};
  std::vector<int32_t> matched_toks;
  FERRY_ASSERT(spoke_b.match_prefix(ns_alice, meta.head_hash, arch_sig, qtoks, true, m_alice, err, &matched_toks),
               err.c_str());
  FERRY_ASSERT(m_alice.snap_uid == uid && m_alice.matched_tokens == kFullToks, "alice match failed");

  FerryGetReqHdr greq{};
  greq.ns_tag = ns_alice;
  greq.snap_uid = uid;
  greq.want_full_tokens = kFullToks;
  FerrySnapshotWireMeta got_m{};
  std::vector<int32_t> got_toks;
  std::vector<uint8_t> got_fk(fk.size()), got_fv(fv.size());
  FERRY_ASSERT(spoke_b.get_snapshot_into(
      greq, got_m, got_toks,
      [&](const FerrySnapshotWireMeta&, std::vector<FerryMutSpan>& spans, std::string&) {
        spans.push_back({got_fk.data(), got_fk.size()});
        spans.push_back({got_fv.data(), got_fv.size()});
        return true;
      },
      err), err.c_str());
  FERRY_ASSERT(got_fk == fk && got_fv == fv, "alice restored bytes mismatch");

  // Different owner ("bob") and unsalted namespace must both be rejected on Match and Get
  FerryMatchRespHdr m_bob{};
  FERRY_ASSERT(spoke_b.match_prefix(ns_bob, meta.head_hash, arch_sig, qtoks, true, m_bob, err), err.c_str());
  FERRY_ASSERT(m_bob.snap_uid == 0u, "bob must not match alice snapshot");
  greq.ns_tag = ns_unsalted;
  std::string deny_err;
  FERRY_ASSERT(!spoke_b.get_snapshot_into(
      greq, got_m, got_toks,
      [&](const FerrySnapshotWireMeta&, std::vector<FerryMutSpan>&, std::string&) { return true; },
      deny_err), "unsalted get_snapshot must not read alice snapshot");

  // Hub TTL expiry (1s) reaps snapshot automatically without spoke drop
  std::this_thread::sleep_for(std::chrono::milliseconds(1150));
  FerryMatchRespHdr m_expired{};
  FERRY_ASSERT(spoke_b.match_prefix(ns_alice, meta.head_hash, arch_sig, qtoks, true, m_expired, err), err.c_str());
  FERRY_ASSERT(m_expired.snap_uid == 0u, "expired TTL snapshot must not match");
  FerryHubStatsWire st{};
  FERRY_ASSERT(spoke_b.fetch_hub_stats(st, err), err.c_str());
  FERRY_ASSERT(st.active_snapshots == 0u && st.used_vault_bytes == 0u && st.total_evictions >= 1u,
               "expired TTL snapshot must free Hub vault bytes");

  hub.stop();
  return 0;
#endif
}

}  // namespace

int main() {
  if (int rc = test_crypto_and_fp16(); rc != 0) return rc;
  if (int rc = test_vault_streaming_and_tenant_isolation(); rc != 0) return rc;
  if (int rc = test_nope_split_kv_exactness_and_fallback(); rc != 0) return rc;
  if (int rc = test_named_owner_and_ttl_expiry(); rc != 0) return rc;
  std::printf("annul_muse_ferry_test: ALL TESTS PASSED\n");
  return 0;
}
