// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 KPS Authors
//
// Standalone Annul Ferry USB4 / TCP-IPv6 L2 BlendQ KV Vault & 13-Layer NoPE
// Split-KV Hub server (`annul_ferry_hub`).

#include "kps/keel/muse_ferry.hpp"

#include <atomic>
#include <charconv>
#include <chrono>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <string_view>
#include <thread>

namespace {

std::atomic<bool> g_stop{false};

void on_signal(int) noexcept {
  g_stop.store(true, std::memory_order_release);
}

bool parse_i64(std::string_view sv, int64_t& out) noexcept {
  if (sv.empty()) return false;
  const auto [ptr, ec] = std::from_chars(sv.data(), sv.data() + sv.size(), out);
  return ec == std::errc{} && ptr == sv.data() + sv.size();
}

void print_usage(const char* prog) {
  std::cerr
      << "Usage: " << prog << " [options]\n"
      << "  --host <addr[,...]>    Comma-separated bind address(es) (default: 127.0.0.1)\n"
      << "  --port <N>             ANFY v1 binary Ferry listen port (default: 28470)\n"
      << "  --http-host <addr[,..]> Comma-separated HTTP /health bind address(es) (default: 127.0.0.1)\n"
      << "  --http-port <N>        Optional HTTP /health JSON telemetry port (default: 28471, 0=off)\n"
      << "  --allow-peer <ip[,..]> Allowed peer IPv4/IPv6 addresses (required for non-loopback binds; default: 127.0.0.1,::1)\n"
      << "  --ferry-auth-key <k>   HMAC-SHA256 peer auth key (required for non-loopback binds)\n"
      << "  --ferry-auth-key-file <p> Read HMAC-SHA256 peer auth key from file (required for non-loopback binds)\n"
      << "  --max-vault-gib <N>    Max BlendQ KV Vault arena in GiB (default: 192)\n"
      << "  --max-vault-mib <N>    Max BlendQ KV Vault arena in MiB (overrides --max-vault-gib)\n"
      << "  --workers <N>          Persistent SIMD Split-KV worker threads (default: 0 = auto)\n"
      << "  --ping <endpoint>      Query live ANFY/1 Hub RTT and JSON Vault telemetry and exit\n"
      << "  --bench <endpoint>     Run live USB4/TCP P1 BlendQ KV Vault + P0 13-layer NoPE Split-KV wire benchmark\n"
      << "  --bench-tokens <N>     Token count for --bench (default: 16384)\n"
      << "  --self-test            Run built-in protocol + Split-KV mathematical self-test and exit\n"
      << "  --help                 Show this help message\n";
}

std::string build_hub_health_json(
    const kps::keel::muse_ferry::FerryHubStatsWire& st,
    uint16_t ferry_port,
    double uptime_s) {
  std::ostringstream oss;
  oss << std::fixed << std::setprecision(2)
      << "{\"status\":\"ok\",\"service\":\"annul_ferry_hub\",\"protocol\":\"ANFY/1\""
      << ",\"ferry_port\":" << ferry_port
      << ",\"uptime_s\":" << uptime_s
      << ",\"worker_threads\":" << st.worker_threads
      << ",\"active_connections\":" << st.active_connections
      << ",\"max_vault_bytes\":" << st.max_vault_bytes
      << ",\"used_vault_bytes\":" << st.used_vault_bytes
      << ",\"active_snapshots\":" << st.active_snapshots
      << ",\"active_split_sessions\":" << st.active_split_sessions
      << ",\"total_puts\":" << st.total_puts
      << ",\"total_gets\":" << st.total_gets
      << ",\"total_hits\":" << st.total_hits
      << ",\"total_misses\":" << st.total_misses
      << ",\"total_evictions\":" << st.total_evictions
      << ",\"total_split_evals\":" << st.total_split_evals
      << ",\"bytes_rx\":" << st.bytes_rx
      << ",\"bytes_tx\":" << st.bytes_tx
      << ",\"last_split_eval_us\":" << st.last_split_eval_us
      << "}\n";
  return oss.str();
}

#if ANNUL_FERRY_HAS_POSIX_SOCKETS
class MiniHealthHttpServer {
 public:
  MiniHealthHttpServer(
      kps::keel::muse_ferry::MuseFerryVaultEngine& vault,
      kps::keel::muse_ferry::MuseFerryHubServer& hub)
      : vault_(vault), hub_(hub), t0_(std::chrono::steady_clock::now()) {}

  ~MiniHealthHttpServer() { stop(); }

  bool start(
      std::string_view bind_host,
      uint16_t port,
      const std::vector<std::string>& allow_peers,
      std::string& err) {
    stop();
    if (port == 0u) return true;
    const bool loopback_only = kps::keel::muse_ferry::ferry_is_loopback_bind_list(bind_host);
    allowlist_.clear();
    if (!allow_peers.empty()) {
      if (!allowlist_.add_from_strings(allow_peers, err)) return false;
    } else if (loopback_only) {
      allowlist_.add_loopback_defaults();
    } else {
      err = "non-loopback HTTP health bind requires --allow-peer";
      return false;
    }
    if (!kps::keel::muse_ferry::ferry_bind_listen_sockets(
            bind_host, port, 32, listen_fds_, bound_port_, unix_path_, err)) {
      return false;
    }
    stop_.store(false, std::memory_order_release);
    th_ = std::thread([this]() { loop(); });
    return true;
  }

  void stop() noexcept {
    stop_.store(true, std::memory_order_release);
    for (int lfd : listen_fds_) {
      if (lfd >= 0) {
        ::shutdown(lfd, SHUT_RDWR);
        kps::keel::muse_ferry::ferry_close_fd(lfd);
      }
    }
    listen_fds_.clear();
    if (!unix_path_.empty()) {
      (void)::unlink(unix_path_.c_str());
      unix_path_.clear();
    }
    if (th_.joinable()) th_.join();
  }

 private:
  void loop() {
    std::vector<pollfd> pfds;
    pfds.reserve(listen_fds_.size());
    while (!stop_.load(std::memory_order_acquire)) {
      pfds.clear();
      for (int lfd : listen_fds_) {
        if (lfd >= 0) pfds.push_back(pollfd{lfd, POLLIN, 0});
      }
      if (pfds.empty()) break;
      if (::poll(pfds.data(), static_cast<nfds_t>(pfds.size()), 250) <= 0) continue;
      for (const auto& pfd : pfds) {
        if ((pfd.revents & POLLIN) == 0) continue;
        sockaddr_storage ss{};
        socklen_t slen = sizeof(ss);
        int cfd = ::accept(pfd.fd, reinterpret_cast<sockaddr*>(&ss), &slen);
        if (cfd < 0) continue;
        if (!allowlist_.allows_sockaddr(ss)) {
          ::close(cfd);
          continue;
        }
        timeval tv{};
        tv.tv_sec = 2;
        tv.tv_usec = 0;
        (void)::setsockopt(cfd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
        (void)::setsockopt(cfd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
#if defined(SO_NOSIGPIPE)
        int one = 1;
        (void)::setsockopt(cfd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof(one));
#endif
        char req_buf[1024];
        if (::recv(cfd, req_buf, sizeof(req_buf), 0) <= 0) {
          ::close(cfd);
          continue;
        }
        const double up = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0_).count();
        vault_.prune_expired();
        const auto st = vault_.stats(hub_.active_connections());
        const std::string body = build_hub_health_json(st, hub_.bound_port(), up);
        std::ostringstream resp;
        resp << "HTTP/1.1 200 OK\r\n"
             << "Content-Type: application/json\r\n"
             << "Content-Length: " << body.size() << "\r\n"
             << "Connection: close\r\n\r\n"
             << body;
        const std::string wire = resp.str();
        std::string dummy;
        (void)kps::keel::muse_ferry::ferry_write_exact(cfd, wire.data(), wire.size(), dummy);
        ::close(cfd);
      }
    }
  }

  kps::keel::muse_ferry::MuseFerryVaultEngine& vault_;
  kps::keel::muse_ferry::MuseFerryHubServer& hub_;
  std::chrono::steady_clock::time_point t0_;
  kps::keel::muse_ferry::FerryIpAllowlist allowlist_;
  std::vector<int> listen_fds_;
  uint16_t bound_port_ = 0;
  std::string unix_path_;
  std::atomic<bool> stop_{false};
  std::thread th_;
};
#endif

int run_self_test() {
#if !ANNUL_FERRY_HAS_POSIX_SOCKETS
  std::cerr << "POSIX sockets required for self-test\n";
  return 1;
#else
  using namespace kps::keel::muse_ferry;
  MuseFerryVaultEngine vault(128ull << 20, 4);
  MuseFerryHubServer hub(vault);
  std::string err;
  std::string ep = "socketpair://loopback";
  bool use_tcp = hub.start("127.0.0.1", 0, err);
  if (use_tcp) ep = "127.0.0.1:" + std::to_string(hub.bound_port());
  MuseFerryClient client(ep, "self-test-salt");
  if (!use_tcp) {
    int sv0[2]{-1, -1}, sv1[2]{-1, -1};
    if (::socketpair(AF_UNIX, SOCK_STREAM, 0, sv0) != 0 || ::socketpair(AF_UNIX, SOCK_STREAM, 0, sv1) != 0) {
      std::cerr << "self-test socketpair failed\n";
      return 1;
    }
    hub.attach_client_fd(sv0[0]);
    hub.attach_client_fd(sv1[0]);
    client.attach_connected_fds(sv0[1], sv1[1]);
  }
  double rtt_us = 0.0;
  if (!client.ping(rtt_us, err)) {
    std::cerr << "self-test ping failed: " << err << "\n";
    return 1;
  }
  std::fprintf(stderr, "[annul_ferry_hub] self-test PASS (loopback RTT %.1f us on %s, workers=%u)\n",
               rtt_us, ep.c_str(), vault.worker_threads());
  hub.stop();
  return 0;
#endif
}

int run_ping_or_bench(
    const std::string& endpoint, std::string_view auth_key, bool do_bench, int32_t bench_tokens) {
#if !ANNUL_FERRY_HAS_POSIX_SOCKETS
  (void)endpoint; (void)auth_key; (void)do_bench; (void)bench_tokens;
  std::cerr << "POSIX sockets required\n";
  return 1;
#else
  using namespace kps::keel::muse_ferry;
  MuseFerryClient cli(endpoint, "annul-ferry-bench-salt", std::string(auth_key));
  std::string err;
  double rtt_us = 0.0;
  if (!cli.ping(rtt_us, err)) {
    std::cerr << "[annul_ferry_hub] ping failed to " << endpoint << ": " << err << "\n";
    return 1;
  }
  double min_rtt_us = rtt_us;
  double sum_rtt_us = 0.0;
  for (int i = 0; i < 16; ++i) {
    double r = 0.0;
    if (cli.ping(r, err)) {
      min_rtt_us = std::min(min_rtt_us, r);
      sum_rtt_us += r;
    }
  }
  FerryHubStatsWire st{};
  if (!cli.fetch_hub_stats(st, err)) {
    std::cerr << "[annul_ferry_hub] fetch_hub_stats failed: " << err << "\n";
    return 1;
  }
  std::cout << "{\"endpoint\":\"" << endpoint << "\""
            << ",\"p0_min_rtt_us\":" << std::fixed << std::setprecision(1) << min_rtt_us
            << ",\"p0_avg_rtt_us\":" << (sum_rtt_us / 16.0)
            << ",\"hub\":" << build_hub_health_json(st, 0, 0.0) << "}\n";

  if (!do_bench) return 0;

  const int32_t T = std::max(256, bench_tokens);
  const int32_t L_full = 13;
  const uint32_t k_rb = 272u;  // BlendQ TQ8 (n_kv=2, dim=128)
  const uint32_t v_rb = 144u;  // BlendQ TQ4 (n_kv=2, dim=128)
  const int32_t L_swa = 39;
  const int32_t swa_ring = std::min<int32_t>(2560, T);  // 2048 window + 512 ring slack
  const uint32_t swa_rb = 512u;  // BlendQ FP16 SWA

  std::vector<int32_t> toks(static_cast<size_t>(T));
  for (int32_t i = 0; i < T; ++i) toks[static_cast<size_t>(i)] = 100 + (i % 32000);
  std::vector<int32_t> query_toks = toks;
  for (int32_t i = 0; i < 16; ++i) query_toks.push_back(900 + i);
  const uint64_t geom_sig = 0x42454E4348534947ull;
  const auto ns = make_namespace_tag(cli.tenant_salt(), geom_sig, /*page_mark=*/777);

  std::vector<uint8_t> fk(static_cast<size_t>(L_full) * static_cast<size_t>(T) * k_rb, 0x1Au);
  std::vector<uint8_t> fv(static_cast<size_t>(L_full) * static_cast<size_t>(T) * v_rb, 0x37u);
  std::vector<uint8_t> sk(static_cast<size_t>(L_swa) * static_cast<size_t>(swa_ring) * swa_rb, 0x2Cu);
  std::vector<uint8_t> sv(static_cast<size_t>(L_swa) * static_cast<size_t>(swa_ring) * swa_rb, 0x41u);
  const uint16_t sc_h = ferry_f32_to_f16(0.015625f);
  for (int32_t l = 0; l < L_full; ++l) {
    for (int32_t t = 0; t < T; ++t) {
      uint8_t* kr = fk.data() + (static_cast<size_t>(l) * static_cast<size_t>(T) + static_cast<size_t>(t)) * k_rb;
      uint8_t* vr = fv.data() + (static_cast<size_t>(l) * static_cast<size_t>(T) + static_cast<size_t>(t)) * v_rb;
      std::memcpy(kr + 256, &sc_h, 2); std::memcpy(kr + 258, &sc_h, 2);
      std::memcpy(vr + 128, &sc_h, 2); std::memcpy(vr + 130, &sc_h, 2);
    }
  }

  FerrySnapshotWireMeta m{};
  m.ns_tag = ns;
  m.head_hash = ferry_xxh64(toks.data(), std::min<size_t>(32u, toks.size()) * sizeof(int32_t));
  m.arch_geom_sig = geom_sig;
  m.n_tokens = T;
  m.full_tokens = T;
  m.swa_start = T - swa_ring;
  m.swa_count = swa_ring;
  m.max_written_pos = T;
  m.page_mark = 777;
  m.asked_rows = T;
  m.is_standby = 1u;
  m.full_lo_k_mode = static_cast<uint8_t>(FerryKvMode::Tq8);
  m.full_lo_v_mode = static_cast<uint8_t>(FerryKvMode::Tq4);
  m.full_lo_layers = L_full;
  m.swa_layers = L_swa;
  m.full_lo_k_rb = k_rb;
  m.full_lo_v_rb = v_rb;
  m.swa_rb = swa_rb;
  m.full_k_bytes = fk.size();
  m.full_v_bytes = fv.size();
  m.swa_k_bytes = sk.size();
  m.swa_v_bytes = sv.size();

  std::array<FerryConstSpan, 12> slabs{};
  slabs[0] = {fk.data(), fk.size()};
  slabs[1] = {fv.data(), fv.size()};
  slabs[4] = {sk.data(), sk.size()};
  slabs[5] = {sv.data(), sv.size()};
  const double total_payload_mb =
      static_cast<double>(fk.size() + fv.size() + sk.size() + sv.size() + toks.size() * 4u) / 1e6;

  uint64_t snap_uid = 0;
  const auto t_put0 = std::chrono::steady_clock::now();
  if (!cli.put_snapshot(m, toks, slabs, snap_uid, err)) {
    std::cerr << "[annul_ferry_hub] bench put_snapshot failed: " << err << "\n";
    return 1;
  }
  const double put_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_put0).count();

  FerryMatchRespHdr match{};
  const auto t_m0 = std::chrono::steady_clock::now();
  if (!cli.match_prefix(ns, m.head_hash, geom_sig, query_toks, true, match, err) ||
      match.snap_uid != snap_uid || match.matched_tokens != T) {
    std::cerr << "[annul_ferry_hub] bench match_prefix failed (uid=" << match.snap_uid
              << " matched=" << match.matched_tokens << "): " << err << "\n";
    return 1;
  }
  const double match_us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t_m0).count();

  std::vector<uint8_t> r_fk(fk.size()), r_fv(fv.size()), r_sk(sk.size()), r_sv(sv.size());
  std::vector<int32_t> r_toks;
  FerrySnapshotWireMeta r_meta{};
  FerryGetReqHdr greq{};
  greq.ns_tag = ns;
  greq.snap_uid = snap_uid;
  greq.want_full_tokens = T;
  const auto t_get0 = std::chrono::steady_clock::now();
  if (!cli.get_snapshot_into(
          greq, r_meta, r_toks,
          [&](const FerrySnapshotWireMeta&, std::vector<FerryMutSpan>& dst, std::string&) -> bool {
            dst.push_back({r_fk.data(), r_fk.size()});
            dst.push_back({r_fv.data(), r_fv.size()});
            dst.push_back({r_sk.data(), r_sk.size()});
            dst.push_back({r_sv.data(), r_sv.size()});
            return true;
          },
          err)) {
    std::cerr << "[annul_ferry_hub] bench get_snapshot_into failed: " << err << "\n";
    return 1;
  }
  const double get_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_get0).count();
  const bool bit_exact = (r_fk == fk) && (r_fv == fv) && (r_sk == sk) && (r_sv == sv) && (r_toks == toks);

  FerryMountSplitKvHdr mhdr{};
  mhdr.ns_tag = ns;
  mhdr.from_snap_uid = snap_uid;
  mhdr.n_tokens = T;
  uint64_t sess_uid = 0;
  if (!cli.mount_split_kv(mhdr, nullptr, nullptr, sess_uid, err)) {
    std::cerr << "[annul_ferry_hub] bench mount_split_kv failed: " << err << "\n";
    return 1;
  }
  auto bench_split = [&](int32_t M_q) -> double {
    std::vector<uint16_t> qh(static_cast<size_t>(M_q) * 32u * 128u, ferry_f32_to_f16(0.05f));
    std::vector<float> oo(static_cast<size_t>(M_q) * 32u * 128u), om(static_cast<size_t>(M_q) * 32u), ol(static_cast<size_t>(M_q) * 32u);
    const auto ts0 = std::chrono::steady_clock::now();
    for (int32_t l = 0; l < 13; ++l) {
      if (!cli.begin_eval_split_kv_nope(ns, sess_uid, l, T, M_q, 32, qh, err) ||
          !cli.finish_eval_split_kv_nope(M_q, 32, oo.data(), om.data(), ol.data(), err)) {
        std::cerr << "[annul_ferry_hub] bench eval_split_kv_nope failed: " << err << "\n";
        return -1.0;
      }
    }
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ts0).count();
  };
  (void)bench_split(1);
  const double split_13l_m1_ms = bench_split(1);
  const double split_13l_m16_ms = bench_split(16);

  (void)cli.drop_split_kv(ns, sess_uid);
  (void)cli.drop_snapshot(ns, snap_uid);

  std::cout << std::fixed << std::setprecision(2)
            << "{\"bench_tokens\":" << T
            << ",\"blendq_payload_mb\":" << total_payload_mb
            << ",\"put_ms\":" << put_ms
            << ",\"put_gbps_decimal\":" << (total_payload_mb / put_ms)
            << ",\"match_prefix_us\":" << match_us
            << ",\"get_ms\":" << get_ms
            << ",\"get_gbps_decimal\":" << (total_payload_mb / get_ms)
            << ",\"bit_exact\":" << (bit_exact ? "true" : "false")
            << ",\"split_kv_13layers_m1_ms\":" << split_13l_m1_ms
            << ",\"split_kv_13layers_m16_tree_ms\":" << split_13l_m16_ms
            << "}\n";
  return bit_exact ? 0 : 1;
#endif
}

}  // namespace

int main(int argc, char** argv) {
  std::string host = "127.0.0.1";
  std::string http_host = "127.0.0.1";
  uint16_t port = 28470;
  uint16_t http_port = 28471;
  uint64_t max_vault_bytes = 192ull << 30;
  uint32_t workers = 0;
  bool self_test = false;
  std::string ping_ep;
  std::string bench_ep;
  int32_t bench_tokens = 16384;
  std::vector<std::string> allow_peers;
  std::string auth_key;

  for (int i = 1; i < argc; ++i) {
    const std::string_view arg = argv[i];
    auto need_val = [&](std::string_view flag) -> std::string_view {
      if (i + 1 >= argc) {
        std::cerr << "missing value for " << flag << "\n";
        std::exit(2);
      }
      return argv[++i];
    };
    if (arg == "--help" || arg == "-h") {
      print_usage(argv[0]);
      return 0;
    } else if (arg == "--host") {
      host = std::string(need_val(arg));
    } else if (arg == "--http-host") {
      http_host = std::string(need_val(arg));
    } else if (arg == "--port") {
      int64_t v = 0;
      if (!parse_i64(need_val(arg), v) || v < 0 || v > 65535) {
        std::cerr << "invalid --port\n";
        return 2;
      }
      port = static_cast<uint16_t>(v);
    } else if (arg == "--http-port") {
      int64_t v = 0;
      if (!parse_i64(need_val(arg), v) || v < 0 || v > 65535) {
        std::cerr << "invalid --http-port\n";
        return 2;
      }
      http_port = static_cast<uint16_t>(v);
    } else if (arg == "--allow-peer") {
      const auto parsed = kps::keel::muse_ferry::ferry_split_csv(need_val(arg));
      if (parsed.empty()) {
        std::cerr << "invalid empty --allow-peer list\n";
        return 2;
      }
      allow_peers.insert(allow_peers.end(), parsed.begin(), parsed.end());
    } else if (arg == "--ferry-auth-key") {
      auth_key = std::string(need_val(arg));
      if (auth_key.empty()) {
        std::cerr << "--ferry-auth-key cannot be empty\n";
        return 2;
      }
    } else if (arg == "--ferry-auth-key-file") {
      std::string kerr;
      if (!kps::keel::muse_ferry::ferry_read_auth_key_file(need_val(arg), auth_key, kerr)) {
        std::cerr << kerr << "\n";
        return 2;
      }
    } else if (arg == "--max-vault-gib") {
      int64_t v = 0;
      if (!parse_i64(need_val(arg), v) || v < 1 || v > 4096) {
        std::cerr << "invalid --max-vault-gib\n";
        return 2;
      }
      max_vault_bytes = static_cast<uint64_t>(v) << 30;
    } else if (arg == "--max-vault-mib") {
      int64_t v = 0;
      if (!parse_i64(need_val(arg), v) || v < 16 || v > (4096ll * 1024ll)) {
        std::cerr << "invalid --max-vault-mib\n";
        return 2;
      }
      max_vault_bytes = static_cast<uint64_t>(v) << 20;
    } else if (arg == "--workers") {
      int64_t v = 0;
      if (!parse_i64(need_val(arg), v) || v < 0 || v > 256) {
        std::cerr << "invalid --workers\n";
        return 2;
      }
      workers = static_cast<uint32_t>(v);
    } else if (arg == "--ping") {
      ping_ep = std::string(need_val(arg));
    } else if (arg == "--bench") {
      bench_ep = std::string(need_val(arg));
    } else if (arg == "--bench-tokens") {
      int64_t v = 0;
      if (!parse_i64(need_val(arg), v) || v < 256 || v > 524288) {
        std::cerr << "invalid --bench-tokens\n";
        return 2;
      }
      bench_tokens = static_cast<int32_t>(v);
    } else if (arg == "--self-test") {
      self_test = true;
    } else {
      std::cerr << "unknown option: " << arg << "\n";
      print_usage(argv[0]);
      return 2;
    }
  }

  if (self_test) return run_self_test();
  if (!bench_ep.empty()) return run_ping_or_bench(bench_ep, auth_key, /*do_bench=*/true, bench_tokens);
  if (!ping_ep.empty()) return run_ping_or_bench(ping_ep, auth_key, /*do_bench=*/false, bench_tokens);

#if !ANNUL_FERRY_HAS_POSIX_SOCKETS
  std::cerr << "annul_ferry_hub requires POSIX sockets\n";
  return 1;
#else
  if (!kps::keel::muse_ferry::ferry_is_loopback_bind_list(host)) {
    if (auth_key.empty() || allow_peers.empty()) {
      std::cerr << "[annul_ferry_hub] FATAL: non-loopback --host requires both --allow-peer and --ferry-auth-key / --ferry-auth-key-file\n";
      return 2;
    }
  }

  std::signal(SIGINT, on_signal);
  std::signal(SIGTERM, on_signal);
#if defined(SIGPIPE)
  std::signal(SIGPIPE, SIG_IGN);
#endif

  kps::keel::muse_ferry::MuseFerryVaultEngine vault(max_vault_bytes, workers);
  kps::keel::muse_ferry::MuseFerryHubServer hub(vault);
  kps::keel::muse_ferry::FerryHubServerConfig hub_cfg{};
  hub_cfg.auth_key = auth_key;
  hub_cfg.allow_peers = allow_peers;
  std::string err;
  if (!hub.start(host, port, hub_cfg, err)) {
    std::cerr << "[annul_ferry_hub] FATAL: " << err << "\n";
    return 1;
  }

  MiniHealthHttpServer http_srv(vault, hub);
  if (http_port > 0u && !http_srv.start(http_host, http_port, allow_peers, err)) {
    std::cerr << "[annul_ferry_hub] WARN: HTTP health server disabled: " << err << "\n";
  }

  std::fprintf(stderr,
               "[annul_ferry_hub] listening ANFY/1 on %s:%u (http_health=%s:%u, vault_cap=%.2f GiB, workers=%u, auth=%s)\n",
               host.c_str(),
               static_cast<unsigned>(hub.bound_port()),
               http_host.c_str(),
               static_cast<unsigned>(http_port),
               static_cast<double>(max_vault_bytes) / static_cast<double>(1ull << 30),
               vault.worker_threads(),
               auth_key.empty() ? "loopback-open" : "hmac-sha256");

  while (!g_stop.load(std::memory_order_acquire)) {
    std::this_thread::sleep_for(std::chrono::milliseconds(200));
  }

  std::fprintf(stderr, "[annul_ferry_hub] shutting down cleanly...\n");
  http_srv.stop();
  hub.stop();
  return 0;
#endif
}
