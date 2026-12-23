// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 KPS Authors

#include "kps/serve/http_edge.hpp"
#include "kps/serve/peer_reset_watch.hpp"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include <atomic>
#include <cassert>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <string>
#include <thread>
#include <utility>

namespace {

using kps::serve::ChatPathResult;
using kps::serve::HttpEdge;
using kps::serve::HttpEdgeConfig;
using kps::serve::HttpRequest;
using kps::serve::PeerResetWatch;

std::pair<int, int> tcp_loopback_pair() {
  const int lfd = ::socket(AF_INET, SOCK_STREAM, 0);
  assert(lfd >= 0);
  const int one = 1;
  (void)::setsockopt(lfd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));

  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
  addr.sin_port = 0;
  assert(::bind(lfd, reinterpret_cast<const sockaddr*>(&addr), sizeof(addr)) == 0);
  assert(::listen(lfd, 1) == 0);

  socklen_t len = sizeof(addr);
  assert(::getsockname(lfd, reinterpret_cast<sockaddr*>(&addr), &len) == 0);

  const int cfd = ::socket(AF_INET, SOCK_STREAM, 0);
  assert(cfd >= 0);
  assert(::connect(cfd, reinterpret_cast<const sockaddr*>(&addr), sizeof(addr)) == 0);

  const int sfd = ::accept(lfd, nullptr, nullptr);
  assert(sfd >= 0);
  ::close(lfd);
  return {cfd, sfd};
}

int connect_loopback(std::uint16_t port) {
  const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
  assert(fd >= 0);
  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
  addr.sin_port = htons(port);
  assert(::connect(fd, reinterpret_cast<const sockaddr*>(&addr), sizeof(addr)) == 0);
  return fd;
}

void send_all_or_die(int fd, const std::string& data) {
  std::size_t off = 0;
  while (off < data.size()) {
    const ssize_t n = ::send(fd, data.data() + off, data.size() - off, 0);
    assert(n > 0);
    off += static_cast<std::size_t>(n);
  }
}

bool wait_cancelled(const std::function<bool()>& probe, int timeout_ms) {
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
  while (std::chrono::steady_clock::now() < deadline) {
    if (probe()) return true;
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }
  return probe();
}

void test_clean_fin_and_expiry() {
  const auto [cfd, sfd] = tcp_loopback_pair();
  std::function<bool()> probe;
  {
    PeerResetWatch watch(sfd);
    probe = watch.probe();
    assert(!probe());
    std::this_thread::sleep_for(std::chrono::milliseconds(65));
    assert(!probe());

    ::close(cfd);
    assert(wait_cancelled(probe, 500));
    assert(probe());  // remains latched
  }
  assert(probe());  // remains cancelled after watch destruction
  ::close(sfd);
  std::printf("[PASS] PeerResetWatch detects clean peer close (FIN/EOF) and stays latched\n");
}

void test_peer_rst() {
  const auto [cfd, sfd] = tcp_loopback_pair();
  PeerResetWatch watch(sfd);
  auto probe = watch.probe();
  assert(!probe());

  linger lg{1, 0};
  assert(::setsockopt(cfd, SOL_SOCKET, SO_LINGER, &lg, sizeof(lg)) == 0);
  ::close(cfd);
  assert(wait_cancelled(probe, 500));
  ::close(sfd);
  std::printf("[PASS] PeerResetWatch detects peer RST\n");
}

void test_unread_bytes_live_peer_not_cancelled_or_consumed() {
  const auto [cfd, sfd] = tcp_loopback_pair();
  PeerResetWatch watch(sfd);
  auto probe = watch.probe();
  assert(!probe());

  send_all_or_die(cfd, "X");
  std::this_thread::sleep_for(std::chrono::milliseconds(70));
  assert(!probe());

  char peek = 0;
  assert(::recv(sfd, &peek, 1, MSG_PEEK | MSG_DONTWAIT) == 1);
  assert(peek == 'X');

#ifdef POLLRDHUP
  ::close(cfd);
  assert(wait_cancelled(probe, 500));
#else
  ::close(cfd);
#endif
  ::close(sfd);
  std::printf("[PASS] PeerResetWatch preserves unread bytes on a live peer\n");
}

void test_watch_expiry_without_close() {
  const auto [cfd, sfd] = tcp_loopback_pair();
  std::function<bool()> probe;
  {
    PeerResetWatch watch(sfd);
    probe = watch.probe();
    assert(!probe());
  }
  assert(probe());
  ::close(cfd);
  ::close(sfd);
  std::printf("[PASS] PeerResetWatch expires probe before fd reuse\n");
}

void test_http_edge_nonstream_peer_close() {
  HttpEdgeConfig cfg;
  cfg.host = "127.0.0.1";
  cfg.port = 0;
  cfg.workers = 4;
  cfg.read_timeout_ms = 5000;
  cfg.keep_alive_idle_ms = 1000;

  HttpEdge edge(cfg);
  std::atomic<int> cancelled_count{0};
  std::atomic<int> completed_count{0};

  edge.set_chat_request_handler([&](HttpRequest&& req) -> ChatPathResult {
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(2000);
    while (std::chrono::steady_clock::now() < deadline) {
      if (req.transport_cancelled && req.transport_cancelled()) {
        cancelled_count.fetch_add(1, std::memory_order_acq_rel);
        return ChatPathResult{499, R"({"error":{"message":"request cancelled"}})", true, nullptr, {}};
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    completed_count.fetch_add(1, std::memory_order_acq_rel);
    return ChatPathResult{200, R"({"ok":true})", false, nullptr, {}};
  });

  std::string err;
  assert(edge.start(&err));
  const std::uint16_t port = edge.bound_port();
  std::thread edge_thread([&] { edge.serve_forever(); });

  const auto make_post = [](const char* conn_hdr) {
    const std::string body = R"({"messages":[{"role":"user","content":"hi"}],"stream":false})";
    return std::string("POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: ") +
           conn_hdr + "\r\nContent-Type: application/json\r\nContent-Length: " +
           std::to_string(body.size()) + "\r\n\r\n" + body;
  };

  for (const char* conn_hdr : {"close", "keep-alive"}) {
    const int before = cancelled_count.load(std::memory_order_acquire);
    const int cfd = connect_loopback(port);
    send_all_or_die(cfd, make_post(conn_hdr));
    std::this_thread::sleep_for(std::chrono::milliseconds(30));
    const auto t0 = std::chrono::steady_clock::now();
    ::close(cfd);

    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(1000);
    while (cancelled_count.load(std::memory_order_acquire) == before &&
           std::chrono::steady_clock::now() < deadline) {
      std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    const auto elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                                std::chrono::steady_clock::now() - t0)
                                .count();
    assert(cancelled_count.load(std::memory_order_acquire) == before + 1);
    assert(elapsed_ms < 800);
  }
  assert(completed_count.load(std::memory_order_acquire) == 0);

  // Live non-streaming client waiting past several 50ms probe ticks must still succeed.
  {
    const int cfd = connect_loopback(port);
    send_all_or_die(cfd, make_post("close"));
    std::string resp;
    char buf[512];
    while (true) {
      const ssize_t n = ::recv(cfd, buf, sizeof(buf), 0);
      if (n <= 0) break;
      resp.append(buf, static_cast<std::size_t>(n));
    }
    ::close(cfd);
    assert(resp.find("200 OK") != std::string::npos);
    assert(resp.find(R"({"ok":true})") != std::string::npos);
    assert(completed_count.load(std::memory_order_acquire) == 1);
    assert(cancelled_count.load(std::memory_order_acquire) == 2);
  }

  edge.stop();
  edge_thread.join();
  std::printf("[PASS] HttpEdge cancels non-streaming requests on peer close (close & keep-alive)\n");
}

}  // namespace

int main() {
  test_clean_fin_and_expiry();
  test_peer_rst();
  test_unread_bytes_live_peer_not_cancelled_or_consumed();
  test_watch_expiry_without_close();
  test_http_edge_nonstream_peer_close();
  return 0;
}
