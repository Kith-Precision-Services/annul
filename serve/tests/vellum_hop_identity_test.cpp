// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 KPS Authors
//
// The seal on a cache namespace: what holds, what does not, and whose pages a sealed call may continue.
#include "cache_seal.hpp"
#include "kps/serve/http_edge.hpp"
#include "kps/serve/page_owner.hpp"

#include <cassert>
#include <iostream>
#include <string>
#include <unistd.h>

namespace {
using namespace kps::serve;
using namespace cache_seal;

HttpRequest request(const std::string& body, const std::string& envelope, const std::string& target = "/v1/chat/completions") {
  auto req = parse_http_request("POST " + target + " HTTP/1.1\r\nHost: x\r\nX-Annul-Cache-Namespace: " + envelope +
                                    "\r\nContent-Length: " + std::to_string(body.size()) + "\r\n\r\n" + body, 1 << 20);
  assert(req.ok && req.vellum_hop_envelope == envelope);
  return req;
}
void test_a_good_seal_holds_once() {
  const auto v = checker();
  const std::string body = "{\"messages\":[]}";
  const auto good = request(body, seal(fields(body, 'n')));
  const auto first = v->verify(good, kNow);
  assert(first && first->bytes()[0] == 0xaa && first->bytes()[31] == 0xaa);
  assert(!v->verify(good, kNow));                                  // sent again by whoever saw it
  assert(v->verify(request(body, seal(fields(body, 'm'))), kNow) == first);
}

void test_what_does_not_hold() {
  const auto v = checker();
  const std::string body = "{\"messages\":[]}";
  const auto refused = [&](const std::string& field, const std::string& value) {
    auto f = fields(body, 'n');
    f[field] = value;
    return !v->verify(request(body, seal(f)), kNow);
  };
  assert(refused("aud", "\"elsewhere\"") && refused("kid", "\"k2\"") && refused("v", "2") && refused("extra", "1"));
  assert(refused("ns", "\"" + std::string(63, 'a') + "\"") && refused("ns", "\"" + std::string(64, 'A') + "\""));
  assert(refused("exp", "1000") && refused("exp", "1061") && refused("iat", "1006"));
  assert(refused("nonce", "\"" + base64url("short", 5) + "\"") && refused("iat", "\"1000\""));
  assert(!v->verify(request(body, seal(fields(body, 'n'), std::string(32, 'x'))), kNow));   // another key
  assert(!v->verify(request(body + " ", seal(fields(body, 'n'))), kNow));                   // another body
  assert(!v->verify(request(body, seal(fields(body, 'n')), "/v1/completions"), kNow));      // another door
  assert(!v->verify(request(body, seal(fields(body, 'n')) + "="), kNow));
  assert(!v->verify(request(body, "her"), kNow) && !v->verify(request(body, "."), kNow));
  assert(!v->verify(request(body, seal(fields(body, 'n'))), 1030));                         // too late
  // None of these spent the number: the good seal still holds, unless the clock has been past it before.
  const auto w = checker();
  assert(w->verify(request(body, seal(fields(body, 'n'))), kNow));
  auto later = fields(body, 'p');
  later["iat"] = "1040", later["exp"] = "1090";
  assert(w->verify(request(body, seal(later)), 1040));
  assert(!w->verify(request(body, seal(fields(body, 'n'))), kNow));
}

void test_room_for_numbers_runs_out_closed() {
  const auto v = checker(1);
  const std::string body = "{}";
  assert(v->verify(request(body, seal(fields(body, 'a'))), kNow));
  assert(!v->verify(request(body, seal(fields(body, 'b'))), kNow));
  auto later = fields(body, 'c');
  later["iat"] = "1031", later["exp"] = "1060";
  assert(v->verify(request(body, seal(later)), 1031));
}

void test_whose_pages() {
  const auto v = checker();
  const std::string body = "{}";
  const auto owner = [&](const std::string& envelope, std::string_view named) {
    return page_owner(request(body, envelope), v, named, kNow);
  };
  const auto a = owner(seal(fields(body, '1', 'a')), "");
  assert(a && a == owner(seal(fields(body, '2', 'a')), "") && a == owner(seal(fields(body, '3', 'a')), "someone"));
  assert(a != owner(seal(fields(body, '4', 'b')), ""));
  assert(a != owner("junk", std::string(32, '\xaa')));  // a name in the body is never a sealed one
  assert(!owner("junk", "") && !owner(seal(fields(body, '1', 'a')), ""));
  assert(owner("junk", "her") == page_owner(HttpRequest{}, v, "her", kNow));
}

void test_the_key_comes_through_a_pipe() {
  const auto given = [](const std::string& key) {
    int fd[2];
    assert(::pipe(fd) == 0 && ::write(fd[1], key.data(), key.size()) == static_cast<ssize_t>(key.size()));
    ::close(fd[1]);
    try {
      return VellumHopVerifier::from_key_fd("here", "k1", fd[0]);
    } catch (const std::invalid_argument&) {
      return std::shared_ptr<VellumHopVerifier>{};
    }
  };
  const std::string body = "{}";
  assert(given(kSecret)->verify(request(body, seal(fields(body, 'n'))), kNow));
  assert(!given(std::string(31, 'k')) && !given(std::string(129, 'k')) && given(std::string(128, 'k')));
}
}  // namespace

int main() {
  test_a_good_seal_holds_once();
  test_what_does_not_hold();
  test_room_for_numbers_runs_out_closed();
  test_whose_pages();
  test_the_key_comes_through_a_pipe();
  std::cout << "VELLUM_HOP_IDENTITY_PASS all=5\n";
}
