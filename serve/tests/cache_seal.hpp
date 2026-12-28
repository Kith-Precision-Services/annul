// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 KPS Authors
//
// Seals for X-Annul-Cache-Namespace, made the way a proxy would make them. For tests.
#pragma once

#include "kps/serve/vellum_hop_identity.hpp"

#include <openssl/evp.h>
#include <openssl/hmac.h>
#include <openssl/sha.h>

#include <cassert>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace cache_seal {

inline const std::string kSecret(32, 'k');
inline constexpr uint64_t kNow = 1000;

inline std::string base64url(const void* data, std::size_t n) {
  std::string out(4 * ((n + 2) / 3) + 1, '\0');
  out.resize(static_cast<std::size_t>(EVP_EncodeBlock(reinterpret_cast<unsigned char*>(out.data()),
                                                      static_cast<const unsigned char*>(data), static_cast<int>(n))));
  while (!out.empty() && out.back() == '=') out.pop_back();
  for (char& c : out) c = c == '+' ? '-' : c == '/' ? '_' : c;
  return out;
}

// The fields of a good seal over `body`; a test replaces one and signs again.
inline std::map<std::string, std::string> fields(const std::string& body, char nonce, char space = 'a', uint64_t at = kNow) {
  unsigned char sum[32];
  SHA256(reinterpret_cast<const unsigned char*>(body.data()), body.size(), sum);
  std::string hex;
  for (const unsigned char b : sum) {
    hex += "0123456789abcdef"[b >> 4];
    hex += "0123456789abcdef"[b & 15];
  }
  return {{"v", "1"}, {"kid", "\"k1\""}, {"aud", "\"here\""}, {"ns", "\"" + std::string(64, space) + "\""},
          {"body_sha256", "\"" + hex + "\""}, {"iat", std::to_string(at)}, {"exp", std::to_string(at + 30)},
          {"nonce", "\"" + base64url(std::string(16, nonce).data(), 16) + "\""}};
}
inline std::string seal(const std::map<std::string, std::string>& f, const std::string& secret = kSecret) {
  std::string json;
  for (const auto& [k, v] : f) json += (json.empty() ? "{\"" : ",\"") + k + "\":" + v;
  json += "}";
  const std::string segment = base64url(json.data(), json.size()), text = "annul-cache-namespace-v1." + segment;
  unsigned char mac[32];
  unsigned n = 0;
  assert(HMAC(EVP_sha256(), secret.data(), static_cast<int>(secret.size()),
              reinterpret_cast<const unsigned char*>(text.data()), text.size(), mac, &n) && n == 32);
  return segment + "." + base64url(mac, 32);
}
inline std::shared_ptr<kps::serve::VellumHopVerifier> checker(std::size_t nonces = 8192) {
  return std::make_shared<kps::serve::VellumHopVerifier>(
      "here", std::vector<kps::serve::VellumHopKey>{{"k1", {kSecret.begin(), kSecret.end()}}}, nonces);
}

}  // namespace cache_seal
