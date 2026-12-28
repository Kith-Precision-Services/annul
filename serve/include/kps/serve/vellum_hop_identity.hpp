// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 KPS Authors
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <map>
#include <mutex>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace kps::serve {

struct HttpRequest;
inline constexpr std::size_t vellum_hop_header_max=1024;
class VerifiedVellumNamespace {
public:
    using Bytes = std::array<std::uint8_t, 32>;
    const Bytes & bytes() const noexcept { return bytes_; }
    bool operator==(const VerifiedVellumNamespace & other) const noexcept { return bytes_ == other.bytes_; }

private:
    friend class VellumHopVerifier;
    explicit VerifiedVellumNamespace(Bytes bytes) : bytes_(bytes) {}
    Bytes bytes_;
};

struct VellumHopKey {
    std::string kid;
    std::vector<unsigned char> secret;
};

// Checks the X-Annul-Cache-Namespace header: payload "." mac, both base64url without padding.
//   payload  {"v":1,"kid":key name,"aud":this server's name,"ns":64 hex digits,"body_sha256":64 hex digits of the exact
//            request body,"iat":Unix seconds,"exp":at most 60 s later,"nonce":16 random bytes in base64url}
//   mac      HMAC-SHA256 with that key over "annul-cache-namespace-v1." + payload as it is sent
// It holds once, for POST /v1/chat/completions, and says only whose kept pages the call may continue.
// Cache authority only; an empty result must not alter access or generation.
class VellumHopVerifier {
public:
    VellumHopVerifier(std::string audience,std::vector<VellumHopKey> keys,
                      std::size_t nonce_capacity=8192);
    // Takes ownership of a credential descriptor containing 32–128 raw bytes.
    static std::shared_ptr<VellumHopVerifier> from_key_fd(std::string audience, std::string kid, int fd);
    ~VellumHopVerifier();
    VellumHopVerifier(const VellumHopVerifier&)=delete;
    VellumHopVerifier& operator=(const VellumHopVerifier&)=delete;

    std::optional<VerifiedVellumNamespace> verify(const HttpRequest& raw,
                                                  std::uint64_t now_seconds) noexcept;

private:
    std::string audience_;
    std::vector<VellumHopKey> keys_;
    const std::size_t capacity_;
    std::mutex mutex_;
    std::uint64_t latest_now_ = 0;
    std::map<std::string,std::uint64_t,std::less<>> seen_;
    std::multimap<std::uint64_t,std::string> expiry_;
};
}
