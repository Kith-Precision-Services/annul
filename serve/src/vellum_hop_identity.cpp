// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 KPS Authors
#include "kps/serve/vellum_hop_identity.hpp"
#include "kps/serve/http_edge.hpp"
#include "kps/keel/native_json_constraint.hpp"
#include "kps/keel/native_json_wire.hpp"

#include <algorithm>
#include <poll.h>
#include <unistd.h>
#include <openssl/crypto.h>
#include <openssl/evp.h>
#include <openssl/hmac.h>
#include <openssl/sha.h>
#include <stdexcept>
#include <string_view>

namespace kps::serve {
namespace {
namespace wire=kps::keel::native_json_wire;
constexpr std::string_view domain="annul-cache-namespace-v1.";

bool unpadded_char(unsigned char c) {
    return (c>='a' && c<='z') || (c>='A' && c<='Z') ||
        (c>='0' && c<='9') || c=='-' || c=='_';
}
bool named(std::string_view value,std::size_t max) {
    return !value.empty() && value.size()<=max &&
        std::all_of(value.begin(),value.end(),unpadded_char);
}

std::optional<std::vector<unsigned char>> decode(std::string_view text) {
    if (!named(text,vellum_hop_header_max) || text.size()%4==1) return {};
    std::string padded(text);
    for (auto& c:padded) {
        if (c=='-') c='+';
        else if (c=='_') c='/';
    }
    const auto pad=(4-padded.size()%4)%4;
    padded.append(pad,'=');
    std::vector<unsigned char> bytes(3*padded.size()/4);
    const auto n=EVP_DecodeBlock(bytes.data(),reinterpret_cast<const unsigned char*>(padded.data()),
                                static_cast<int>(padded.size()));
    if (n<0 || static_cast<size_t>(n)<pad) return {};
    bytes.resize(n-pad);
    // Reject nonzero pad bits, not just illegal alphabet or padding.
    std::string canonical(4*((bytes.size()+2)/3)+1,'\0');
    const int encoded=EVP_EncodeBlock(reinterpret_cast<unsigned char*>(canonical.data()),
                                     bytes.data(),static_cast<int>(bytes.size()));
    if (encoded<0) return {};
    canonical.resize(encoded);
    if (canonical!=padded) return {};
    return bytes;
}

std::optional<VerifiedVellumNamespace::Bytes> hex32(std::string_view value) {
    if (value.size()!=64) return {};
    auto nibble=[](char c)->int {
        if (c>='0' && c<='9') return c-'0';
        if (c>='a' && c<='f') return c-'a'+10;
        return -1;
    };
    VerifiedVellumNamespace::Bytes out{};
    for (std::size_t i=0;i<out.size();++i) {
        const auto a=nibble(value[i*2]), b=nibble(value[i*2+1]);
        if (a<0 || b<0) return {};
        out[i]=static_cast<uint8_t>((a<<4)|b);
    }
    return out;
}
}

VellumHopVerifier::VellumHopVerifier(std::string audience,std::vector<VellumHopKey> keys,
                                     std::size_t nonce_capacity)
    : audience_(std::move(audience)),keys_(std::move(keys)),capacity_(nonce_capacity) {
    bool valid=named(audience_,64) && keys_.size()<=2 && capacity_<=65536;
    for (std::size_t i=0;i<keys_.size();++i) {
        const auto& key=keys_[i];
        valid=valid && named(key.kid,32) && key.secret.size()>=32 && key.secret.size()<=128 &&
            (i==0 || key.kid!=keys_[0].kid);
    }
    if (!valid) {
        for (auto& key:keys_) OPENSSL_cleanse(key.secret.data(),key.secret.size());
        throw std::invalid_argument("invalid Vellum hop verifier configuration");
    }
}

std::shared_ptr<VellumHopVerifier> VellumHopVerifier::from_key_fd(std::string audience, std::string kid, int fd) {
    if (fd < 3) throw std::invalid_argument("invalid Vellum credential descriptor");
    struct credential_input {
        int fd;
        std::array<unsigned char,129> bytes{};
        ~credential_input() {
            OPENSSL_cleanse(bytes.data(), bytes.size());
            ::close(fd);
        }
    } input{fd};
    size_t used = 0;
    while (used < input.bytes.size()) {
        pollfd pending{input.fd, POLLIN, 0};
        if (::poll(&pending, 1, 1000) <= 0) break;
        const auto n = ::read(input.fd, input.bytes.data() + used, input.bytes.size() - used);
        if (n == 0 && used >= 32 && used <= 128) {
            std::vector<VellumHopKey> keys;
            keys.reserve(1);
            keys.push_back({std::move(kid), {input.bytes.data(), input.bytes.data() + used}});
            try {
                return std::make_shared<VellumHopVerifier>(std::move(audience), std::move(keys));
            } catch (...) {
                for (auto & key : keys) OPENSSL_cleanse(key.secret.data(), key.secret.size());
                throw;
            }
        }
        if (n <= 0) break;
        used += size_t(n);
    }
    throw std::invalid_argument("Vellum credential descriptor must contain 32–128 raw bytes and close");
}

VellumHopVerifier::~VellumHopVerifier() {
    for (auto& key:keys_) OPENSSL_cleanse(key.secret.data(),key.secret.size());
}

std::optional<VerifiedVellumNamespace> VellumHopVerifier::verify(const HttpRequest& raw,
                                                                 uint64_t now) noexcept {
    try {
        if (raw.method!="POST" || raw.target!="/v1/chat/completions" || keys_.empty() || !capacity_)
            return {};
        const std::string_view header=raw.vellum_hop_envelope;
        if (header.empty() || header.size()>vellum_hop_header_max) return {};
        const auto dot=header.find('.');
        if (dot==std::string_view::npos) return {};
        const auto segment=header.substr(0,dot);
        const auto payload=decode(segment), tag=decode(header.substr(dot+1));
        if (!payload || !tag || tag->size()!=32) return {};
        const std::string_view json(reinterpret_cast<const char*>(payload->data()),payload->size());
        // This v1 closed schema contains only ASCII strings and decimal integers.
        if (!std::all_of(json.begin(),json.end(),[](unsigned char b){return b<128;})) return {};
        kps::keel::NativeJsonObjectState syntax;
        if (!syntax.advance(json) || !syntax.accepting()) return {};
        const auto fields=wire::object(json);
        if (fields.size()!=8 || wire::unsigned_integer(fields.at("v"),"v")!=1) return {};
        const auto kid=wire::string(fields.at("kid"));
        const auto key=std::find_if(keys_.begin(),keys_.end(),[&](const auto& k){return k.kid==kid;});
        if (key==keys_.end()) return {};
        const std::string signed_bytes=std::string(domain)+std::string(segment);
        std::array<unsigned char,32> calculated{};
        unsigned mac_size=0;
        if (!HMAC(EVP_sha256(),key->secret.data(),static_cast<int>(key->secret.size()),
                  reinterpret_cast<const unsigned char*>(signed_bytes.data()),signed_bytes.size(),
                  calculated.data(),&mac_size) || mac_size!=32 ||
            CRYPTO_memcmp(calculated.data(),tag->data(),32)) return {};

        if (wire::string(fields.at("aud"))!=audience_) return {};
        const auto scope=hex32(wire::string(fields.at("ns")));
        const auto expected=hex32(wire::string(fields.at("body_sha256")));
        const auto iat=wire::unsigned_integer(fields.at("iat"),"iat");
        const auto exp=wire::unsigned_integer(fields.at("exp"),"exp");
        const auto nonce=wire::string(fields.at("nonce"));
        const auto nonce_bytes=decode(nonce);
        if (!scope || !expected || !nonce_bytes || nonce_bytes->size()!=16 ||
            exp<=iat || exp-iat>60 || now>=exp || (iat>now && iat-now>5)) return {};

        const auto entity=raw.body_view();
        if (!SHA256(reinterpret_cast<const unsigned char*>(entity.data()),entity.size(),calculated.data()) ||
            CRYPTO_memcmp(expected->data(),calculated.data(),32)) return {};

        std::lock_guard lock(mutex_);
        // A wall-clock backstep must not revive a nonce already aged out.
        if (now > latest_now_) latest_now_ = now;
        now = latest_now_;
        if (now>=exp) return {};
        while (!expiry_.empty() && expiry_.begin()->first<=now) {
            seen_.erase(expiry_.begin()->second);
            expiry_.erase(expiry_.begin());
        }
        if (seen_.size()>=capacity_ || seen_.contains(nonce)) return {};
        // Either both indexes commit, or neither. Never spend a nonce on bad input.
        auto entry=seen_.emplace(nonce,exp).first;
        try {
            expiry_.emplace(exp,nonce);
        } catch (...) {
            seen_.erase(entry);
            return {};
        }
        return VerifiedVellumNamespace(*scope);
    } catch (...) {
        return {};
    }
}
}
