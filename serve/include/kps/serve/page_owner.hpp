// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// Whose kept pages a request may continue: only those of the same owner.
//
// The owner is the field the request's body names. The cache-namespace header can be sent by anyone, so it counts
// only as a seal this server checked itself, and then the owner is the namespace inside it, the same on every call.
// A header that cannot be checked, or does not hold, changes nothing. The two kinds never meet, whatever a body names.
#pragma once

#include "kps/serve/http_edge.hpp"
#include "kps/serve/vellum_hop_identity.hpp"

#include <memory>
#include <string>
#include <string_view>

namespace kps::serve {

inline std::string page_owner(const HttpRequest& req, const std::shared_ptr<VellumHopVerifier>& verifier,
                              std::string_view named, uint64_t now_seconds) {
#if defined(ANNUL_WIDE_SIGNED_SCOPE) && ANNUL_WIDE_SIGNED_SCOPE
  if (verifier && !req.vellum_hop_envelope.empty()) {
    if (const auto sealed = verifier->verify(req, now_seconds)) {
      const auto& b = sealed->bytes();
      return "sealed:" + std::string(b.begin(), b.end());
    }
  }
#else
  (void)req;
  (void)verifier;
  (void)now_seconds;
#endif
  return "named:" + std::string(named);
}

}  // namespace kps::serve
