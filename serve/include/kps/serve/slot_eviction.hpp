// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 KPS Authors
#pragma once
#include "kps/keel/native_json_constraint.hpp"
#include "kps/serve/native_json_wire.hpp"
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>

namespace kps::serve {
struct SlotEvictionPin {
    std::string serve_id;
    uint64_t serve_generation = 0, request_id = 0, lease_generation = 0;
    int slot_id = -1, task_id = -1;
    bool matches(const std::string & serve, uint64_t generation, uint64_t request,
                 uint64_t lease, int slot, int task) const {
        return serve_id == serve && serve_generation == generation && request_id == request &&
               lease_generation == lease && slot_id == slot && task_id == task;
    }
};
inline SlotEvictionPin parse_slot_eviction(std::string_view body) {
    kps::keel::NativeJsonObjectState syntax;
    if (!syntax.advance(body) || !syntax.accepting())
        throw std::invalid_argument("slot eviction requires a valid JSON object");
    const auto fields = native_json_wire::object(body);
    for (const auto * key : {"serve_id", "serve_generation", "request_id", "lease_generation", "slot_id", "task_id"})
        if (!fields.count(key)) throw std::invalid_argument(std::string("slot eviction pin missing ") + key);
    if (fields.size() != 6) throw std::invalid_argument("slot eviction accepts only its six owner-pin fields");
    const auto number = [&](const char * key) { return native_json_wire::unsigned_integer(fields.at(key), key); };
    const auto slot = number("slot_id"), task = number("task_id");
    SlotEvictionPin pin{native_json_wire::string(fields.at("serve_id")), number("serve_generation"),
        number("request_id"), number("lease_generation"), 0, 0};
    if (pin.serve_id.empty() || pin.serve_id.size() >= 64 || !pin.serve_generation || !pin.request_id ||
        !pin.lease_generation || slot > uint64_t(std::numeric_limits<int>::max()) ||
        task > uint64_t(std::numeric_limits<int>::max()))
        throw std::invalid_argument("invalid bounded slot eviction owner pin");
    pin.slot_id = int(slot); pin.task_id = int(task);
    return pin;
}
}
